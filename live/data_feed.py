"""
Adaptive Scalper — Data Feed & Indicator Engine

Handles Binance data streaming (WebSocket or REST polling) and
computes all technical indicators using TA-Lib.
"""
import asyncio
import logging
import time
from typing import Dict, Optional

import ccxt
import ccxt.pro as ccxtpro
import numpy as np
import pandas as pd

try:
    import talib
except ImportError:
    talib = None
    logging.getLogger(__name__).critical(
        'TA-Lib is not installed. Install it with: pip install TA-Lib '
        '(requires the C library). Indicator computation will fail.'
    )

from config import AppConfig

logger = logging.getLogger(__name__)


class DataFeed:
    """Manages candle data and indicator computation for all traded symbols."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.cfg = config.strategy
        self.exchange: Optional[ccxt.binance] = None
        self._ws_exchange: Optional[ccxtpro.binance] = None
        self._candles: Dict[str, pd.DataFrame] = {}
        self._indicators: Dict[str, dict] = {}
        self._use_websocket: bool = True
        self._running: bool = False
        self._poll_interval: float = 5.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self):
        """Initialize exchange connection and fetch historical candles."""
        logger.info('DataFeed starting — symbols=%s timeframe=%s',
                     self.cfg.symbols, self.cfg.timeframe)

        # Use spot API for paper mode (no API key needed), futures for live
        default_type = 'spot' if self.config.paper_mode else 'future'
        self.exchange = ccxt.binance({
            'apiKey': self.config.exchange.api_key,
            'secret': self.config.exchange.api_secret,
            'sandbox': self.config.exchange.testnet,
            'options': {'defaultType': default_type},
            'enableRateLimit': True,
        })

        try:
            self.exchange.load_markets()
            logger.info('Exchange markets loaded (%d markets)', len(self.exchange.markets))
        except Exception as exc:
            logger.error('Failed to load exchange markets: %s', exc)
            raise

        # Try to set up WebSocket exchange for streaming
        try:
            self._ws_exchange = ccxtpro.binance({
                'apiKey': self.config.exchange.api_key,
                'secret': self.config.exchange.api_secret,
                'sandbox': self.config.exchange.testnet,
                'options': {'defaultType': default_type},
                'enableRateLimit': True,
            })
            # Test WS connectivity
            await self._ws_exchange.load_markets()
            self._use_websocket = True
            logger.info('WebSocket streaming enabled')
        except Exception as exc:
            self._use_websocket = False
            self._ws_exchange = None
            logger.warning('WebSocket unavailable, using REST polling: %s', exc)

        # Fetch historical candles for every symbol
        for symbol in self.cfg.symbols:
            await self._fetch_history(symbol)

        self._running = True
        logger.info('DataFeed started — %d symbols initialized', len(self.cfg.symbols))

    async def _fetch_history(self, symbol: str):
        """Fetch historical klines and compute initial indicators."""
        try:
            limit = self.cfg.lookback
            logger.info('Fetching %d historical candles for %s (%s)',
                         limit, symbol, self.cfg.timeframe)

            ohlcv = self.exchange.fetch_ohlcv(
                symbol, self.cfg.timeframe, limit=limit
            )

            if not ohlcv:
                logger.warning('No historical data returned for %s', symbol)
                self._candles[symbol] = self._empty_df()
                return

            df = self._ohlcv_to_df(ohlcv)
            self._candles[symbol] = df
            self._compute_indicators(symbol)
            logger.info('History loaded for %s — %d candles, latest=%s',
                         symbol, len(df), df.index[-1])

        except Exception as exc:
            logger.error('Failed to fetch history for %s: %s', symbol, exc)
            self._candles[symbol] = self._empty_df()

    async def update(self):
        """Fetch latest candle data for all symbols.

        Uses WebSocket watch_ohlcv when available, otherwise polls REST API
        every ``_poll_interval`` seconds.
        """
        if not self._running:
            return

        for symbol in self.cfg.symbols:
            try:
                if self._use_websocket and self._ws_exchange is not None:
                    await self._ws_update(symbol)
                else:
                    await self._rest_update(symbol)
            except Exception as exc:
                logger.error('Update failed for %s: %s', symbol, exc)

    async def _ws_update(self, symbol: str):
        """Receive candle updates via WebSocket."""
        try:
            ohlcv = await asyncio.wait_for(
                self._ws_exchange.watch_ohlcv(symbol, self.cfg.timeframe),
                timeout=self._poll_interval,
            )
            if ohlcv:
                self._merge_candles(symbol, ohlcv)
                self._compute_indicators(symbol)
        except asyncio.TimeoutError:
            # No new data within timeout — not an error
            pass
        except Exception as exc:
            logger.warning('WebSocket error for %s, falling back to REST: %s',
                            symbol, exc)
            self._use_websocket = False
            await self._rest_update(symbol)

    async def _rest_update(self, symbol: str):
        """Poll latest candles via REST API."""
        try:
            ohlcv = self.exchange.fetch_ohlcv(
                symbol, self.cfg.timeframe, limit=5
            )
            if ohlcv:
                self._merge_candles(symbol, ohlcv)
                self._compute_indicators(symbol)
        except Exception as exc:
            logger.error('REST poll failed for %s: %s', symbol, exc)

    def get_indicators(self, symbol: str) -> dict:
        """Return the latest computed indicator values for *symbol*."""
        return self._indicators.get(symbol, {})

    def get_dataframe(self, symbol: str) -> pd.DataFrame:
        """Return the full candle DataFrame (with indicator columns) for *symbol*."""
        return self._candles.get(symbol, self._empty_df()).copy()

    async def close(self):
        """Shut down exchange connections and release resources."""
        self._running = False
        logger.info('DataFeed shutting down')

        try:
            if self._ws_exchange is not None:
                await self._ws_exchange.close()
                logger.info('WebSocket exchange closed')
        except Exception as exc:
            logger.warning('Error closing WebSocket exchange: %s', exc)

        try:
            if self.exchange is not None:
                self.exchange.close()
                logger.info('REST exchange closed')
        except Exception as exc:
            logger.warning('Error closing REST exchange: %s', exc)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _empty_df() -> pd.DataFrame:
        return pd.DataFrame(
            columns=['open', 'high', 'low', 'close', 'volume']
        )

    @staticmethod
    def _ohlcv_to_df(ohlcv: list) -> pd.DataFrame:
        df = pd.DataFrame(
            ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
        df.set_index('timestamp', inplace=True)
        df = df.astype(float)
        return df

    def _merge_candles(self, symbol: str, ohlcv: list):
        """Merge incoming candles into the rolling DataFrame, capping at lookback."""
        new_df = self._ohlcv_to_df(ohlcv)
        existing = self._candles.get(symbol)

        if existing is None or existing.empty:
            self._candles[symbol] = new_df.tail(self.cfg.lookback)
            return

        combined = pd.concat([existing, new_df])
        combined = combined[~combined.index.duplicated(keep='last')]
        combined.sort_index(inplace=True)
        self._candles[symbol] = combined.tail(self.cfg.lookback)

    # ------------------------------------------------------------------
    # Indicator computation
    # ------------------------------------------------------------------

    def _compute_indicators(self, symbol: str):
        """Compute all technical indicators on the candle DataFrame for *symbol*."""
        if talib is None:
            logger.error('Cannot compute indicators — TA-Lib not installed')
            return

        df = self._candles.get(symbol)
        if df is None or len(df) < 30:
            logger.debug('Not enough data for indicators on %s (%d bars)',
                          symbol, 0 if df is None else len(df))
            return

        high = df['high'].values
        low = df['low'].values
        close = df['close'].values
        volume = df['volume'].values

        try:
            self._compute_rsi(df, close)
            self._compute_macd(df, close)
            self._compute_bollinger(df, close)
            self._compute_keltner(df, high, low, close)
            self._compute_squeeze(df)
            self._compute_adx(df, high, low, close)
            self._compute_atr(df, high, low, close)
            self._compute_emas(df, close)
            self._compute_vwap(df)
            self._compute_volume_sma(df, volume)

            # Cache the latest row as a plain dict for fast access
            self._cache_latest(symbol, df)

        except Exception as exc:
            logger.error('Indicator computation failed for %s: %s', symbol, exc)

    def _compute_rsi(self, df: pd.DataFrame, close: np.ndarray):
        df['rsi'] = talib.RSI(close, timeperiod=self.cfg.rsi_period)

    def _compute_macd(self, df: pd.DataFrame, close: np.ndarray):
        macd, signal, hist = talib.MACD(
            close,
            fastperiod=self.cfg.macd_fast,
            slowperiod=self.cfg.macd_slow,
            signalperiod=self.cfg.macd_signal,
        )
        df['macd'] = macd
        df['macd_signal'] = signal
        df['macd_hist'] = hist

    def _compute_bollinger(self, df: pd.DataFrame, close: np.ndarray):
        upper, mid, lower = talib.BBANDS(
            close,
            timeperiod=self.cfg.bb_period,
            nbdevup=self.cfg.bb_std,
            nbdevdn=self.cfg.bb_std,
            matype=0,
        )
        df['bb_upper'] = upper
        df['bb_mid'] = mid
        df['bb_lower'] = lower

        bb_bandwidth = (df['bb_upper'] - df['bb_lower']) / df['bb_mid']
        df['bb_bandwidth'] = bb_bandwidth
        df['bb_bw_pctile'] = bb_bandwidth.rolling(100).rank(pct=True) * 100

    def _compute_keltner(self, df: pd.DataFrame, high: np.ndarray,
                         low: np.ndarray, close: np.ndarray):
        kc_mid = talib.EMA(close, timeperiod=self.cfg.kc_period)
        atr = talib.ATR(high, low, close, timeperiod=self.cfg.kc_period)
        df['kc_mid'] = kc_mid
        df['kc_upper'] = kc_mid + self.cfg.kc_atr_mult * atr
        df['kc_lower'] = kc_mid - self.cfg.kc_atr_mult * atr

    def _compute_squeeze(self, df: pd.DataFrame):
        """Detect Bollinger/Keltner squeeze."""
        required = {'bb_upper', 'bb_lower', 'kc_upper', 'kc_lower'}
        if not required.issubset(df.columns):
            return
        df['squeeze_on'] = (
            (df['bb_upper'] < df['kc_upper']) & (df['bb_lower'] > df['kc_lower'])
        )

    def _compute_adx(self, df: pd.DataFrame, high: np.ndarray,
                     low: np.ndarray, close: np.ndarray):
        df['adx'] = talib.ADX(high, low, close, timeperiod=self.cfg.adx_period)
        df['plus_di'] = talib.PLUS_DI(high, low, close, timeperiod=self.cfg.adx_period)
        df['minus_di'] = talib.MINUS_DI(high, low, close, timeperiod=self.cfg.adx_period)

    def _compute_atr(self, df: pd.DataFrame, high: np.ndarray,
                     low: np.ndarray, close: np.ndarray):
        df['atr'] = talib.ATR(high, low, close, timeperiod=self.cfg.atr_period)

    def _compute_emas(self, df: pd.DataFrame, close: np.ndarray):
        df['ema_fast'] = talib.EMA(close, timeperiod=self.cfg.ema_fast)
        df['ema_slow'] = talib.EMA(close, timeperiod=self.cfg.ema_slow)

    def _compute_vwap(self, df: pd.DataFrame):
        """Rolling 24h VWAP with standard-deviation bands."""
        window = self.cfg.vwap_rolling_window
        typical_price = (df['high'] + df['low'] + df['close']) / 3.0
        tp_vol = typical_price * df['volume']

        vol_sum = df['volume'].rolling(window, min_periods=1).sum()
        tp_vol_sum = tp_vol.rolling(window, min_periods=1).sum()

        vwap = tp_vol_sum / vol_sum
        vwap_var = (
            (typical_price ** 2 * df['volume']).rolling(window, min_periods=1).sum()
            / vol_sum
        ) - vwap ** 2
        vwap_std = np.sqrt(vwap_var.clip(lower=0))

        sd_mult = self.cfg.vwap_sd_mult
        df['vwap'] = vwap
        df['vwap_upper'] = vwap + sd_mult * vwap_std
        df['vwap_lower'] = vwap - sd_mult * vwap_std
        df['vwap_std'] = vwap_std

    def _compute_volume_sma(self, df: pd.DataFrame, volume: np.ndarray):
        df['vol_sma20'] = talib.SMA(volume, timeperiod=20)

    def _cache_latest(self, symbol: str, df: pd.DataFrame):
        """Store the most recent indicator values as a flat dict."""
        if df.empty:
            return

        last = df.iloc[-1]
        prev = df.iloc[-2] if len(df) >= 2 else last

        indicators = {
            # Price
            'close': last.get('close', np.nan),
            'high': last.get('high', np.nan),
            'low': last.get('low', np.nan),
            'open': last.get('open', np.nan),
            'volume': last.get('volume', np.nan),

            # RSI
            'rsi': last.get('rsi', np.nan),

            # MACD
            'macd': last.get('macd', np.nan),
            'macd_signal': last.get('macd_signal', np.nan),
            'macd_hist': last.get('macd_hist', np.nan),
            'macd_hist_prev': prev.get('macd_hist', np.nan),

            # Bollinger Bands
            'bb_upper': last.get('bb_upper', np.nan),
            'bb_mid': last.get('bb_mid', np.nan),
            'bb_lower': last.get('bb_lower', np.nan),
            'bb_bandwidth': last.get('bb_bandwidth', np.nan),
            'bb_bw_pctile': last.get('bb_bw_pctile', np.nan),

            # Keltner Channels
            'kc_upper': last.get('kc_upper', np.nan),
            'kc_mid': last.get('kc_mid', np.nan),
            'kc_lower': last.get('kc_lower', np.nan),

            # Squeeze
            'squeeze_on': bool(last.get('squeeze_on', False)),

            # ADX
            'adx': last.get('adx', np.nan),
            'plus_di': last.get('plus_di', np.nan),
            'minus_di': last.get('minus_di', np.nan),

            # ATR
            'atr': last.get('atr', np.nan),

            # EMAs
            'ema_fast': last.get('ema_fast', np.nan),
            'ema_slow': last.get('ema_slow', np.nan),

            # VWAP
            'vwap': last.get('vwap', np.nan),
            'vwap_upper': last.get('vwap_upper', np.nan),
            'vwap_lower': last.get('vwap_lower', np.nan),

            # Volume
            'vol_sma20': last.get('vol_sma20', np.nan),

            # VWAP aliases (strategy.py expects these)
            'vwap_lower_2sd': last.get('vwap_lower', np.nan),
            'vwap_upper_2sd': last.get('vwap_upper', np.nan),

            # Squeeze history
            'squeeze_on_prev': bool(prev.get('squeeze_on', False)),
            'squeeze_bars': self._count_squeeze_bars(df),

            # Meta
            'timestamp': str(df.index[-1]),
            'bar_count': len(df),
        }

        self._indicators[symbol] = indicators

    @staticmethod
    def _count_squeeze_bars(df: pd.DataFrame) -> int:
        """Count consecutive squeeze_on=True bars from the end."""
        if 'squeeze_on' not in df.columns:
            return 0
        sq = df['squeeze_on'].values
        count = 0
        for i in range(len(sq) - 1, -1, -1):
            if sq[i]:
                count += 1
            else:
                break
        return count
