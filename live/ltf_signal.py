"""
LTF Signal Engine — VWAP Reversion + Multi-Factor
===================================================
Exact mirror of the CUDA kernel backtest logic for live deployment.
Each engine manages one (coin, timeframe, strategy) tuple with a rolling
cache of candles, computes indicators, and emits entry/exit signals.

Strategies:
  vwap_reversion — fade deviations from rolling VWAP, exit on cross-back
  multi_factor   — weighted score of EMA momentum + RSI + Bollinger + volume

Designed for kernel-live parity with gpu_ltf_sweep.py / ltf_cuda_kernel.py.
"""
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import ccxt
import numpy as np
import pandas as pd

from models import Signal, Side, SignalMode, Regime

log = logging.getLogger("ltf_signal")

INTERVAL_SECONDS = {
    "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "4h": 14400, "1d": 86400,
}


@dataclass
class LTFConfig:
    symbol: str              # e.g. "ETHUSDT"
    ccxt_symbol: str         # e.g. "ETH/USDT"
    timeframe: str           # e.g. "5m"
    strategy: str            # "vwap_reversion" or "multi_factor"
    # VWAP reversion params
    vwap_window: int = 12
    dev_threshold_pct: float = 2.0
    # Multi-factor params
    ema_fast: int = 8
    ema_slow: int = 30
    bb_period: int = 20
    bb_std: float = 2.5
    rsi_period: int = 14
    vol_sma_period: int = 20
    score_threshold: float = 0.5
    # Shared params
    sl_pct: float = 1.0
    tp_pct: float = 1.5
    max_hold_bars: int = 48
    reentry_cooldown_bars: int = 3
    history_bars: int = 200


class LTFSignalEngine:
    """Signal engine for a single (coin, timeframe, strategy) tuple."""

    def __init__(self, cfg: LTFConfig):
        self.cfg = cfg
        self.exchange = ccxt.binance({"enableRateLimit": True})
        self.df: Optional[pd.DataFrame] = None
        self.in_position: bool = False
        self.entry_timestamp: float = 0.0
        self.bars_held: int = 0
        self._last_exit_timestamp: float = 0.0
        self._last_fetch: float = 0
        # Indicator cache (updated each refresh)
        self._ema_fast: Optional[np.ndarray] = None
        self._ema_slow: Optional[np.ndarray] = None
        self._rsi: Optional[np.ndarray] = None
        self._bb_mid: Optional[np.ndarray] = None
        self._bb_upper: Optional[np.ndarray] = None
        self._bb_lower: Optional[np.ndarray] = None
        self._vwap: Optional[np.ndarray] = None
        self._vol_sma: Optional[np.ndarray] = None

    def initialize(self):
        self.exchange.load_markets()
        self._fetch_full()
        self._compute_indicators()
        log.info(
            "%s %s %s initialized: %d bars",
            self.cfg.symbol, self.cfg.timeframe, self.cfg.strategy,
            len(self.df) if self.df is not None else 0,
        )

    def _fetch_full(self):
        """Bootstrap fetch — full history."""
        bar_ms = INTERVAL_SECONDS.get(self.cfg.timeframe, 300) * 1000
        since = int((time.time() * 1000) - self.cfg.history_bars * bar_ms)
        all_candles = []
        while True:
            candles = self.exchange.fetch_ohlcv(
                self.cfg.ccxt_symbol, timeframe=self.cfg.timeframe,
                since=since, limit=1000,
            )
            if not candles:
                break
            all_candles.extend(candles)
            since = candles[-1][0] + 1
            if len(candles) < 1000:
                break
            time.sleep(0.12)

        df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)
        df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)

        # Drop in-progress bar
        bar_secs = INTERVAL_SECONDS.get(self.cfg.timeframe, 300)
        if len(df) > 0:
            last_open = df["timestamp"].iloc[-1].timestamp()
            if last_open + bar_secs > time.time() + 1:
                df = df.iloc[:-1].reset_index(drop=True)

        # Trim to cache cap
        cap = self.cfg.history_bars
        if len(df) > cap:
            df = df.iloc[-cap:].reset_index(drop=True)

        self.df = df
        self._last_fetch = time.time()
        log.info("%s: fetched %d closed %s bars", self.cfg.symbol, len(df), self.cfg.timeframe)

    def refresh(self) -> bool:
        """Incremental top-up. Returns True if new bar(s) arrived."""
        if self.df is None or len(self.df) == 0:
            self._fetch_full()
            self._compute_indicators()
            return True

        try:
            recent = self.exchange.fetch_ohlcv(
                self.cfg.ccxt_symbol, timeframe=self.cfg.timeframe, limit=5,
            )
        except Exception as e:
            log.warning("%s: incremental fetch failed (%s), falling back", self.cfg.symbol, e)
            self._fetch_full()
            self._compute_indicators()
            return True

        if not recent:
            return False

        new_df = pd.DataFrame(recent, columns=["timestamp", "open", "high", "low", "close", "volume"])
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms")
        for col in ["open", "high", "low", "close", "volume"]:
            new_df[col] = new_df[col].astype(float)

        old_last = self.df["timestamp"].iloc[-1]
        merged = pd.concat([self.df, new_df], ignore_index=True)
        merged = merged.drop_duplicates(subset="timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)

        bar_secs = INTERVAL_SECONDS.get(self.cfg.timeframe, 300)
        if len(merged) > 0:
            last_open = merged["timestamp"].iloc[-1].timestamp()
            if last_open + bar_secs > time.time() + 1:
                merged = merged.iloc[:-1].reset_index(drop=True)

        cap = self.cfg.history_bars
        if len(merged) > cap:
            merged = merged.iloc[-cap:].reset_index(drop=True)

        appended = int((merged["timestamp"] > old_last).sum())
        self.df = merged
        self._last_fetch = time.time()

        if appended > 0:
            self._compute_indicators()
            log.info("%s: +%d new %s bar(s) (cache=%d)", self.cfg.symbol, appended, self.cfg.timeframe, len(self.df))

        return appended > 0

    # ── Indicators ──

    def _compute_indicators(self):
        if self.df is None or len(self.df) < 50:
            return
        close = self.df["close"].values
        high = self.df["high"].values
        low = self.df["low"].values
        volume = self.df["volume"].values

        # EMA
        self._ema_fast = self._ema(close, self.cfg.ema_fast)
        self._ema_slow = self._ema(close, self.cfg.ema_slow)

        # RSI
        self._rsi = self._compute_rsi(close, self.cfg.rsi_period)

        # Bollinger
        self._bb_mid, self._bb_upper, self._bb_lower = self._compute_bb(
            close, self.cfg.bb_period, self.cfg.bb_std
        )

        # VWAP (rolling)
        self._vwap = self._compute_vwap(high, low, close, volume, self.cfg.vwap_window)

        # Volume SMA
        cs = np.cumsum(volume)
        p = self.cfg.vol_sma_period
        self._vol_sma = np.full_like(volume, np.nan)
        self._vol_sma[p - 1:] = (cs[p - 1:] - np.concatenate([[0], cs[:-p]])) / p

    @staticmethod
    def _ema(arr, period):
        alpha = 2.0 / (period + 1)
        out = np.empty_like(arr)
        out[0] = arr[0]
        for i in range(1, len(arr)):
            out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
        return out

    @staticmethod
    def _compute_rsi(close, period=14):
        delta = np.diff(close, prepend=close[0])
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        avg_g = np.empty_like(close)
        avg_l = np.empty_like(close)
        avg_g[0], avg_l[0] = gain[0], loss[0]
        for i in range(1, len(close)):
            avg_g[i] = (avg_g[i - 1] * (period - 1) + gain[i]) / period
            avg_l[i] = (avg_l[i - 1] * (period - 1) + loss[i]) / period
        rs = np.where(avg_l > 1e-12, avg_g / avg_l, 100.0)
        return 100.0 - 100.0 / (1.0 + rs)

    @staticmethod
    def _compute_bb(close, period, num_std):
        cs = np.cumsum(close)
        cs2 = np.cumsum(close ** 2)
        mid = np.full_like(close, np.nan)
        mid[period - 1:] = (cs[period - 1:] - np.concatenate([[0], cs[:-period]])) / period
        var = np.full_like(close, np.nan)
        var[period - 1:] = (cs2[period - 1:] - np.concatenate([[0], cs2[:-period]])) / period - mid[period - 1:] ** 2
        std = np.sqrt(np.maximum(var, 0))
        return mid, mid + num_std * std, mid - num_std * std

    @staticmethod
    def _compute_vwap(high, low, close, volume, window):
        typ = (high + low + close) / 3.0
        tv = typ * volume
        ctv = np.cumsum(tv)
        cv = np.cumsum(volume)
        vwap = np.full_like(close, np.nan)
        vwap[window - 1:] = (
            (ctv[window - 1:] - np.concatenate([[0], ctv[:-window]])) /
            np.maximum(cv[window - 1:] - np.concatenate([[0], cv[:-window]]), 1e-12)
        )
        return vwap

    # ── Signal generation ──

    def _bars_since(self, epoch_sec: float) -> int:
        if epoch_sec <= 0 or self.df is None or len(self.df) == 0:
            return 0
        ts = self.df["timestamp"].astype("int64") // 10**9
        return int((ts > epoch_sec).sum())

    def generate_signal(self) -> Optional[Signal]:
        """Pure signal generator — does not mutate engine state."""
        if self.df is None or len(self.df) < 50:
            return None

        close = self.df["close"].values
        current_price = float(close[-1])
        self.bars_held = self._bars_since(self.entry_timestamp) if self.in_position else 0

        # ── Entry ──
        if not self.in_position:
            # Cooldown check
            if self.cfg.reentry_cooldown_bars > 0 and self._last_exit_timestamp > 0:
                bars_since_exit = self._bars_since(self._last_exit_timestamp)
                if bars_since_exit < self.cfg.reentry_cooldown_bars:
                    return None

            signal_side = self._check_entry(close, current_price)
            if signal_side != 0:
                side = Side.LONG if signal_side == 1 else Side.SHORT
                log.info(
                    "SIGNAL %s %s %s %s | price=%.4f",
                    side.value, self.cfg.symbol, self.cfg.timeframe, self.cfg.strategy, current_price,
                )
                return Signal(
                    symbol=self.cfg.symbol, side=side,
                    mode=SignalMode.MOMENTUM, strength=1.0,
                    entry_price=current_price, sl_price=0.0, tp_price=0.0,
                    atr=0.0, regime=Regime.NEUTRAL,
                    reasons=[f"ltf_{self.cfg.strategy}_entry"],
                )

        # ── Exit ──
        if self.in_position:
            exit_reason = self._check_exit(close, current_price)
            if exit_reason:
                log.info(
                    "SIGNAL EXIT %s %s %s | held=%db | price=%.4f | %s",
                    self.cfg.symbol, self.cfg.timeframe, self.cfg.strategy,
                    self.bars_held, current_price, exit_reason,
                )
                return Signal(
                    symbol=self.cfg.symbol, side=Side.SHORT,
                    mode=SignalMode.MOMENTUM, strength=0.0,
                    entry_price=current_price, sl_price=0.0, tp_price=0.0,
                    atr=0.0, regime=Regime.NEUTRAL,
                    reasons=[exit_reason],
                )

        return None

    def _check_entry(self, close: np.ndarray, price: float) -> int:
        """Returns +1 for long, -1 for short, 0 for no signal."""
        if self.cfg.strategy == "vwap_reversion":
            return self._entry_vwap(close, price)
        elif self.cfg.strategy == "multi_factor":
            return self._entry_multi_factor(close, price)
        return 0

    def _check_exit(self, close: np.ndarray, price: float) -> Optional[str]:
        """Returns exit reason string or None."""
        # Max hold
        if self.cfg.max_hold_bars > 0 and self.bars_held >= self.cfg.max_hold_bars:
            return f"max_hold: {self.bars_held} >= {self.cfg.max_hold_bars}"

        # Strategy-specific exit
        if self.cfg.strategy == "vwap_reversion":
            return self._exit_vwap(close, price)
        elif self.cfg.strategy == "multi_factor":
            return None  # SL/TP only for multi-factor

        return None

    # ── VWAP reversion ──

    def _entry_vwap(self, close: np.ndarray, price: float) -> int:
        if self._vwap is None or np.isnan(self._vwap[-1]):
            return 0
        vwap = float(self._vwap[-1])
        dev = (price - vwap) / vwap
        thresh = self.cfg.dev_threshold_pct / 100.0
        if dev < -thresh:
            return 1   # below VWAP -> long
        if dev > thresh:
            return -1  # above VWAP -> short
        return 0

    def _exit_vwap(self, close: np.ndarray, price: float) -> Optional[str]:
        """Exit when price crosses back to VWAP."""
        if self._vwap is None or len(self._vwap) < 2:
            return None
        vwap_now = float(self._vwap[-1])
        vwap_prev = float(self._vwap[-2])
        price_prev = float(close[-2])
        # Long exit: price crosses above VWAP
        if (price_prev < vwap_prev) and (price >= vwap_now):
            return "vwap_cross_above"
        # Short exit: price crosses below VWAP
        if (price_prev > vwap_prev) and (price <= vwap_now):
            return "vwap_cross_below"
        return None

    # ── Multi-factor ──

    def _entry_multi_factor(self, close: np.ndarray, price: float) -> int:
        if (self._ema_fast is None or self._rsi is None
                or self._bb_lower is None or self._vol_sma is None):
            return 0

        # Momentum score
        mom = 1.0 if self._ema_fast[-1] > self._ema_slow[-1] else -1.0

        # RSI score
        rsi_val = float(self._rsi[-1])
        rsi_s = 1.0 if rsi_val < 30 else (-1.0 if rsi_val > 70 else 0.0)

        # Bollinger score
        bb_s = 0.0
        if not np.isnan(self._bb_lower[-1]):
            if price < self._bb_lower[-1]:
                bb_s = 1.0
            elif price > self._bb_upper[-1]:
                bb_s = -1.0

        # Volume score
        vol_s = 0.0
        if not np.isnan(self._vol_sma[-1]) and self._vol_sma[-1] > 0:
            vol = float(self.df["volume"].values[-1])
            if vol > 1.5 * self._vol_sma[-1]:
                vol_s = 1.0

        score = 0.3 * mom + 0.3 * rsi_s + 0.2 * bb_s + 0.2 * vol_s

        if score > self.cfg.score_threshold:
            return 1
        if score < -self.cfg.score_threshold:
            return -1
        return 0

    # ── State management ──

    def confirm_entry(self):
        if self.df is not None and len(self.df) > 0:
            self.in_position = True
            self.entry_timestamp = float(self.df["timestamp"].iloc[-1].timestamp())
            self.bars_held = 0

    def confirm_exit(self):
        if self.df is not None and len(self.df) > 0:
            self._last_exit_timestamp = float(self.df["timestamp"].iloc[-1].timestamp())
        self.in_position = False
        self.entry_timestamp = 0.0
        self.bars_held = 0

    def to_state(self) -> dict:
        return {
            "in_position": self.in_position,
            "entry_timestamp": self.entry_timestamp,
            "last_exit_timestamp": self._last_exit_timestamp,
        }

    def load_state(self, state: dict):
        if not state:
            return
        self.in_position = bool(state.get("in_position", False))
        self.entry_timestamp = float(state.get("entry_timestamp", 0.0))
        self._last_exit_timestamp = float(state.get("last_exit_timestamp", 0.0))
        if self.in_position:
            self.bars_held = self._bars_since(self.entry_timestamp)

    def get_status(self) -> dict:
        price = float(self.df["close"].iloc[-1]) if self.df is not None and len(self.df) > 0 else 0.0
        return {
            "symbol": self.cfg.symbol,
            "timeframe": self.cfg.timeframe,
            "strategy": self.cfg.strategy,
            "price": price,
            "in_position": self.in_position,
            "bars_held": self.bars_held,
            "bars_cached": len(self.df) if self.df is not None else 0,
        }
