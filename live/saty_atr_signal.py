"""
Saty ATR Levels Signal Engine
==============================
Python implementation of the Saty ATR Levels Pine Script indicator,
converted into a tradeable signal engine.

Core logic:
  - Previous period close + ATR(14) define a Fibonacci level grid
  - Trigger levels at +/-23.6% ATR from close = entry zones
  - 8-21-34 EMA pivot ribbon for trend direction
  - LONG: price crosses above upper trigger + bullish trend (8>21>34)
  - SHORT: price crosses below lower trigger + bearish trend
  - TP: 61.8% and 100% ATR levels
  - SL: opposite trigger or previous close

Supports Day (D), Multiday (W), Swing (M) timeframe modes.
"""
import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import ccxt

from models import Signal, Side, SignalMode, Regime

log = logging.getLogger("saty_atr")

INTERVAL_SECONDS = {
    "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "4h": 14400, "1d": 86400,
}

# Higher timeframe mapping for ATR/close computation
HTF_MAP = {
    "day": "1d",
    "multiday": "1w",
    "swing": "1M",
}


@dataclass
class SatyConfig:
    symbol: str
    ccxt_symbol: str
    timeframe: str = "5m"          # chart timeframe (entries)
    trading_mode: str = "day"      # day / multiday / swing
    atr_length: int = 14
    trigger_pct: float = 0.236     # Fibonacci trigger percentage
    fast_ema: int = 8
    pivot_ema: int = 21
    slow_ema: int = 34
    tp1_mult: float = 0.618       # first TP at 61.8% ATR (reserved for multi-TP)
    tp2_mult: float = 1.0         # second TP at 100% ATR (reserved for multi-TP)
    tp_mult: float = 1.0          # single-TP level as a fraction of ATR
    sl_mult: float = 0.236        # SL distance as a fraction of ATR
    reentry_cooldown_bars: int = 3
    history_bars: int = 500
    # Fields below exist for compatibility with the multi-strategy LTF live
    # loop, which reads cfg.strategy / cfg.sl_pct / cfg.tp_pct for keying and
    # as a fallback risk-sizing path when an engine does not pre-populate
    # Signal.sl_price / Signal.tp_price. Saty emits ATR-level prices directly,
    # so sl_pct/tp_pct act only as a safety net.
    strategy: str = "saty_atr"
    sl_pct: float = 1.0
    tp_pct: float = 2.0


class SatyATREngine:
    """Signal engine implementing Saty ATR Levels."""

    def __init__(self, cfg: SatyConfig):
        self.cfg = cfg
        self.exchange = ccxt.binance({"enableRateLimit": True})
        self.df: Optional[pd.DataFrame] = None        # chart timeframe data
        self.htf_df: Optional[pd.DataFrame] = None    # higher timeframe data
        self.in_position: bool = False
        self.entry_timestamp: float = 0.0
        self.bars_held: int = 0
        self._last_exit_timestamp: float = 0.0
        self._last_fetch: float = 0

        # Computed levels (updated each HTF bar)
        self.prev_close: float = 0.0
        self.atr: float = 0.0
        self.upper_trigger: float = 0.0
        self.lower_trigger: float = 0.0
        self.upper_0618: float = 0.0
        self.lower_0618: float = 0.0
        self.upper_1000: float = 0.0
        self.lower_1000: float = 0.0
        self.upper_1618: float = 0.0
        self.lower_1618: float = 0.0

        # Trend state
        self.trend: str = "neutral"  # bullish / bearish / neutral

    def initialize(self):
        self.exchange.load_markets()
        self._fetch_data()
        self._compute_levels()
        self._compute_trend()
        log.info(
            "%s Saty ATR initialized: prev_close=%.4f ATR=%.4f trend=%s "
            "triggers=[%.4f, %.4f] targets=[%.4f, %.4f]",
            self.cfg.symbol, self.prev_close, self.atr, self.trend,
            self.lower_trigger, self.upper_trigger,
            self.lower_1000, self.upper_1000,
        )

    def _fetch_data(self):
        """Fetch both chart TF and higher TF data."""
        # Chart timeframe
        self.df = self._fetch_ohlcv(self.cfg.timeframe, self.cfg.history_bars)

        # Higher timeframe for ATR + prev close
        htf = HTF_MAP.get(self.cfg.trading_mode, "1d")
        self.htf_df = self._fetch_ohlcv(htf, self.cfg.atr_length + 5)
        self._last_fetch = time.time()

    def _fetch_ohlcv(self, tf: str, limit: int) -> pd.DataFrame:
        all_candles = []
        bar_ms = INTERVAL_SECONDS.get(tf, 86400) * 1000
        since = int(time.time() * 1000 - limit * bar_ms)
        while True:
            candles = self.exchange.fetch_ohlcv(
                self.cfg.ccxt_symbol, timeframe=tf, since=since, limit=1000)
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
        bar_secs = INTERVAL_SECONDS.get(tf, 86400)
        if len(df) > 0:
            last_open = df["timestamp"].iloc[-1].timestamp()
            if last_open + bar_secs > time.time() + 1:
                df = df.iloc[:-1].reset_index(drop=True)

        return df

    def _compute_levels(self):
        """Compute ATR levels from higher timeframe data."""
        if self.htf_df is None or len(self.htf_df) < self.cfg.atr_length + 1:
            return

        h = self.htf_df["high"].values
        l = self.htf_df["low"].values
        c = self.htf_df["close"].values

        # ATR (Wilder's smoothing)
        tr = np.maximum(h[1:] - l[1:],
                        np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
        atr_arr = np.zeros(len(c))
        p = self.cfg.atr_length
        if len(tr) >= p:
            atr_arr[p] = np.mean(tr[:p])
            for i in range(p + 1, len(c)):
                atr_arr[i] = (atr_arr[i - 1] * (p - 1) + tr[i - 1]) / p

        # Previous close = last completed HTF bar
        self.prev_close = float(c[-1])
        self.atr = float(atr_arr[-1])

        if self.atr <= 0:
            return

        # Fibonacci ATR levels
        a = self.atr
        pc = self.prev_close
        t = self.cfg.trigger_pct

        self.upper_trigger = pc + t * a
        self.lower_trigger = pc - t * a
        self.upper_0618 = pc + 0.618 * a
        self.lower_0618 = pc - 0.618 * a
        self.upper_1000 = pc + a
        self.lower_1000 = pc - a
        self.upper_1618 = pc + 1.618 * a
        self.lower_1618 = pc - 1.618 * a

    def _compute_trend(self):
        """8-21-34 EMA pivot ribbon trend detection."""
        if self.df is None or len(self.df) < self.cfg.slow_ema + 1:
            self.trend = "neutral"
            return

        close = self.df["close"].values
        ema8 = self._ema(close, self.cfg.fast_ema)
        ema21 = self._ema(close, self.cfg.pivot_ema)
        ema34 = self._ema(close, self.cfg.slow_ema)

        price = close[-1]
        e8, e21, e34 = ema8[-1], ema21[-1], ema34[-1]

        if price >= e8 >= e21 >= e34:
            self.trend = "bullish"
        elif price <= e8 <= e21 <= e34:
            self.trend = "bearish"
        else:
            self.trend = "neutral"

    def refresh(self) -> bool:
        """Incremental refresh of chart data + recompute levels if HTF bar closed."""
        if self.df is None:
            self._fetch_data()
            self._compute_levels()
            self._compute_trend()
            return True

        # Refresh chart TF
        try:
            recent = self.exchange.fetch_ohlcv(
                self.cfg.ccxt_symbol, timeframe=self.cfg.timeframe, limit=5)
        except Exception as e:
            log.warning("%s: fetch failed (%s)", self.cfg.symbol, e)
            return False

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

        # Recompute HTF levels periodically (every hour)
        if time.time() - self._last_fetch > 3600:
            htf = HTF_MAP.get(self.cfg.trading_mode, "1d")
            self.htf_df = self._fetch_ohlcv(htf, self.cfg.atr_length + 5)
            self._compute_levels()
            self._last_fetch = time.time()

        self._compute_trend()
        return appended > 0

    def generate_signal(self) -> Optional[Signal]:
        """Generate entry/exit signals based on ATR trigger levels + trend."""
        if self.df is None or len(self.df) < 2 or self.atr <= 0:
            return None

        close = self.df["close"].values
        price = float(close[-1])
        prev_price = float(close[-2])
        self.bars_held = self._bars_since(self.entry_timestamp) if self.in_position else 0

        # ── Entry ──
        if not self.in_position:
            # Cooldown check
            if self.cfg.reentry_cooldown_bars > 0 and self._last_exit_timestamp > 0:
                if self._bars_since(self._last_exit_timestamp) < self.cfg.reentry_cooldown_bars:
                    return None

            # SL/TP prices derived from prev_close +/- {sl_mult,tp_mult} * ATR,
            # matching the gpu_saty_sweep parameterisation that validated these
            # levels. Defaults preserve the old "opposite trigger + 100% ATR"
            # semantics (sl_mult=trigger_pct, tp_mult=1.0).
            pc = self.prev_close
            a = self.atr
            sl_long = pc - self.cfg.sl_mult * a
            sl_short = pc + self.cfg.sl_mult * a
            tp_long = pc + self.cfg.tp_mult * a
            tp_short = pc - self.cfg.tp_mult * a

            # LONG: price crosses above upper trigger + bullish trend
            if prev_price <= self.upper_trigger and price > self.upper_trigger and self.trend == "bullish":
                log.info(
                    "SATY LONG %s | price=%.4f > trigger=%.4f | trend=%s | ATR=%.4f | SL=%.4f TP=%.4f",
                    self.cfg.symbol, price, self.upper_trigger, self.trend, self.atr, sl_long, tp_long,
                )
                return Signal(
                    symbol=self.cfg.symbol, side=Side.LONG,
                    mode=SignalMode.MOMENTUM, strength=1.0,
                    entry_price=price,
                    sl_price=sl_long,
                    tp_price=tp_long,
                    atr=self.atr, regime=Regime.TRENDING,
                    reasons=[f"saty_long: cross above trigger {self.upper_trigger:.4f}, trend={self.trend}"],
                )

            # SHORT: price crosses below lower trigger + bearish trend
            if prev_price >= self.lower_trigger and price < self.lower_trigger and self.trend == "bearish":
                log.info(
                    "SATY SHORT %s | price=%.4f < trigger=%.4f | trend=%s | ATR=%.4f | SL=%.4f TP=%.4f",
                    self.cfg.symbol, price, self.lower_trigger, self.trend, self.atr, sl_short, tp_short,
                )
                return Signal(
                    symbol=self.cfg.symbol, side=Side.SHORT,
                    mode=SignalMode.MOMENTUM, strength=1.0,
                    entry_price=price,
                    sl_price=sl_short,
                    tp_price=tp_short,
                    atr=self.atr, regime=Regime.TRENDING,
                    reasons=[f"saty_short: cross below trigger {self.lower_trigger:.4f}, trend={self.trend}"],
                )

        # ── Exit (handled by SL/TP in the bot, but also exit on trend change) ──
        if self.in_position:
            if self.trend == "neutral":
                log.info("SATY EXIT %s | trend turned neutral | held=%db", self.cfg.symbol, self.bars_held)
                return Signal(
                    symbol=self.cfg.symbol, side=Side.SHORT,
                    mode=SignalMode.MOMENTUM, strength=0.0,
                    entry_price=price, sl_price=0.0, tp_price=0.0,
                    atr=self.atr, regime=Regime.NEUTRAL,
                    reasons=[f"saty_exit: trend={self.trend}, held={self.bars_held}b"],
                )

        return None

    # ── Helpers ──

    @staticmethod
    def _ema(arr, period):
        alpha = 2.0 / (period + 1)
        out = np.empty_like(arr, dtype=float)
        out[0] = arr[0]
        for i in range(1, len(arr)):
            out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
        return out

    def _bars_since(self, epoch_sec):
        if epoch_sec <= 0 or self.df is None or len(self.df) == 0:
            return 0
        ts = self.df["timestamp"].astype("int64") // 10**9
        return int((ts > epoch_sec).sum())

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

    def to_state(self):
        return {
            "in_position": self.in_position,
            "entry_timestamp": self.entry_timestamp,
            "last_exit_timestamp": self._last_exit_timestamp,
            "prev_close": self.prev_close,
            "atr": self.atr,
            "trend": self.trend,
        }

    def load_state(self, state):
        if not state:
            return
        self.in_position = bool(state.get("in_position", False))
        self.entry_timestamp = float(state.get("entry_timestamp", 0.0))
        self._last_exit_timestamp = float(state.get("last_exit_timestamp", 0.0))

    def get_status(self):
        price = float(self.df["close"].iloc[-1]) if self.df is not None and len(self.df) > 0 else 0.0
        a = self.atr
        pc = self.prev_close
        return {
            "symbol": self.cfg.symbol,
            "timeframe": self.cfg.timeframe,
            "strategy": "saty_atr",
            "trading_mode": self.cfg.trading_mode,
            "price": round(price, 4),
            "prev_close": round(pc, 4),
            "atr": round(a, 4),
            "atr_pct": round((a / pc * 100.0) if pc > 0 else 0.0, 3),
            "upper_trigger": round(self.upper_trigger, 4),
            "lower_trigger": round(self.lower_trigger, 4),
            "upper_0382": round(pc + 0.382 * a, 4) if a > 0 else 0.0,
            "lower_0382": round(pc - 0.382 * a, 4) if a > 0 else 0.0,
            "upper_0500": round(pc + 0.500 * a, 4) if a > 0 else 0.0,
            "lower_0500": round(pc - 0.500 * a, 4) if a > 0 else 0.0,
            "upper_0618": round(self.upper_0618, 4),
            "lower_0618": round(self.lower_0618, 4),
            "upper_0786": round(pc + 0.786 * a, 4) if a > 0 else 0.0,
            "lower_0786": round(pc - 0.786 * a, 4) if a > 0 else 0.0,
            "upper_1000": round(self.upper_1000, 4),
            "lower_1000": round(self.lower_1000, 4),
            "upper_1618": round(self.upper_1618, 4),
            "lower_1618": round(self.lower_1618, 4),
            "trend": self.trend,
            "in_position": self.in_position,
            "bars_held": self.bars_held,
            "bars_cached": len(self.df) if self.df is not None else 0,
        }

    def get_levels(self) -> dict:
        """Return all Fibonacci ATR levels for display."""
        a = self.atr
        pc = self.prev_close
        if a <= 0:
            return {}
        return {
            "prev_close": pc,
            "atr": a,
            "upper_trigger": pc + 0.236 * a,
            "lower_trigger": pc - 0.236 * a,
            "upper_0382": pc + 0.382 * a,
            "lower_0382": pc - 0.382 * a,
            "upper_0500": pc + 0.500 * a,
            "lower_0500": pc - 0.500 * a,
            "upper_0618": pc + 0.618 * a,
            "lower_0618": pc - 0.618 * a,
            "upper_0786": pc + 0.786 * a,
            "lower_0786": pc - 0.786 * a,
            "upper_1000": pc + 1.000 * a,
            "lower_1000": pc - 1.000 * a,
            "upper_1618": pc + 1.618 * a,
            "lower_1618": pc - 1.618 * a,
            "upper_2000": pc + 2.000 * a,
            "lower_2000": pc - 2.000 * a,
            "upper_2618": pc + 2.618 * a,
            "lower_2618": pc - 2.618 * a,
            "upper_3000": pc + 3.000 * a,
            "lower_3000": pc - 3.000 * a,
        }
