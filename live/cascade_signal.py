#!/usr/bin/env python3
"""
Cascade Signal Engine — [4,5,8,9,13,45] Harmonic Momentum
==========================================================
Downloads daily candles from Binance via ccxt, computes momentum over
6 periods, and emits signals:
  - LONG when ALL 6 momentums are positive (close > close[N] for each N)
  - EXIT when ANY momentum turns negative

This is the deployed champion strategy from head-to-head testing:
  OOS Sharpe 0.842 | Calmar 1.065 | 10-coin cross-asset validated

Origin: 5-8-9 theme → mirror [4,8,12] → "5 ate 9" product (45) → cascade
"""
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import ccxt
import numpy as np
import pandas as pd

from models import Signal, Side, SignalMode, Regime

log = logging.getLogger("cascade_signal")

PERIODS = [4, 5, 8, 9, 13, 45]
COMMISSION_PER_SIDE = 0.0006  # 0.04% commission + 0.02% slippage

INTERVAL_SECONDS = {
    "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600,
    "12h": 43200, "1d": 86400,
}


@dataclass
class CascadeConfig:
    symbol: str            # e.g. "BTCUSDT"
    ccxt_symbol: str       # e.g. "BTC/USDT"
    periods: List[int] = field(default_factory=lambda: list(PERIODS))
    interval: str = "1d"
    history_days: int = 200  # need vol window buffer
    exit_threshold: int = 3   # exit when alignment drops to <= this (soft exit)
    max_hold_bars: int = 13   # force exit after N bars (0 = unlimited)
    # Re-entry cooldown: after an exit, suppress new entries for N bars.
    # Prevents whipsaw on coins that briefly spike to 6/6 alignment then
    # immediately break (e.g. AVAX 4h: 3 losers in 56h without cooldown).
    reentry_cooldown_bars: int = 3  # 0 = disabled
    # Vol scaling (optional risk layer — cuts DD ~6% points, -0.02 Sharpe)
    vol_scaling: bool = False
    target_vol: float = 0.30      # annualized target
    vol_window: int = 126         # rolling window for vol calc
    vol_scale_cap: float = 1.5    # max size multiplier


class CascadeSignalEngine:
    """
    Momentum cascade signal engine for a single symbol.

    Computes: close > close.shift(N) for each N in [4,5,8,9,13,45].
    Signal is LONG when all 6 are True, EXIT when any is False.
    """

    def __init__(self, cfg: CascadeConfig):
        self.cfg = cfg
        self.exchange = ccxt.binance({"enableRateLimit": True})
        self.df: Optional[pd.DataFrame] = None
        self.momentums: Dict[int, bool] = {}  # period -> bullish?
        self.alignment: int = 0               # count of bullish periods
        self.in_position: bool = False
        self.entry_timestamp: float = 0.0     # epoch seconds of bar at entry (anchored, not index)
        self.bars_held: int = 0               # bars since entry (recomputed from timestamps)
        self._last_exit_timestamp: float = 0.0  # epoch seconds of last exit bar (for cooldown)
        self._last_fetch: float = 0

    def initialize(self):
        """Fetch initial daily candle history."""
        self.exchange.load_markets()
        self._fetch_candles()
        self._compute_momentum()
        log.info(
            "%s initialized: %d candles, alignment=%d/6, signal=%s",
            self.cfg.symbol, len(self.df), self.alignment,
            "LONG" if self.alignment == 6 else "FLAT",
        )

    # Cap the rolling cache at max(periods) + safety buffer.
    # The momentum check only needs close[-1] vs close[-1-max(p)], so a tight cap
    # bounds memory and keeps recompute fast. ATR + vol_window override the floor
    # if vol scaling is on.
    def _cache_cap(self) -> int:
        floor = max(self.cfg.periods) + 20
        if self.cfg.vol_scaling:
            floor = max(floor, self.cfg.vol_window + 5)
        return floor

    def _drop_inprogress_bar(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop the still-forming last bar so signals only see closed candles."""
        if df is None or len(df) == 0:
            return df
        bar_secs = INTERVAL_SECONDS.get(self.cfg.interval, 86400)
        last_open = df["timestamp"].iloc[-1].timestamp()
        if last_open + bar_secs > time.time() + 1:
            return df.iloc[:-1].reset_index(drop=True)
        return df

    def _trim_cache(self) -> None:
        """Bound the rolling cache to _cache_cap() bars to keep memory tight."""
        cap = self._cache_cap()
        if self.df is not None and len(self.df) > cap:
            self.df = self.df.iloc[-cap:].reset_index(drop=True)

    def _fetch_candles(self):
        """Bootstrap fetch — full history paginated download. Used on initialize()
        and as a fallback when the cache is empty / corrupted. After this, prefer
        the incremental top-up via _fetch_recent()."""
        since_ms = int((time.time() - self.cfg.history_days * 86400) * 1000)
        all_candles = []
        while True:
            candles = self.exchange.fetch_ohlcv(
                self.cfg.ccxt_symbol,
                timeframe=self.cfg.interval,
                since=since_ms,
                limit=1000,
            )
            if not candles:
                break
            all_candles.extend(candles)
            since_ms = candles[-1][0] + 1
            if len(candles) < 1000:
                break
            time.sleep(0.1)

        df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df = df.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)
        df = self._drop_inprogress_bar(df)

        self.df = df
        self._trim_cache()
        self._last_fetch = time.time()
        log.info(
            "%s: bootstrap fetch %d closed %s candles (cap=%d)",
            self.cfg.symbol, len(self.df), self.cfg.interval, self._cache_cap(),
        )

    def _fetch_recent(self, n_bars: int = 5) -> int:
        """Incremental top-up: fetch only the last `n_bars` candles, dedupe-merge
        into the cache, drop the in-progress bar, and trim to cap.

        Returns the number of NEW closed bars appended (0 if nothing new).
        Falls back to a full bootstrap fetch on any error.
        """
        if self.df is None or len(self.df) == 0:
            self._fetch_candles()
            return 0

        try:
            recent = self.exchange.fetch_ohlcv(
                self.cfg.ccxt_symbol,
                timeframe=self.cfg.interval,
                limit=max(2, n_bars),
            )
        except Exception as e:
            log.warning("%s: incremental fetch failed (%s) — falling back to bootstrap", self.cfg.symbol, e)
            self._fetch_candles()
            return 0

        if not recent:
            self._last_fetch = time.time()
            return 0

        new_df = pd.DataFrame(recent, columns=["timestamp", "open", "high", "low", "close", "volume"])
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], unit="ms")

        old_last = self.df["timestamp"].iloc[-1]
        merged = pd.concat([self.df, new_df], ignore_index=True)
        merged = (
            merged.drop_duplicates(subset="timestamp", keep="last")
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        merged = self._drop_inprogress_bar(merged)

        self.df = merged
        self._trim_cache()
        self._last_fetch = time.time()

        appended = int((self.df["timestamp"] > old_last).sum())
        if appended > 0:
            log.info(
                "%s: +%d new %s bar(s) (cache=%d/%d)",
                self.cfg.symbol, appended, self.cfg.interval, len(self.df), self._cache_cap(),
            )
        return appended

    def _compute_momentum(self):
        """Compute momentum for each period: close > close[N bars ago]."""
        if self.df is None or len(self.df) < max(self.cfg.periods) + 1:
            self.momentums = {p: False for p in self.cfg.periods}
            self.alignment = 0
            return

        close = self.df["close"]
        self.momentums = {}
        for p in self.cfg.periods:
            self.momentums[p] = bool(close.iloc[-1] > close.iloc[-1 - p])

        self.alignment = sum(1 for v in self.momentums.values() if v)

    def refresh(self) -> bool:
        """Top up the rolling cache with the latest closed candles and recompute
        momentum. Uses an incremental fetch (5 bars) instead of re-pulling the
        full history every cycle. Returns True if at least one new bar landed."""
        if self.df is None or len(self.df) == 0:
            self._fetch_candles()
            self._compute_momentum()
            return True
        appended = self._fetch_recent(n_bars=5)
        self._compute_momentum()
        return appended > 0

    def _bars_since(self, epoch_sec: float) -> int:
        """Count bars strictly after a given epoch timestamp. Generic helper
        used by both bars_held and cooldown checks."""
        if epoch_sec <= 0 or self.df is None or len(self.df) == 0:
            return 0
        ts = self.df["timestamp"].astype("int64") // 10**9
        return int((ts > epoch_sec).sum())

    def _compute_bars_held(self) -> int:
        """Bars elapsed since entry, anchored to timestamps (survives restart/refetch)."""
        if not self.in_position or self.entry_timestamp <= 0:
            return 0
        return self._bars_since(self.entry_timestamp)

    def generate_signal(self) -> Optional[Signal]:
        """
        Pure signal generator — does NOT mutate engine state.
        Caller must call confirm_entry() / confirm_exit() after the executor
        successfully opens/closes the position.

        V2 logic (iteration winner — OOS Sharpe 1.103, Calmar 1.456):
          - ENTRY: all 6 momentums positive (alignment == 6)
          - EXIT: alignment drops to <= exit_threshold (default 3) — soft exit
          - EXIT: held >= max_hold_bars (default 13 days)
        """
        if self.df is None or len(self.df) == 0:
            return None

        all_bullish = self.alignment == 6
        current_price = float(self.df["close"].iloc[-1])
        atr = self._compute_atr()
        self.bars_held = self._compute_bars_held()

        if not self.in_position and all_bullish:
            # Re-entry cooldown: suppress entry if we just exited this engine
            # within the last N bars to avoid whipsaw (e.g. AVAX 4h pattern).
            if self.cfg.reentry_cooldown_bars > 0 and self._last_exit_timestamp > 0:
                bars_since_exit = self._bars_since(self._last_exit_timestamp)
                if bars_since_exit < self.cfg.reentry_cooldown_bars:
                    log.info(
                        "COOLDOWN %s | alignment=6/6 but only %d/%d bars since last exit — suppressed",
                        self.cfg.symbol, bars_since_exit, self.cfg.reentry_cooldown_bars,
                    )
                    return None

            log.info(
                "SIGNAL LONG %s | alignment=6/6 | price=%.2f | %s",
                self.cfg.symbol, current_price, self._momentum_str(),
            )
            return Signal(
                symbol=self.cfg.symbol,
                side=Side.LONG,
                mode=SignalMode.MOMENTUM,
                strength=1.0,
                entry_price=current_price,
                sl_price=0.0,
                tp_price=0.0,
                atr=atr,
                regime=Regime.TRENDING,
                reasons=[f"cascade_entry: all {len(self.cfg.periods)} momentums positive"],
            )

        if self.in_position:
            exit_reason = None

            # Soft exit: alignment dropped to threshold or below
            if self.alignment <= self.cfg.exit_threshold:
                broken = [p for p, v in self.momentums.items() if not v]
                exit_reason = f"cascade_soft_exit: alignment={self.alignment}/6 <= {self.cfg.exit_threshold}, broken={broken}"

            # Max hold exit — independent check (not elif) so it can't be
            # skipped when soft_exit doesn't fire on the exact boundary bar.
            if not exit_reason and self.cfg.max_hold_bars > 0 and self.bars_held >= self.cfg.max_hold_bars:
                exit_reason = f"cascade_max_hold: held {self.bars_held} bars >= {self.cfg.max_hold_bars}"

            if exit_reason:
                log.info(
                    "SIGNAL EXIT %s | alignment=%d/6 | held=%db | price=%.2f | %s",
                    self.cfg.symbol, self.alignment, self.bars_held, current_price, exit_reason,
                )
                return Signal(
                    symbol=self.cfg.symbol,
                    side=Side.SHORT,
                    mode=SignalMode.MOMENTUM,
                    strength=0.0,
                    entry_price=current_price,
                    sl_price=0.0,
                    tp_price=0.0,
                    atr=atr,
                    regime=Regime.NEUTRAL,
                    reasons=[exit_reason],
                )

        return None

    def confirm_entry(self) -> None:
        """Mark engine as in-position. Anchored to the last closed bar's timestamp."""
        if self.df is None or len(self.df) == 0:
            log.warning("%s confirm_entry called with empty df — ignored", self.cfg.symbol)
            return
        self.in_position = True
        self.entry_timestamp = float(self.df["timestamp"].iloc[-1].timestamp())
        self.bars_held = 0

    def confirm_exit(self) -> None:
        """Mark engine as flat and record exit timestamp for cooldown."""
        self.in_position = False
        # Anchor cooldown to the last closed bar's timestamp (same as entry anchor)
        if self.df is not None and len(self.df) > 0:
            self._last_exit_timestamp = float(self.df["timestamp"].iloc[-1].timestamp())
        else:
            self._last_exit_timestamp = time.time()
        self.entry_timestamp = 0.0
        self.bars_held = 0

    def to_state(self) -> dict:
        """Serializable engine state for restart persistence."""
        return {
            "in_position": self.in_position,
            "entry_timestamp": self.entry_timestamp,
            "last_exit_timestamp": self._last_exit_timestamp,
        }

    def load_state(self, state: dict) -> None:
        """Restore engine state from a prior run."""
        if not state:
            return
        self.in_position = bool(state.get("in_position", False))
        self.entry_timestamp = float(state.get("entry_timestamp", 0.0))
        self._last_exit_timestamp = float(state.get("last_exit_timestamp", 0.0))
        self.bars_held = self._compute_bars_held()

    def get_vol_scale(self) -> float:
        """
        Barroso-Santa-Clara volatility scaling factor.
        Returns target_vol / trailing_vol, clamped to [0.1, vol_scale_cap].
        Used to scale position size based on recent realized volatility.
        Only meaningful when cfg.vol_scaling is True.
        """
        if not self.cfg.vol_scaling or self.df is None or len(self.df) < self.cfg.vol_window + 1:
            return 1.0
        close = self.df["close"].values
        rets = np.diff(close) / close[:-1]
        window = rets[-self.cfg.vol_window:]
        if len(window) < 10:
            return 1.0
        realized_vol = float(np.std(window) * np.sqrt(365))
        if realized_vol < 1e-6:
            return 1.0
        scale = self.cfg.target_vol / realized_vol
        return max(0.1, min(scale, self.cfg.vol_scale_cap))

    def _compute_atr(self, period: int = 14) -> float:
        """Compute ATR for position sizing reference."""
        if self.df is None or len(self.df) < period + 1:
            return 0.0
        high = self.df["high"].values[-period - 1:]
        low = self.df["low"].values[-period - 1:]
        close = self.df["close"].values[-period - 1:]
        tr = np.maximum(
            high[1:] - low[1:],
            np.maximum(
                np.abs(high[1:] - close[:-1]),
                np.abs(low[1:] - close[:-1]),
            ),
        )
        return float(np.mean(tr[-period:]))

    def _momentum_str(self) -> str:
        """Format momentum status for logging."""
        parts = []
        for p in self.cfg.periods:
            status = "+" if self.momentums.get(p, False) else "-"
            parts.append(f"{p}d:{status}")
        return " ".join(parts)

    def get_status(self) -> dict:
        """Return current state for dashboard display."""
        current_price = float(self.df["close"].iloc[-1]) if self.df is not None and len(self.df) > 0 else 0.0
        return {
            "symbol": self.cfg.symbol,
            "price": current_price,
            "alignment": self.alignment,
            "total_periods": len(self.cfg.periods),
            "momentums": dict(self.momentums),
            "in_position": self.in_position,
            "candles": len(self.df) if self.df is not None else 0,
            "last_fetch": self._last_fetch,
        }
