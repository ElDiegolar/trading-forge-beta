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


@dataclass
class CascadeConfig:
    symbol: str            # e.g. "BTCUSDT"
    ccxt_symbol: str       # e.g. "BTC/USDT"
    periods: List[int] = field(default_factory=lambda: list(PERIODS))
    interval: str = "1d"
    history_days: int = 200  # need vol window buffer
    exit_threshold: int = 3   # exit when alignment drops to <= this (soft exit)
    max_hold_bars: int = 13   # force exit after N bars (0 = unlimited)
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
        self.entry_bar: int = 0               # bar index when position opened
        self.bars_held: int = 0               # bars since entry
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

    def _fetch_candles(self):
        """Download daily OHLCV from Binance via ccxt."""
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
        self.df = df
        self._last_fetch = time.time()
        log.info("%s: fetched %d daily candles", self.cfg.symbol, len(df))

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
        """Re-fetch candles and recompute. Returns True if data changed."""
        old_len = len(self.df) if self.df is not None else 0
        self._fetch_candles()
        self._compute_momentum()
        new_len = len(self.df) if self.df is not None else 0
        return new_len != old_len

    def generate_signal(self) -> Optional[Signal]:
        """
        Generate a trading signal based on momentum alignment.

        V2 logic (iteration winner — OOS Sharpe 1.103, Calmar 1.456):
          - ENTRY: all 6 momentums positive (alignment == 6)
          - EXIT: alignment drops to <= exit_threshold (default 3) — soft exit
          - EXIT: held >= max_hold_bars (default 13 days)
        """
        all_bullish = self.alignment == 6
        current_price = float(self.df["close"].iloc[-1])
        atr = self._compute_atr()

        if not self.in_position and all_bullish:
            # ENTRY: all 6 momentums aligned
            self.in_position = True
            self.entry_bar = len(self.df) - 1
            self.bars_held = 0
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

        elif self.in_position:
            self.bars_held = len(self.df) - 1 - self.entry_bar
            exit_reason = None

            # Soft exit: alignment dropped to threshold or below
            if self.alignment <= self.cfg.exit_threshold:
                broken = [p for p, v in self.momentums.items() if not v]
                exit_reason = f"cascade_soft_exit: alignment={self.alignment}/6 <= {self.cfg.exit_threshold}, broken={broken}"

            # Max hold exit
            elif self.cfg.max_hold_bars > 0 and self.bars_held >= self.cfg.max_hold_bars:
                exit_reason = f"cascade_max_hold: held {self.bars_held} bars >= {self.cfg.max_hold_bars}"

            if exit_reason:
                self.in_position = False
                log.info(
                    "SIGNAL EXIT %s | alignment=%d/6 | held=%dd | price=%.2f | %s",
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
