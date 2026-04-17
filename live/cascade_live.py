#!/usr/bin/env python3
"""
Cascade Live Bot — [4,5,8,9,13,45] Harmonic Momentum
=====================================================
Paper/live trading bot for the deployed champion strategy.

Architecture:
  - CascadeSignalEngine generates signals on daily candle close
  - PaperExecutor handles position management with kernel-matched fees
  - Fixed fractional position sizing (no SL/TP — exits are signal-driven)
  - Console dashboard with per-coin momentum alignment display

Performance (V2 iteration winner, 8 coins OOS):
  OOS Sharpe: 1.103 | Calmar: 1.456 | Soft exit<=3 | Max hold 13d

Usage:
  python cascade_live.py                                    # paper, 10 coins
  python cascade_live.py --symbols BTC ETH SOL              # specific coins
  python cascade_live.py --balance 50000                    # custom balance
  python cascade_live.py --voice                            # TTS announcements
"""
import argparse
import asyncio
import json
import logging
import signal
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import ccxt

from models import Position, Signal, Side, SignalMode, Regime, Trade
from cascade_signal import CascadeSignalEngine, CascadeConfig

# Fix Windows encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("cascade_live.log", encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ],
)
log = logging.getLogger("cascade_live")


# ─────────────────────────────────────────────────────────────
# PAPER EXECUTOR — kernel-matched fee model
# ─────────────────────────────────────────────────────────────

class CascadePaperExecutor:
    """Paper executor with kernel-matched fees (0.04% commission + 0.02% slippage per side)."""

    COMMISSION_PCT = 0.04
    SLIPPAGE_PCT = 0.02
    COST_PCT = (COMMISSION_PCT + SLIPPAGE_PCT) / 100.0  # 0.0006

    def open_position(self, signal: Signal, quantity: float) -> Position:
        position = Position(
            symbol=signal.symbol,
            side=signal.side,
            entry_price=signal.entry_price,
            quantity=quantity,
            sl_price=0.0,
            tp_price=0.0,
            highest_price=signal.entry_price,
            lowest_price=signal.entry_price,
            order_id=f"cascade-{uuid.uuid4().hex[:8]}",
        )
        notional = quantity * signal.entry_price
        log.info(
            "OPEN LONG %s qty=%.6f @ %.2f | notional=$%.2f",
            signal.symbol, quantity, signal.entry_price, notional,
        )
        return position

    def close_position(self, position: Position, exit_price: float, reason: str) -> Trade:
        entry = position.entry_price
        qty = position.quantity
        gross_pnl = (exit_price - entry) * qty  # always long
        total_fee = (entry + exit_price) * qty * self.COST_PCT
        net_pnl = gross_pnl - total_fee
        cost_basis = entry * qty
        pnl_pct = (net_pnl / cost_basis) * 100 if cost_basis else 0.0

        trade = Trade(
            symbol=position.symbol,
            side=position.side,
            entry_price=entry,
            exit_price=exit_price,
            quantity=qty,
            pnl=net_pnl,
            pnl_pct=pnl_pct,
            entry_time=position.entry_time,
            exit_time=time.time(),
            exit_reason=reason,
            mode=SignalMode.MOMENTUM,
            regime=Regime.TRENDING,
        )

        emoji = "+" if net_pnl > 0 else ""
        log.info(
            "CLOSE %s @ %.2f | PnL: %s$%.2f (%s%.1f%%) | reason: %s",
            position.symbol, exit_price, emoji, net_pnl, emoji, pnl_pct, reason,
        )
        return trade


# ─────────────────────────────────────────────────────────────
# TTS ANNOUNCER (optional)
# ─────────────────────────────────────────────────────────────

class TTSAnnouncer:
    def __init__(self, enabled: bool = False, host: str = "127.0.0.1", port: int = 9880):
        self.enabled = enabled
        self.base_url = f"http://{host}:{port}"

    def speak(self, text: str):
        if not self.enabled:
            return
        try:
            import urllib.request
            body = json.dumps({"text": text}).encode()
            req = urllib.request.Request(
                f"{self.base_url}/generate",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            resp = urllib.request.urlopen(req, timeout=30)
            wav_bytes = resp.read()
            import tempfile, subprocess
            tmp = tempfile.mktemp(suffix=".wav")
            with open(tmp, "wb") as f:
                f.write(wav_bytes)
            subprocess.Popen(["cmd", "/c", "start", "", tmp], shell=False)
        except Exception as e:
            log.debug(f"TTS failed: {e}")


# ─────────────────────────────────────────────────────────────
# LIVE TRADING LOOP
# ─────────────────────────────────────────────────────────────

class CascadeLiveBot:
    """
    Dual-Timeframe [4,5,8,9,13,45] Harmonic Momentum Cascade.

    Two layers running independently:
      - Daily cascade: primary, 10% position size, soft exit<=3, hold 13d
      - 4h cascade:   secondary, 5% position size, soft exit<=3, hold 78 bars (13d)

    Positions tracked separately as SYM_1d and SYM_4h.
    Chord-weighted entries: 2x size on deep reversals (prior alignment <=2).
    """

    def __init__(
        self,
        symbols: List[str],
        balance: float = 10000.0,
        position_frac: float = 0.10,
        position_frac_4h: float = 0.05,
        voice: bool = False,
        dual_tf: bool = True,
        vol_scaling: bool = False,
        target_vol: float = 0.30,
    ):
        self.symbols = symbols
        self.balance = balance
        self.position_frac = position_frac
        self.position_frac_4h = position_frac_4h
        self.dual_tf = dual_tf
        self.vol_scaling = vol_scaling

        # Signal engines — daily (one per symbol)
        self.engines: Dict[str, CascadeSignalEngine] = {}
        for sym in symbols:
            binance_sym = f"{sym}USDT"
            ccxt_sym = f"{sym}/USDT"
            cfg = CascadeConfig(symbol=binance_sym, ccxt_symbol=ccxt_sym,
                                interval="1d", history_days=200,
                                exit_threshold=3, max_hold_bars=13,
                                vol_scaling=vol_scaling, target_vol=target_vol,
                                vol_window=126, vol_scale_cap=1.5)
            self.engines[sym] = CascadeSignalEngine(cfg)

        # Signal engines — 4h (one per symbol)
        self.engines_4h: Dict[str, CascadeSignalEngine] = {}
        if dual_tf:
            for sym in symbols:
                binance_sym = f"{sym}USDT"
                ccxt_sym = f"{sym}/USDT"
                cfg = CascadeConfig(symbol=binance_sym, ccxt_symbol=ccxt_sym,
                                    interval="4h", history_days=90,
                                    exit_threshold=3, max_hold_bars=78,
                                    vol_scaling=vol_scaling, target_vol=target_vol,
                                    vol_window=126, vol_scale_cap=1.5)
                self.engines_4h[sym] = CascadeSignalEngine(cfg)

        self.executor = CascadePaperExecutor()
        self.tts = TTSAnnouncer(enabled=voice)

        # Live price feed
        self._exchange = ccxt.binance({"enableRateLimit": True})
        self._exchange.load_markets()
        self.live_prices: Dict[str, float] = {}

        # State — positions keyed as "SYM_1d" or "SYM_4h"
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        # Append-only log of entry+exit events for the dashboard chart markers.
        # Capped at 500 entries on write to keep the state file small.
        self.trade_events: List[dict] = []
        self.equity = balance
        self.peak_equity = balance
        self.max_drawdown = 0.0
        self.last_daily_check: float = 0
        self.last_4h_check: float = 0
        self._running = True

    def _fetch_live_prices(self):
        for sym in self.symbols:
            try:
                ticker = self._exchange.fetch_ticker(f"{sym}/USDT")
                self.live_prices[sym] = ticker["last"]
            except Exception as e:
                log.debug(f"Ticker failed {sym}: {e}")

    def _get_price(self, sym: str) -> float:
        if sym in self.live_prices and self.live_prices[sym] > 0:
            return self.live_prices[sym]
        engine = self.engines.get(sym)
        if engine and engine.df is not None and len(engine.df) > 0:
            return float(engine.df["close"].iloc[-1])
        return 0.0

    def _chord_size_mult(self, engine: CascadeSignalEngine) -> float:
        """Chord-weighted sizing: 2x on deep reversals, 1.5x medium, 1x shallow."""
        # Check prior alignment from the dataframe
        if engine.df is None or len(engine.df) < 2:
            return 1.0
        close = engine.df["close"]
        prev_mom = sum(1 for p in engine.cfg.periods
                       if len(close) > p + 1 and float(close.iloc[-2]) > float(close.iloc[-2 - p]))
        if prev_mom <= 2:
            return 2.0  # deep reversal
        elif prev_mom <= 4:
            return 1.5  # medium
        return 1.0      # shallow re-entry

    # Entry-sized breadth scaling (validated 2026-04-17 in
    # projects/market-key-research/cascade_sizing_validation.py).
    # Scales new-entry notional by the fraction of the 8-coin universe
    # that is NOT already in a bearish cascade, raised to a power:
    #
    #   breadth_bear = count of engines with long-alignment <= 2
    #                  (equivalently bear-alignment >= 4)
    #   factor       = ((N - breadth_bear) / N) ** BREADTH_P
    #
    # OOS (2024-04 -> 2026-04, 4h): Δ+1.98 Sharpe, Δ-4.2pp max DD,
    # Monte Carlo P(Δ>0)=100%, every rolling 1.5yr window positive.
    # Applied per-tf (daily breadth gates daily entries, 4h gates 4h).
    _BREADTH_K: int = 4   # bear-alignment threshold
    _BREADTH_P: float = 1.5  # power

    def _breadth_scale(self, engines: Dict[str, CascadeSignalEngine]) -> float:
        """Return multiplicative entry-size factor in [0, 1]."""
        if not engines:
            return 1.0
        long_threshold = 6 - self._BREADTH_K  # alignment <= this counts as "bearish"
        bear_count = sum(1 for e in engines.values() if e.alignment <= long_threshold)
        n = len(engines)
        raw = max(0.0, (n - bear_count) / n)
        return float(raw ** self._BREADTH_P)

    def initialize(self):
        log.info("Initializing Cascade Bot — %d symbols, $%.0f balance, dual_tf=%s",
                 len(self.symbols), self.balance, self.dual_tf)

        # Daily engines
        for sym, engine in self.engines.items():
            log.info(f"  Loading {sym} daily...")
            engine.initialize()

        # 4h engines
        if self.dual_tf:
            for sym, engine in self.engines_4h.items():
                log.info(f"  Loading {sym} 4h...")
                engine.initialize()

        # Restore prior engine state (in_position + entry_timestamp) if state file exists
        self._restore_engine_states()

        self._fetch_live_prices()

        # Check startup positions — daily
        # Skip if engine was restored as already in-position (avoid double-entry / lost entry price).
        for sym, engine in self.engines.items():
            pos_key = f"{sym}_1d"
            if engine.alignment == 6 and pos_key not in self.positions and not engine.in_position:
                price = self._get_price(sym)
                if price > 0:
                    mult = self._chord_size_mult(engine)
                    vs = engine.get_vol_scale()
                    bs = self._breadth_scale(self.engines)
                    qty = (self.equity * self.position_frac * mult * vs * bs) / price
                    signal = Signal(
                        symbol=engine.cfg.symbol, side=Side.LONG,
                        mode=SignalMode.MOMENTUM, strength=1.0,
                        entry_price=price, sl_price=0.0, tp_price=0.0,
                        atr=engine._compute_atr(), regime=Regime.TRENDING,
                        reasons=[f"startup_1d: aligned 6/6, chord={mult:.1f}x, vol={vs:.2f}x, breadth={bs:.2f}x"],
                    )
                    pos = self.executor.open_position(signal, qty)
                    self.positions[pos_key] = pos
                    engine.confirm_entry()
                    self._record_event(
                        symbol=sym, layer="1d", kind="entry", price=price,
                        qty=qty, reason=f"startup_aligned_6/6 breadth={bs:.2f}x", alignment=6,
                    )
                    log.info("  %s_1d: ENTERING at startup (chord=%.1fx vol=%.2fx breadth=%.2fx @ %.2f)", sym, mult, vs, bs, price)

        # Check startup positions — 4h
        if self.dual_tf:
            for sym, engine in self.engines_4h.items():
                pos_key = f"{sym}_4h"
                if engine.alignment == 6 and pos_key not in self.positions and not engine.in_position:
                    price = self._get_price(sym)
                    if price > 0:
                        mult = self._chord_size_mult(engine)
                        vs = engine.get_vol_scale()
                        bs = self._breadth_scale(self.engines_4h)
                        qty = (self.equity * self.position_frac_4h * mult * vs * bs) / price
                        signal = Signal(
                            symbol=engine.cfg.symbol, side=Side.LONG,
                            mode=SignalMode.MOMENTUM, strength=1.0,
                            entry_price=price, sl_price=0.0, tp_price=0.0,
                            atr=engine._compute_atr(), regime=Regime.TRENDING,
                            reasons=[f"startup_4h: aligned 6/6, chord={mult:.1f}x, vol={vs:.2f}x, breadth={bs:.2f}x"],
                        )
                        pos = self.executor.open_position(signal, qty)
                        self.positions[pos_key] = pos
                        engine.confirm_entry()
                        self._record_event(
                            symbol=sym, layer="4h", kind="entry", price=price,
                            qty=qty, reason=f"startup_aligned_6/6 breadth={bs:.2f}x", alignment=6,
                        )
                        log.info("  %s_4h: ENTERING at startup (chord=%.1fx vol=%.2fx breadth=%.2fx @ %.2f)", sym, mult, vs, bs, price)

        tf_str = "daily + 4h" if self.dual_tf else "daily"
        self.tts.speak(
            f"Cascade bot initialized. {len(self.symbols)} coins on {tf_str}. "
            f"Chord-weighted entries enabled."
        )
        log.info("Initialization complete. Entering main loop.")

    def _process_signals(self, engines: Dict[str, CascadeSignalEngine], tf_label: str, frac: float):
        """Refresh engines and process signals for a given timeframe layer."""
        log.info(f"{tf_label} candle check — refreshing engines...")

        for sym, engine in engines.items():
            engine.refresh()
            signal = engine.generate_signal()

            if signal is None:
                continue

            current_price = self._get_price(sym)
            if current_price <= 0:
                continue

            pos_key = f"{sym}_{tf_label}"

            if signal.side == Side.LONG and pos_key not in self.positions:
                mult = self._chord_size_mult(engine)
                vol_scale = engine.get_vol_scale()
                breadth_scale = self._breadth_scale(engines)  # per-tf breadth
                qty = (self.equity * frac * mult * vol_scale * breadth_scale) / current_price
                if qty <= 0:
                    log.warning("%s %s entry skipped — qty=%.6f (breadth=%.2fx)", sym, tf_label, qty, breadth_scale)
                    continue
                signal.entry_price = current_price
                signal.reasons.append(f"chord={mult:.1f}x vol={vol_scale:.2f}x breadth={breadth_scale:.2f}x")
                pos = self.executor.open_position(signal, qty)
                self.positions[pos_key] = pos
                engine.confirm_entry()  # only flip engine state after successful open
                self._record_event(
                    symbol=sym, layer=tf_label, kind="entry", price=current_price,
                    qty=qty, reason=f"cascade_entry chord={mult:.1f}x vol={vol_scale:.2f}x breadth={breadth_scale:.2f}x",
                    alignment=engine.alignment,
                )
                self.tts.speak(f"Entering {sym} {tf_label}. Chord {mult:.0f}x, breadth scale {breadth_scale:.2f}.")

            elif signal.side == Side.SHORT:
                if pos_key in self.positions:
                    pos = self.positions[pos_key]
                    reason = signal.reasons[0] if signal.reasons else "CASCADE_EXIT"
                    trade = self.executor.close_position(pos, current_price, reason)
                    self._record_trade(trade, pos_key)
                    engine.confirm_exit()
                    self.tts.speak(f"Exit {sym} {tf_label}. {trade.pnl_pct:+.1f} percent.")
                else:
                    # Phantom position safety net: engine thinks it's in but the
                    # executor has no record (e.g. restart restored engine state
                    # without the positions dict). Clear the engine flag so the
                    # same exit signal doesn't fire every cycle forever.
                    log.warning(
                        "%s %s: phantom exit — engine in_position but no executor "
                        "position; clearing engine state",
                        sym, tf_label,
                    )
                    engine.confirm_exit()

    def _process_daily_signals(self):
        self._process_signals(self.engines, "1d", self.position_frac)

    def _process_4h_signals(self):
        if self.dual_tf:
            self._process_signals(self.engines_4h, "4h", self.position_frac_4h)

    def _record_event(self, *, symbol: str, layer: str, kind: str, price: float,
                       qty: float = 0.0, reason: str = "", pnl: float = 0.0,
                       pnl_pct: float = 0.0, alignment: int = 0) -> None:
        """Append an entry/exit event for the dashboard chart markers."""
        self.trade_events.append({
            "symbol": symbol,
            "layer": layer,                       # "1d" | "4h"
            "kind": kind,                         # "entry" | "exit"
            "price": float(price),
            "qty": float(qty),
            "reason": reason,
            "pnl": round(float(pnl), 2),
            "pnl_pct": round(float(pnl_pct), 2),
            "alignment": int(alignment),
            "timestamp": time.time(),
        })

    def _record_trade(self, trade: Trade, pos_key: str):
        self.trades.append(trade)
        sym, layer = (pos_key.split("_") + ["?"])[:2]
        self._record_event(
            symbol=sym, layer=layer, kind="exit",
            price=trade.exit_price, qty=trade.quantity,
            reason=trade.exit_reason, pnl=trade.pnl, pnl_pct=trade.pnl_pct,
        )
        self.equity += trade.pnl
        self.peak_equity = max(self.peak_equity, self.equity)
        dd = (self.peak_equity - self.equity) / self.peak_equity * 100
        self.max_drawdown = max(self.max_drawdown, dd)
        del self.positions[pos_key]

    def _restore_engine_states(self):
        """Reload prior bot state from cascade_state.json:
        - engine in_position + entry_timestamp (anchored to timestamps)
        - equity, balance, peak_equity, max_drawdown (so realized PnL survives restart)
        Without this, every restart silently resets equity to the starting balance,
        masking real losses.
        """
        state_path = Path(__file__).parent / "cascade_state.json"
        if not state_path.exists():
            return
        try:
            prior = json.loads(state_path.read_text())
        except Exception as e:
            log.warning("Could not read prior cascade_state.json: %s", e)
            return

        # Restore account-level state. Guard against missing keys (older state files).
        prior_equity = prior.get("equity")
        if prior_equity is not None:
            self.equity = float(prior_equity)
            self.balance = float(prior.get("balance", self.balance))
            self.peak_equity = float(prior.get("peak_equity", self.equity))
            self.max_drawdown = float(prior.get("max_drawdown", 0.0))
            log.info(
                "  account state restored: equity=$%.2f balance=$%.2f peak=$%.2f dd=%.1f%%",
                self.equity, self.balance, self.peak_equity, self.max_drawdown,
            )

        states_1d = prior.get("engine_states_1d", {}) or {}
        for sym, engine in self.engines.items():
            if sym in states_1d:
                engine.load_state(states_1d[sym])
                if engine.in_position:
                    log.info("  %s_1d: restored in-position state, bars_held=%d",
                             sym, engine.bars_held)

        if self.dual_tf:
            states_4h = prior.get("engine_states_4h", {}) or {}
            for sym, engine in self.engines_4h.items():
                if sym in states_4h:
                    engine.load_state(states_4h[sym])
                    if engine.in_position:
                        log.info("  %s_4h: restored in-position state, bars_held=%d",
                                 sym, engine.bars_held)

        # Restore the trade-event log so the dashboard chart markers survive a restart.
        prior_events = prior.get("trade_events", []) or []
        if prior_events:
            self.trade_events = list(prior_events)
            log.info("  trade events restored: %d", len(self.trade_events))

        # Restore the executor's positions dict from disk. This used to be
        # missing — engines were marked in_position but the positions dict was
        # empty, so the exit branch in _process_signals silently skipped every
        # close (the "phantom positions" v2.1 bug).
        prior_positions = prior.get("positions", {}) or {}
        for pos_key, p in prior_positions.items():
            try:
                side_val = p.get("side", "long")
                side = Side.LONG if str(side_val).lower() in ("long", "buy") else Side.SHORT
                entry_time = float(p.get("entry_time", time.time()))
                self.positions[pos_key] = Position(
                    symbol=pos_key.split("_")[0],
                    side=side,
                    entry_price=float(p["entry"]),
                    quantity=float(p["qty"]),
                    sl_price=float(p.get("sl_price", 0.0)),
                    tp_price=float(p.get("tp_price", 0.0)),
                    entry_time=entry_time,
                )
                log.info(
                    "  position restored: %s entry=%.4f qty=%.6f",
                    pos_key, float(p["entry"]), float(p["qty"]),
                )
                # Backfill an entry event for the dashboard chart marker if the
                # trade_events log doesn't already have one for this open
                # position. Lets us draw markers for positions that were opened
                # before the trade_events feature existed.
                sym, layer = (pos_key.split("_") + ["?"])[:2]
                already = any(
                    ev.get("symbol") == sym and ev.get("layer") == layer
                    and ev.get("kind") == "entry"
                    and abs(ev.get("timestamp", 0) - entry_time) < 86400
                    for ev in self.trade_events
                )
                if not already:
                    self.trade_events.append({
                        "symbol": sym, "layer": layer, "kind": "entry",
                        "price": float(p["entry"]), "qty": float(p["qty"]),
                        "reason": "restored_open", "pnl": 0.0, "pnl_pct": 0.0,
                        "alignment": 6, "timestamp": entry_time,
                    })
            except (KeyError, ValueError, TypeError) as e:
                log.warning("  could not restore position %s: %s", pos_key, e)

    def _write_state_file(self):
        """Write shared state JSON for the web dashboard."""
        unrealized = 0.0
        positions_data = {}
        for pos_key, pos in self.positions.items():
            sym = pos_key.split("_")[0]
            price = self._get_price(sym)
            pnl = (price - pos.entry_price) * pos.quantity if price > 0 else 0.0
            unrealized += pnl
            positions_data[pos_key] = {
                "side": pos.side.value, "entry": pos.entry_price,
                "qty": pos.quantity, "pnl": round(pnl, 2),
                "sl_price": pos.sl_price, "tp_price": pos.tp_price,
                "entry_time": pos.entry_time,
            }

        alignment_data = {}
        for sym, engine in self.engines.items():
            s = engine.get_status()
            a4h = self.engines_4h[sym].alignment if self.dual_tf and sym in self.engines_4h else 0
            alignment_data[sym] = {
                "alignment": s["alignment"],
                "alignment_4h": a4h,
                "momentums": {str(k): v for k, v in s["momentums"].items()},
                "in_position": s["in_position"],
            }

        # Engine state persistence (for restart recovery)
        engine_states_1d = {sym: e.to_state() for sym, e in self.engines.items()}
        engine_states_4h = (
            {sym: e.to_state() for sym, e in self.engines_4h.items()} if self.dual_tf else {}
        )

        state = {
            "bot": "cascade",
            "strategy": "[4,5,8,9,13,45] Harmonic Momentum Cascade",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "symbols": self.symbols,
            "equity": round(self.equity, 2),
            "balance": round(self.balance, 2),
            "peak_equity": round(self.peak_equity, 2),
            "unrealized": round(unrealized, 2),
            "max_drawdown": round(self.max_drawdown, 2),
            "positions": positions_data,
            "engine_states_1d": engine_states_1d,
            "engine_states_4h": engine_states_4h,
            "alignment": alignment_data,
            "trade_events": self.trade_events[-500:],
            "prices": {s: self._get_price(s) for s in self.symbols},
            "trades": [
                {
                    "symbol": t.symbol, "side": t.side.value,
                    "entry": t.entry_price, "exit": t.exit_price,
                    "pnl": round(t.pnl, 2), "pnl_pct": round(t.pnl_pct, 2),
                    "reason": t.exit_reason, "exit_time": t.exit_time,
                }
                for t in self.trades[-50:]
            ],
        }
        state_path = Path(__file__).parent / "cascade_state.json"
        state_path.write_text(json.dumps(state, indent=2))

    def _is_daily_close(self) -> bool:
        """Fire only AFTER the daily bar has closed (00:00–00:05 UTC).
        Pre-close firing is forbidden — it would act on an in-progress bar."""
        now = time.time()
        secs_into_day = now % 86400
        post_close = secs_into_day < 300  # 5 min after 00:00 UTC
        time_since_check = now - self.last_daily_check
        return post_close and time_since_check > 600

    def _is_4h_close(self) -> bool:
        """Fire only AFTER a 4h bar has closed (first 3 min of new bar)."""
        now = time.time()
        secs_into_4h = now % (4 * 3600)
        post_close = secs_into_4h < 180
        time_since_check = now - self.last_4h_check
        return post_close and time_since_check > 300

    def _print_status(self):
        """Console dashboard."""
        unrealized = 0.0
        for pos_key, pos in self.positions.items():
            sym = pos_key.split("_")[0]
            price = self._get_price(sym)
            if price > 0:
                unrealized += (price - pos.entry_price) * pos.quantity

        realized_pnl = self.equity - self.balance
        total_pnl = realized_pnl + unrealized
        total_pnl_pct = total_pnl / self.balance * 100
        wins = sum(1 for t in self.trades if t.pnl > 0)
        losses = sum(1 for t in self.trades if t.pnl <= 0)
        wr = wins / max(len(self.trades), 1) * 100

        # Time to next daily close (00:00 UTC)
        now_ts = time.time()
        secs_to_midnight = 86400 - (now_ts % 86400)
        hrs_to_next = secs_to_midnight / 3600

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        n_pos = len(self.positions)

        tf_str = "DUAL 1d+4h" if self.dual_tf else "1d"
        print(f"\n{'='*80}")
        print(f"  CASCADE {tf_str} | {now} | PAPER | next daily: {hrs_to_next:.1f}h")
        print(f"{'='*80}")
        print(f"  Equity: ${self.equity + unrealized:,.2f} ({total_pnl_pct:+.1f}%)")
        print(f"  Realized: ${realized_pnl:+,.2f} | Unrealized: ${unrealized:+,.2f} | DD: {self.max_drawdown:.1f}%")
        print(f"  Trades: {len(self.trades)} (W:{wins} L:{losses} WR:{wr:.0f}%) | Positions: {n_pos}")
        print(f"{'─'*80}")
        print(f"  {'COIN':<6} {'PRICE':>10} {'1D':>5} {'4H':>5} {'4d':>4} {'5d':>4} {'8d':>4} {'9d':>4} {'13d':>4} {'45d':>4}  STATUS")
        print(f"{'─'*80}")

        for sym in self.symbols:
            engine = self.engines[sym]
            status = engine.get_status()
            price = self._get_price(sym)
            align_1d = status["alignment"]
            moms = status["momentums"]

            # 4h alignment
            align_4h = 0
            if self.dual_tf and sym in self.engines_4h:
                align_4h = self.engines_4h[sym].alignment

            indicators = ""
            for p in [4, 5, 8, 9, 13, 45]:
                indicators += f"  {'++' if moms.get(p, False) else '--':>4}"

            # Check positions on both layers
            pos_1d = self.positions.get(f"{sym}_1d")
            pos_4h = self.positions.get(f"{sym}_4h")
            parts = []
            if pos_1d:
                pnl = (price - pos_1d.entry_price) * pos_1d.quantity
                parts.append(f"1D:{'+'if pnl>=0 else ''}${pnl:,.0f}")
            if pos_4h:
                pnl = (price - pos_4h.entry_price) * pos_4h.quantity
                parts.append(f"4H:{'+'if pnl>=0 else ''}${pnl:,.0f}")
            if not parts:
                pnl_str = "READY" if align_1d == 6 else "FLAT"
            else:
                pnl_str = " ".join(parts)

            print(f"  {sym:<6} ${price:>10,.2f} {align_1d:>3}/6 {align_4h:>3}/6{indicators}  {pnl_str}")

        if self.trades:
            print(f"{'─'*70}")
            print(f"  Last trades:")
            for t in self.trades[-5:]:
                pnl_sign = "+" if t.pnl >= 0 else ""
                ts = datetime.fromtimestamp(t.exit_time).strftime("%m-%d %H:%M")
                print(f"    {ts} {t.symbol} {pnl_sign}${t.pnl:.2f} ({t.pnl_pct:+.1f}%) {t.exit_reason}")

        print(f"{'='*70}\n")

        # Write state for web dashboard
        self._write_state_file()

    async def run(self):
        """Main loop — poll every 60s, act on daily + 4h candle closes."""
        self.initialize()
        self._print_status()

        tf_str = "daily + 4h" if self.dual_tf else "daily"
        log.info(f"Entering main loop (polling every 60s, {tf_str})...")

        while self._running:
            try:
                self._fetch_live_prices()

                if self._is_daily_close():
                    self.last_daily_check = time.time()
                    self._process_daily_signals()

                if self.dual_tf and self._is_4h_close():
                    self.last_4h_check = time.time()
                    self._process_4h_signals()

                self._print_status()

                # Sleep in small chunks for responsive Ctrl+C
                for _ in range(60):
                    if not self._running:
                        break
                    await asyncio.sleep(1)

            except KeyboardInterrupt:
                break
            except Exception as e:
                log.error(f"Loop error: {e}", exc_info=True)
                for _ in range(30):
                    if not self._running:
                        break
                    await asyncio.sleep(1)

        # Shutdown
        log.info("Shutting down...")
        self.tts.speak(f"Cascade bot shutting down. Final equity: {self.equity:.0f} dollars.")
        self._print_status()

        # Save trade log
        if self.trades:
            trades_data = [
                {
                    "symbol": t.symbol,
                    "side": t.side.value,
                    "entry": t.entry_price,
                    "exit": t.exit_price,
                    "pnl": round(t.pnl, 2),
                    "pnl_pct": round(t.pnl_pct, 2),
                    "reason": t.exit_reason,
                    "entry_time": t.entry_time,
                    "exit_time": t.exit_time,
                }
                for t in self.trades
            ]
            log_path = Path("cascade_trades.json")
            log_path.write_text(json.dumps(trades_data, indent=2))
            log.info(f"Trade log saved: {log_path}")


def main():
    ap = argparse.ArgumentParser(description="Cascade Live Bot — [4,5,8,9,13,45] Momentum")
    ap.add_argument(
        "--symbols", nargs="+",
        default=["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "AVAX", "ADA"],
        help="Symbols to trade (default: 8 OOS-validated coins, LINK+DOT dropped)",
    )
    ap.add_argument("--balance", type=float, default=10000, help="Starting balance (default: $10,000)")
    ap.add_argument("--position-frac", type=float, default=0.10, help="Daily layer: fraction of equity per position (default: 0.10)")
    ap.add_argument("--position-frac-4h", type=float, default=0.05, help="4h layer: fraction of equity per position (default: 0.05)")
    ap.add_argument("--voice", action="store_true", help="Enable TTS announcements")
    ap.add_argument("--no-4h", action="store_true", help="Disable 4h layer (daily only)")
    ap.add_argument("--vol-scaling", action="store_true", help="Enable Barroso-Santa-Clara vol scaling (cuts DD ~6pp)")
    ap.add_argument("--target-vol", type=float, default=0.30, help="Annualized target volatility for vol scaling")
    args = ap.parse_args()

    bot = CascadeLiveBot(
        symbols=args.symbols,
        balance=args.balance,
        position_frac=args.position_frac,
        position_frac_4h=args.position_frac_4h,
        voice=args.voice,
        dual_tf=not args.no_4h,
        vol_scaling=args.vol_scaling,
        target_vol=args.target_vol,
    )

    def handle_signal(sig, frame):
        print("\n  Ctrl+C received. Shutting down...")
        bot._running = False
    signal.signal(signal.SIGINT, handle_signal)

    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        bot._print_status()
        print("  Bot stopped.")


if __name__ == "__main__":
    main()
