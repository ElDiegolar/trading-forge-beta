#!/usr/bin/env python3
"""
LTF Live Bot — Low-Timeframe Multi-Strategy Paper Trader
=========================================================
Runs the 4 deployable LTF strategies from the 5yr CUDA sweep:
  - ETH 5m VWAP reversion (Tier 1)
  - ADA 15m Multi-factor (Tier 1)
  - XRP 15m Multi-factor (Tier 2)
  - DOGE 15m Multi-factor (Tier 2)

Architecture mirrors cascade_live.py: rolling cache, incremental fetch,
position persistence, trade events, SL/TP execution, TTS announcements.

Usage:
    python ltf_live.py                     # all 4 strategies
    python ltf_live.py --tier 1            # Tier 1 only (ETH + ADA)
    python ltf_live.py --balance 5000      # custom starting balance
"""
import argparse
import asyncio
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from ltf_signal import LTFSignalEngine, LTFConfig, INTERVAL_SECONDS
from ml_signal_v8 import MLSignalEngine, MLConfig as MLSignalConfig
from saty_atr_signal import SatyATREngine, SatyConfig
from models import Position, Trade, Signal, Side, SignalMode, Regime

log = logging.getLogger("ltf_live")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(Path(__file__).parent / "ltf_live.log"),
        logging.StreamHandler(),
    ],
)

STATE_FILE = Path(__file__).parent / "ltf_state.json"
CONFIG_FILE = Path(__file__).parent / "ltf_config.json"


class PaperExecutor:
    """Simulates order execution with slippage."""
    COST_PCT = 0.0006

    def open_position(self, signal: Signal, qty: float) -> Position:
        return Position(
            symbol=signal.symbol, side=signal.side,
            entry_price=signal.entry_price, quantity=qty,
            sl_price=signal.sl_price, tp_price=signal.tp_price,
        )

    def close_position(self, pos: Position, current_price: float, reason: str) -> Trade:
        if pos.side == Side.LONG:
            pnl = (current_price - pos.entry_price) * pos.quantity
        else:
            pnl = (pos.entry_price - current_price) * pos.quantity
        cost = (pos.entry_price + current_price) * pos.quantity * self.COST_PCT
        pnl -= cost
        pnl_pct = pnl / (pos.entry_price * pos.quantity) * 100 if pos.entry_price > 0 else 0
        return Trade(
            symbol=pos.symbol, side=pos.side,
            entry_price=pos.entry_price, exit_price=current_price,
            quantity=pos.quantity, pnl=pnl, pnl_pct=pnl_pct,
            entry_time=pos.entry_time, exit_time=time.time(),
            exit_reason=reason, mode=SignalMode.MOMENTUM, regime=Regime.NEUTRAL,
        )


class LTFLiveBot:
    def __init__(self, config: dict, balance: float = 10_000.0, tier_filter: int = 0):
        self.config = config
        self.balance = balance
        self.equity = balance
        self.peak_equity = balance
        self.max_drawdown = 0.0
        self.executor = PaperExecutor()
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.trade_events: List[dict] = []
        self.engines: Dict[str, object] = {}  # LTFSignalEngine or MLSignalEngine
        self._running = True

        # Build engines from config
        global_cfg = config.get("global", {})
        for strat in config.get("strategies", []):
            if tier_filter > 0 and strat.get("tier", 0) > tier_filter:
                continue
            key = f"{strat['coin']}_{strat['timeframe']}_{strat['strategy']}"
            params = strat.get("params", {})

            if strat["strategy"] == "ml_v8":
                # ML engine
                ml_cfg = MLSignalConfig(
                    symbol=strat["coin"],
                    ccxt_symbol=strat["ccxt_symbol"],
                    timeframe=strat["timeframe"],
                    sl_pct=params.get("sl_pct", 0.8),
                    tp_pct=params.get("tp_pct", 1.5),
                    long_threshold=params.get("long_threshold", 0.70),
                    short_threshold=params.get("short_threshold", 0.30),
                    prediction_horizon=params.get("prediction_horizon", 12),
                    target_threshold_pct=params.get("target_threshold_pct", 0.5),
                    min_hold_bars=params.get("min_hold_bars", 8),
                    retrain_interval=params.get("retrain_interval", 5000),
                    reentry_cooldown_bars=global_cfg.get("reentry_cooldown_bars", 3),
                )
                self.engines[key] = MLSignalEngine(ml_cfg)
            elif strat["strategy"] == "saty_atr":
                # Saty ATR Levels engine — ATR-based Fibonacci trigger grid
                saty_cfg = SatyConfig(
                    symbol=strat["coin"],
                    ccxt_symbol=strat["ccxt_symbol"],
                    timeframe=strat["timeframe"],
                    trading_mode=params.get("trading_mode", "day"),
                    atr_length=params.get("atr_length", 14),
                    trigger_pct=params.get("trigger_pct", 0.236),
                    fast_ema=params.get("fast_ema", 8),
                    pivot_ema=params.get("pivot_ema", 21),
                    slow_ema=params.get("slow_ema", 34),
                    sl_mult=params.get("sl_mult", 0.236),
                    tp_mult=params.get("tp_mult", 1.0),
                    reentry_cooldown_bars=global_cfg.get("reentry_cooldown_bars", 3),
                    sl_pct=params.get("sl_pct", 1.0),
                    tp_pct=params.get("tp_pct", 2.0),
                )
                self.engines[key] = SatyATREngine(saty_cfg)
            else:
                # LTF signal engine (VWAP reversion / multi-factor)
                cfg = LTFConfig(
                    symbol=strat["coin"],
                    ccxt_symbol=strat["ccxt_symbol"],
                    timeframe=strat["timeframe"],
                    strategy=strat["strategy"],
                    vwap_window=params.get("vwap_window", 12),
                    dev_threshold_pct=params.get("dev_threshold_pct", 2.0),
                    ema_fast=params.get("ema_fast", 8),
                    ema_slow=params.get("ema_slow", 30),
                    bb_period=params.get("bb_period", 20),
                    bb_std=params.get("bb_std", 2.5),
                    rsi_period=params.get("rsi_period", 14),
                    vol_sma_period=params.get("vol_sma_period", 20),
                    score_threshold=params.get("score_threshold", 0.5),
                    sl_pct=params.get("sl_pct", 1.0),
                    tp_pct=params.get("tp_pct", 1.5),
                    max_hold_bars=params.get("max_hold_bars", 48),
                    reentry_cooldown_bars=global_cfg.get("reentry_cooldown_bars", 3),
                )
                self.engines[key] = LTFSignalEngine(cfg)

        self.risk_pct = global_cfg.get("risk_per_trade_pct", 2.0) / 100
        self.max_exposure_pct = global_cfg.get("max_total_exposure_pct", 50) / 100

    def initialize(self):
        log.info("Initializing LTF Bot: %d engines", len(self.engines))
        for key, engine in self.engines.items():
            log.info("  %s ...", key)
            engine.initialize()

        self._restore_state()
        log.info(
            "LTF Bot ready. Equity=$%.2f, %d engines, %d positions restored.",
            self.equity, len(self.engines), len(self.positions),
        )

    def _process_signals(self):
        """Refresh all engines and process signals."""
        total_exposure = sum(p.entry_price * p.quantity for p in self.positions.values())
        exposure_limit = self.equity * self.max_exposure_pct

        for key, engine in self.engines.items():
            engine.refresh()
            signal = engine.generate_signal()
            if signal is None:
                continue

            cfg = engine.cfg
            price = float(engine.df["close"].iloc[-1]) if engine.df is not None and len(engine.df) > 0 else 0
            if price <= 0:
                continue

            if signal.side in (Side.LONG, Side.SHORT) and key not in self.positions:
                # Entry
                # Honor engine-supplied SL/TP if both are set and SL is on the
                # correct side of entry (e.g. Saty ATR triggers). Otherwise
                # derive from cfg percentages.
                engine_levels_valid = (
                    signal.sl_price > 0 and signal.tp_price > 0 and (
                        (signal.side == Side.LONG and signal.sl_price < price) or
                        (signal.side == Side.SHORT and signal.sl_price > price)
                    )
                )
                if engine_levels_valid:
                    sl_dist = abs(price - signal.sl_price)
                else:
                    sl_dist = price * cfg.sl_pct / 100
                if sl_dist <= 0:
                    continue
                qty = (self.equity * self.risk_pct) / sl_dist
                notional = qty * price
                if notional > self.equity * 0.95:
                    qty = self.equity * 0.95 / price
                if total_exposure + qty * price > exposure_limit:
                    log.info("  %s: exposure limit — skipped", key)
                    continue

                if not engine_levels_valid:
                    if signal.side == Side.LONG:
                        signal.sl_price = price - sl_dist
                        signal.tp_price = price + price * cfg.tp_pct / 100
                    else:
                        signal.sl_price = price + sl_dist
                        signal.tp_price = price - price * cfg.tp_pct / 100

                signal.entry_price = price
                pos = self.executor.open_position(signal, qty)
                self.positions[key] = pos
                engine.confirm_entry()
                total_exposure += qty * price

                self._record_event(
                    symbol=cfg.symbol, layer=f"{cfg.timeframe}_{cfg.strategy}",
                    kind="entry", price=price, qty=qty,
                    reason=signal.reasons[0] if signal.reasons else "entry",
                )
                log.info(
                    "OPEN %s %s @ %.4f qty=%.6f notional=$%.2f",
                    signal.side.value, key, price, qty, qty * price,
                )

            elif signal.side == Side.SHORT and key in self.positions:
                # Exit
                pos = self.positions[key]
                reason = signal.reasons[0] if signal.reasons else "exit"
                trade = self.executor.close_position(pos, price, reason)
                self._record_trade(trade, key)
                engine.confirm_exit()
                log.info(
                    "CLOSE %s @ %.4f | PnL: $%.2f (%.1f%%) | %s",
                    key, price, trade.pnl, trade.pnl_pct, reason,
                )
            elif signal.side == Side.SHORT and key not in self.positions:
                # Phantom safety net
                log.warning("%s: phantom exit — clearing engine state", key)
                engine.confirm_exit()

        # Check SL/TP on all open positions
        for key, pos in list(self.positions.items()):
            engine = self.engines.get(key)
            if engine is None or engine.df is None or len(engine.df) == 0:
                continue
            high = float(engine.df["high"].iloc[-1])
            low = float(engine.df["low"].iloc[-1])
            price = float(engine.df["close"].iloc[-1])
            exited = False
            exit_price = 0

            if pos.side == Side.LONG:
                if low <= pos.sl_price:
                    exit_price, exited = pos.sl_price, True
                elif high >= pos.tp_price:
                    exit_price, exited = pos.tp_price, True
            else:
                if high >= pos.sl_price:
                    exit_price, exited = pos.sl_price, True
                elif low <= pos.tp_price:
                    exit_price, exited = pos.tp_price, True

            if exited:
                reason = "sl_hit" if (pos.side == Side.LONG and exit_price <= pos.sl_price) or \
                                     (pos.side == Side.SHORT and exit_price >= pos.sl_price) else "tp_hit"
                trade = self.executor.close_position(pos, exit_price, reason)
                self._record_trade(trade, key)
                if key in self.engines:
                    self.engines[key].confirm_exit()
                log.info(
                    "CLOSE %s @ %.4f | PnL: $%.2f (%.1f%%) | %s",
                    key, exit_price, trade.pnl, trade.pnl_pct, reason,
                )

    def _record_event(self, **kwargs):
        kwargs["timestamp"] = time.time()
        self.trade_events.append(kwargs)

    def _record_trade(self, trade: Trade, key: str):
        self.trades.append(trade)
        self.equity += trade.pnl
        self.peak_equity = max(self.peak_equity, self.equity)
        dd = (self.peak_equity - self.equity) / self.peak_equity * 100
        self.max_drawdown = max(self.max_drawdown, dd)
        del self.positions[key]

        parts = key.split("_", 1)
        sym = parts[0] if parts else key
        layer = parts[1] if len(parts) > 1 else "?"
        self._record_event(
            symbol=sym, layer=layer, kind="exit",
            price=trade.exit_price, qty=trade.quantity,
            reason=trade.exit_reason, pnl=trade.pnl, pnl_pct=trade.pnl_pct,
        )

    def _write_state(self):
        positions_data = {}
        for key, pos in self.positions.items():
            positions_data[key] = {
                "side": pos.side.value, "entry": pos.entry_price,
                "qty": pos.quantity, "sl_price": pos.sl_price,
                "tp_price": pos.tp_price, "entry_time": pos.entry_time,
            }

        state = {
            "bot": "ltf_multi",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "equity": round(self.equity, 2),
            "balance": round(self.balance, 2),
            "peak_equity": round(self.peak_equity, 2),
            "max_drawdown": round(self.max_drawdown, 2),
            "positions": positions_data,
            "engine_states": {k: e.to_state() for k, e in self.engines.items()},
            "trade_events": self.trade_events[-500:],
            "engines": {k: e.get_status() for k, e in self.engines.items()},
            "trades": [
                {"symbol": t.symbol, "pnl": round(t.pnl, 2), "pnl_pct": round(t.pnl_pct, 2),
                 "reason": t.exit_reason, "exit_time": t.exit_time}
                for t in self.trades[-50:]
            ],
        }
        STATE_FILE.write_text(json.dumps(state, indent=2))

    def _restore_state(self):
        if not STATE_FILE.exists():
            return
        try:
            prior = json.loads(STATE_FILE.read_text())
        except Exception as e:
            log.warning("Could not read state: %s", e)
            return

        eq = prior.get("equity")
        if eq is not None:
            self.equity = float(eq)
            self.balance = float(prior.get("balance", self.balance))
            self.peak_equity = float(prior.get("peak_equity", self.equity))
            self.max_drawdown = float(prior.get("max_drawdown", 0))
            log.info("  state restored: equity=$%.2f dd=%.1f%%", self.equity, self.max_drawdown)

        self.trade_events = list(prior.get("trade_events", []))

        for key, es in prior.get("engine_states", {}).items():
            if key in self.engines:
                self.engines[key].load_state(es)

        for key, p in prior.get("positions", {}).items():
            try:
                side = Side.LONG if str(p.get("side", "long")).lower() in ("long", "buy") else Side.SHORT
                self.positions[key] = Position(
                    symbol=key.split("_")[0], side=side,
                    entry_price=float(p["entry"]), quantity=float(p["qty"]),
                    sl_price=float(p.get("sl_price", 0)), tp_price=float(p.get("tp_price", 0)),
                    entry_time=float(p.get("entry_time", time.time())),
                )
                log.info("  position restored: %s @ %.4f", key, float(p["entry"]))
            except Exception as e:
                log.warning("  could not restore %s: %s", key, e)

    def _print_status(self):
        unrealized = 0
        for key, pos in self.positions.items():
            engine = self.engines.get(key)
            if engine and engine.df is not None and len(engine.df) > 0:
                price = float(engine.df["close"].iloc[-1])
                if pos.side == Side.LONG:
                    unrealized += (price - pos.entry_price) * pos.quantity
                else:
                    unrealized += (pos.entry_price - price) * pos.quantity

        realized = self.equity - self.balance
        total = realized + unrealized
        print(f"\n{'='*60}")
        print(f"  LTF BOT | {datetime.now().strftime('%H:%M:%S')}")
        print(f"  Equity: ${self.equity + unrealized:,.2f} "
              f"(realized: ${realized:+,.2f} | unrealized: ${unrealized:+,.2f})")
        print(f"  Positions: {len(self.positions)} | Trades: {len(self.trades)} | DD: {self.max_drawdown:.1f}%")
        for key, engine in self.engines.items():
            s = engine.get_status()
            pos_str = f"HOLDING ({engine.bars_held}b)" if s["in_position"] else "FLAT"
            print(f"  {key:40} ${s['price']:>10,.4f} {pos_str}")
        print(f"{'='*60}\n")
        self._write_state()

    async def run(self):
        self.initialize()
        self._print_status()

        # Determine poll intervals per timeframe
        tf_set = set(e.cfg.timeframe for e in self.engines.values())
        log.info("Entering main loop (TFs: %s, poll every 60s)...", tf_set)

        while self._running:
            try:
                now = time.time()

                # Check if any timeframe bar just closed
                for tf in tf_set:
                    bar_secs = INTERVAL_SECONDS.get(tf, 300)
                    secs_into_bar = now % bar_secs
                    if secs_into_bar < 120:  # within 2 min of bar close
                        self._process_signals()
                        break

                self._print_status()

                for _ in range(60):
                    if not self._running:
                        break
                    await asyncio.sleep(1)

            except KeyboardInterrupt:
                break
            except Exception as e:
                log.error("Loop error: %s", e, exc_info=True)
                await asyncio.sleep(30)

        log.info("LTF Bot shutting down. Equity: $%.2f", self.equity)


def main():
    ap = argparse.ArgumentParser(description="LTF Multi-Strategy Live Bot")
    ap.add_argument("--balance", type=float, default=10_000)
    ap.add_argument("--tier", type=int, default=0, help="0=all, 1=Tier1 only, 2=Tier1+2")
    args = ap.parse_args()

    config = json.loads(CONFIG_FILE.read_text())
    bot = LTFLiveBot(config, balance=args.balance, tier_filter=args.tier)
    asyncio.run(bot.run())


if __name__ == "__main__":
    main()
