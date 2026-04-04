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

Performance (head-to-head, 10 coins OOS):
  OOS Sharpe: 0.842 | Calmar: 1.065 | Return/day held: 6.38%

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
    Main loop for the [4,5,8,9,13,45] Harmonic Momentum Cascade.

    Checks daily candle close, computes 6-period momentum alignment,
    enters long when all align, exits when any breaks.
    """

    def __init__(
        self,
        symbols: List[str],
        balance: float = 10000.0,
        position_frac: float = 0.10,  # 10% of equity per position
        voice: bool = False,
    ):
        self.symbols = symbols
        self.balance = balance
        self.position_frac = position_frac

        # Signal engines — one per symbol
        self.engines: Dict[str, CascadeSignalEngine] = {}
        for sym in symbols:
            binance_sym = f"{sym}USDT"
            ccxt_sym = f"{sym}/USDT"
            cfg = CascadeConfig(symbol=binance_sym, ccxt_symbol=ccxt_sym)
            self.engines[sym] = CascadeSignalEngine(cfg)

        self.executor = CascadePaperExecutor()
        self.tts = TTSAnnouncer(enabled=voice)

        # Live price feed
        self._exchange = ccxt.binance({"enableRateLimit": True})
        self._exchange.load_markets()
        self.live_prices: Dict[str, float] = {}

        # State
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.equity = balance
        self.peak_equity = balance
        self.max_drawdown = 0.0
        self.last_daily_check: float = 0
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

    def initialize(self):
        log.info("Initializing Cascade Bot — %d symbols, $%.0f balance", len(self.symbols), self.balance)
        for sym, engine in self.engines.items():
            log.info(f"  Loading {sym}...")
            engine.initialize()

        self._fetch_live_prices()

        # Check if we should already be in positions (alignment == 6 at startup)
        for sym, engine in self.engines.items():
            if engine.alignment == 6:
                price = self._get_price(sym)
                if price > 0:
                    qty = (self.equity * self.position_frac) / price
                    signal = Signal(
                        symbol=engine.cfg.symbol, side=Side.LONG,
                        mode=SignalMode.MOMENTUM, strength=1.0,
                        entry_price=price, sl_price=0.0, tp_price=0.0,
                        atr=engine._compute_atr(), regime=Regime.TRENDING,
                        reasons=["cascade_startup: already aligned 6/6"],
                    )
                    engine.in_position = True
                    pos = self.executor.open_position(signal, qty)
                    self.positions[sym] = pos
                    log.info("  %s: ENTERING at startup (6/6 aligned @ %.2f)", sym, price)

        coin_str = ", ".join(self.symbols)
        self.tts.speak(
            f"Cascade trading bot initialized. Monitoring {len(self.symbols)} coins "
            f"on daily candles. Strategy: 4, 5, 8, 9, 13, 45 momentum cascade."
        )
        log.info("Initialization complete. Entering main loop.")

    def _process_daily_signals(self):
        """Refresh all engines and process signals."""
        log.info("Daily candle check — refreshing all engines...")

        for sym, engine in self.engines.items():
            engine.refresh()
            signal = engine.generate_signal()

            if signal is None:
                continue

            current_price = self._get_price(sym)
            if current_price <= 0:
                continue

            if signal.side == Side.LONG and sym not in self.positions:
                # ENTRY
                qty = (self.equity * self.position_frac) / current_price
                signal.entry_price = current_price
                pos = self.executor.open_position(signal, qty)
                self.positions[sym] = pos
                self.tts.speak(f"Entering long {sym} at {current_price:.0f}. All six momentums aligned.")

            elif signal.side == Side.SHORT and sym in self.positions:
                # EXIT (signal.side == SHORT means "exit long")
                pos = self.positions[sym]
                trade = self.executor.close_position(pos, current_price, "CASCADE_BREAK")
                self._record_trade(trade, sym)
                broken = [p for p, v in engine.momentums.items() if not v]
                self.tts.speak(
                    f"Exiting {sym}. Momentum broke on periods {broken}. "
                    f"PnL: {trade.pnl_pct:+.1f} percent."
                )

    def _record_trade(self, trade: Trade, symbol: str):
        self.trades.append(trade)
        self.equity += trade.pnl
        self.peak_equity = max(self.peak_equity, self.equity)
        dd = (self.peak_equity - self.equity) / self.peak_equity * 100
        self.max_drawdown = max(self.max_drawdown, dd)
        del self.positions[symbol]

    def _write_state_file(self):
        """Write shared state JSON for the web dashboard."""
        unrealized = 0.0
        positions_data = {}
        for sym, pos in self.positions.items():
            price = self._get_price(sym)
            pnl = (price - pos.entry_price) * pos.quantity if price > 0 else 0.0
            unrealized += pnl
            positions_data[sym] = {
                "side": pos.side.value, "entry": pos.entry_price,
                "qty": pos.quantity, "pnl": round(pnl, 2),
            }

        alignment_data = {}
        for sym, engine in self.engines.items():
            s = engine.get_status()
            alignment_data[sym] = {
                "alignment": s["alignment"],
                "momentums": {str(k): v for k, v in s["momentums"].items()},
                "in_position": s["in_position"],
            }

        state = {
            "bot": "cascade",
            "strategy": "[4,5,8,9,13,45] Harmonic Momentum Cascade",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "symbols": self.symbols,
            "equity": round(self.equity, 2),
            "balance": round(self.balance, 2),
            "unrealized": round(unrealized, 2),
            "max_drawdown": round(self.max_drawdown, 2),
            "positions": positions_data,
            "alignment": alignment_data,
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
        """Check if we're near a daily candle close (00:00 UTC)."""
        now = time.time()
        secs_into_day = now % 86400
        near_close = secs_into_day < 300 or secs_into_day > 86100  # within 5 min of midnight UTC
        time_since_check = now - self.last_daily_check
        return near_close and time_since_check > 600  # don't recheck within 10 min

    def _print_status(self):
        """Console dashboard."""
        unrealized = 0.0
        for sym, pos in self.positions.items():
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

        print(f"\n{'='*70}")
        print(f"  CASCADE [4,5,8,9,13,45] | {now} | PAPER | next daily: {hrs_to_next:.1f}h")
        print(f"{'='*70}")
        print(f"  Equity: ${self.equity + unrealized:,.2f} ({total_pnl_pct:+.1f}%)")
        print(f"  Realized: ${realized_pnl:+,.2f} | Unrealized: ${unrealized:+,.2f} | DD: {self.max_drawdown:.1f}%")
        print(f"  Trades: {len(self.trades)} (W:{wins} L:{losses} WR:{wr:.0f}%) | Positions: {n_pos}/{len(self.symbols)}")
        print(f"{'─'*70}")
        print(f"  {'COIN':<6} {'PRICE':>10} {'ALIGNMENT':>10} {'4d':>4} {'5d':>4} {'8d':>4} {'9d':>4} {'13d':>4} {'45d':>4}  STATUS")
        print(f"{'─'*70}")

        for sym in self.symbols:
            engine = self.engines[sym]
            status = engine.get_status()
            price = self._get_price(sym)
            align = status["alignment"]
            moms = status["momentums"]

            # Momentum indicators
            indicators = ""
            for p in [4, 5, 8, 9, 13, 45]:
                indicators += f"  {'++' if moms.get(p, False) else '--':>4}"

            pos = self.positions.get(sym)
            if pos:
                pos_pnl = (price - pos.entry_price) * pos.quantity
                pnl_str = f"LONG {'+'if pos_pnl>=0 else ''}${pos_pnl:,.0f}"
            elif align == 6:
                pnl_str = "READY"
            else:
                pnl_str = "FLAT"

            print(f"  {sym:<6} ${price:>10,.2f} {align:>7}/6 {indicators}  {pnl_str}")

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
        """Main loop — poll every 60s, act on daily candle closes."""
        self.initialize()
        self._print_status()

        log.info("Entering main loop (polling every 60s, acting on daily close)...")

        while self._running:
            try:
                self._fetch_live_prices()

                if self._is_daily_close():
                    self.last_daily_check = time.time()
                    self._process_daily_signals()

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
        default=["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "AVAX", "ADA", "LINK", "DOT"],
        help="Symbols to trade (default: all 10 OOS-validated coins)",
    )
    ap.add_argument("--balance", type=float, default=10000, help="Starting balance (default: $10,000)")
    ap.add_argument("--position-frac", type=float, default=0.10, help="Fraction of equity per position (default: 0.10)")
    ap.add_argument("--voice", action="store_true", help="Enable TTS announcements")
    args = ap.parse_args()

    bot = CascadeLiveBot(
        symbols=args.symbols,
        balance=args.balance,
        position_frac=args.position_frac,
        voice=args.voice,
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
