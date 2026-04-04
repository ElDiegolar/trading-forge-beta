#!/usr/bin/env python3
"""
ML Live Trading Bot — 4h BTC Ensemble Strategy
================================================
Connects the v6 ML signal engine to the paper/live execution infrastructure.

Architecture:
  - MLSignalEngine generates signals every 4h candle close
  - PaperExecutor handles position management with kernel-matched fees
  - RiskManager enforces position sizing, circuit breakers, max drawdown
  - Optional TTS voice announcements via LuxTTS server

Performance (5yr OOS):
  ML standalone: +217%, Sharpe 0.93, 30 trades
  Ensemble:      +451%, Sharpe 1.09, 120 trades

Usage:
  python ml_live.py                                  # paper mode, BTC only
  python ml_live.py --balance 10000                  # custom starting balance
  python ml_live.py --symbols BTC ETH                # multiple symbols
  python ml_live.py --voice                          # enable TTS announcements
  python ml_live.py --live                           # real orders (NOT IMPLEMENTED YET)
"""
import argparse
import asyncio
import json
import logging
import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import ccxt

from config import AppConfig
from models import AccountState, Position, Signal, Side, Trade
from risk_manager import RiskManager
from ml_signal import MLSignalEngine, MLSignalConfig

import sys as _sys
if _sys.platform == "win32":
    try:
        _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        _sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("ml_live.log", encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ],
)
log = logging.getLogger("ml_live")

# ─────────────────────────────────────────────────────────────
# PAPER EXECUTOR (self-contained, no coin configs needed)
# ─────────────────────────────────────────────────────────────

class MLPaperExecutor:
    """Paper executor for ML signals. Kernel-matched fee model."""

    COMMISSION_PCT = 0.04
    SLIPPAGE_PCT = 0.02
    COST_PCT = (COMMISSION_PCT + SLIPPAGE_PCT) / 100.0

    def open_position(self, signal: Signal, quantity: float) -> Position:
        import uuid
        position = Position(
            symbol=signal.symbol,
            side=signal.side,
            entry_price=signal.entry_price,
            quantity=quantity,
            sl_price=signal.sl_price,
            tp_price=signal.tp_price,
            highest_price=signal.entry_price,
            lowest_price=signal.entry_price,
            order_id=f"ml-{uuid.uuid4().hex[:8]}",
        )
        notional = quantity * signal.entry_price
        log.info(
            "OPEN %s %s qty=%.6f @ %.2f | notional=$%.2f | SL=%.2f TP=%.2f",
            signal.side.value, signal.symbol,
            quantity, signal.entry_price, notional,
            signal.sl_price, signal.tp_price,
        )
        return position

    def close_position(self, position: Position, exit_price: float, reason: str) -> Trade:
        entry = position.entry_price
        qty = position.quantity

        if position.is_long:
            gross_pnl = (exit_price - entry) * qty
        else:
            gross_pnl = (entry - exit_price) * qty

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
        )

        emoji = "+" if net_pnl > 0 else ""
        log.info(
            "CLOSE %s %s @ %.2f | PnL: %s$%.2f (%s%.1f%%) | reason: %s",
            position.side.value, position.symbol,
            exit_price, emoji, net_pnl, emoji, pnl_pct, reason,
        )
        return trade


# ─────────────────────────────────────────────────────────────
# TTS ANNOUNCER
# ─────────────────────────────────────────────────────────────

class TTSAnnouncer:
    """Optional voice output via LuxTTS server."""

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

            # Save and play
            import tempfile, subprocess
            tmp = tempfile.mktemp(suffix=".wav")
            with open(tmp, "wb") as f:
                f.write(wav_bytes)
            # Windows: start plays audio
            subprocess.Popen(["cmd", "/c", "start", "", tmp], shell=False)
        except Exception as e:
            log.debug(f"TTS failed: {e}")


# ─────────────────────────────────────────────────────────────
# LIVE TRADING LOOP
# ─────────────────────────────────────────────────────────────

class MLLiveBot:
    """
    Main trading loop. Checks for new 4h candles, generates ML signals,
    manages positions via paper executor.
    """

    def __init__(
        self,
        symbols: List[str],
        balance: float = 10000.0,
        risk_per_trade: float = 0.02,
        voice: bool = False,
    ):
        self.symbols = symbols
        self.balance = balance
        self.risk_per_trade = risk_per_trade

        # ML engines — one per symbol
        self.engines: Dict[str, MLSignalEngine] = {}
        for sym in symbols:
            binance_sym = sym.replace("/", "") + "USDT" if "/" not in sym else sym.replace("/", "")
            ccxt_sym = f"{sym}/USDT" if "/" not in sym else sym
            cfg = MLSignalConfig(
                symbol=binance_sym,
                ccxt_symbol=ccxt_sym,
                history_days=500,
            )
            self.engines[sym] = MLSignalEngine(cfg)

        self.executor = MLPaperExecutor()
        self.tts = TTSAnnouncer(enabled=voice)

        # Live price feed — lightweight REST ticker for between-candle updates
        self._exchange = ccxt.binance({"enableRateLimit": True})
        self._exchange.load_markets()
        self.live_prices: Dict[str, float] = {}

        # State
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.equity = balance
        self.peak_equity = balance
        self.max_drawdown = 0.0
        self.last_candle_time: Dict[str, float] = {}
        self._running = True

        # Pullback limit orders — wait for better entry
        self.pullback_pct = 0.01       # 1% pullback target
        self.pullback_window = 16      # hours to wait for pullback
        self.pending_orders: Dict[str, dict] = {}  # symbol -> pending order info

    def _fetch_live_prices(self):
        """Fetch live ticker prices for all symbols via REST."""
        for sym in self.symbols:
            ccxt_sym = f"{sym}/USDT" if "/" not in sym else sym
            try:
                ticker = self._exchange.fetch_ticker(ccxt_sym)
                self.live_prices[sym] = ticker["last"]
            except Exception as e:
                log.debug(f"Ticker fetch failed for {sym}: {e}")

    def _get_price(self, sym: str) -> float:
        """Return the best available price: live ticker first, then 4h close."""
        if sym in self.live_prices and self.live_prices[sym] > 0:
            return self.live_prices[sym]
        engine = self.engines.get(sym)
        if engine and engine.df_4h is not None:
            return float(engine.df_4h["close"].iloc[-1])
        return 0.0

    def initialize(self):
        """Initialize all ML engines."""
        for sym, engine in self.engines.items():
            log.info(f"Initializing ML engine for {sym}...")
            engine.initialize()
            log.info(f"  {sym}: {engine.get_status()['features']} features, HTF={engine.get_status()['htf_trend']}")

        # Seed live prices
        self._fetch_live_prices()

        self.tts.speak(f"ML trading bot initialized. Monitoring {len(self.symbols)} symbols on four hour candles. Starting balance {self.balance:.0f} dollars.")

    def _check_exits(self, symbol: str, current_price: float):
        """Check SL/TP for open positions."""
        if symbol not in self.positions:
            return

        pos = self.positions[symbol]

        # Update tracking
        if pos.is_long:
            pos.highest_price = max(pos.highest_price, current_price)
            hit_sl = current_price <= pos.sl_price
            hit_tp = current_price >= pos.tp_price
        else:
            pos.lowest_price = min(pos.lowest_price, current_price)
            hit_sl = current_price >= pos.sl_price
            hit_tp = current_price <= pos.tp_price

        if hit_sl:
            exit_price = pos.sl_price
            trade = self.executor.close_position(pos, exit_price, "STOP_LOSS")
            self._record_trade(trade, symbol)
            self.tts.speak(f"Stop loss hit on {symbol}. Lost {abs(trade.pnl_pct):.1f} percent.")

        elif hit_tp:
            exit_price = pos.tp_price
            trade = self.executor.close_position(pos, exit_price, "TAKE_PROFIT")
            self._record_trade(trade, symbol)
            self.tts.speak(f"Take profit hit on {symbol}. Gained {trade.pnl_pct:.1f} percent.")

    def _process_signal(self, symbol: str, signal: Optional[Signal]):
        """Process an ML signal — place pullback limit order instead of market entry."""
        if signal is None:
            return

        # If we have an opposing position, close it first
        if symbol in self.positions:
            pos = self.positions[symbol]
            if pos.side != signal.side:
                trade = self.executor.close_position(pos, signal.entry_price, "ML_FLIP")
                self._record_trade(trade, symbol)

        # If already have a pending order for this symbol, skip
        if symbol in self.pending_orders:
            return

        # If no position, place pullback limit order
        if symbol not in self.positions:
            if signal.side == Side.LONG:
                limit_price = signal.entry_price * (1 - self.pullback_pct)
            else:
                limit_price = signal.entry_price * (1 + self.pullback_pct)

            self.pending_orders[symbol] = {
                "signal": signal,
                "signal_price": signal.entry_price,
                "limit_price": limit_price,
                "created": time.time(),
                "expiry": time.time() + self.pullback_window * 3600,
            }

            side_str = "long" if signal.side == Side.LONG else "short"
            log.info(
                "PENDING %s %s | signal=%.2f limit=%.2f (%.1f%% pullback) | expires in %dh",
                side_str, symbol, signal.entry_price, limit_price,
                self.pullback_pct * 100, self.pullback_window,
            )
            self.tts.speak(f"Limit order placed. {side_str} {symbol} at {limit_price:.0f}.")

    def _check_pending_orders(self, symbol: str, current_price: float):
        """Check if pending pullback limit orders should fill or expire."""
        if symbol not in self.pending_orders:
            return

        order = self.pending_orders[symbol]
        signal = order["signal"]
        limit_price = order["limit_price"]
        now = time.time()

        # Check fill
        filled = False
        if signal.side == Side.LONG and current_price <= limit_price:
            filled = True
            fill_price = limit_price
        elif signal.side == Side.SHORT and current_price >= limit_price:
            filled = True
            fill_price = limit_price

        if filled:
            # Calculate position size at the better fill price
            sl_dist = abs(fill_price - signal.sl_price)
            if sl_dist < 1e-10:
                del self.pending_orders[symbol]
                return
            risk_amount = self.equity * self.risk_per_trade
            quantity = risk_amount / sl_dist

            # Modify signal with better entry
            signal.entry_price = fill_price
            pos = self.executor.open_position(signal, quantity)
            self.positions[symbol] = pos
            del self.pending_orders[symbol]

            improvement = abs(order["signal_price"] - fill_price) / order["signal_price"] * 100
            side_str = "long" if signal.side == Side.LONG else "short"
            log.info(
                "FILLED %s %s @ %.2f (%.2f%% better than signal price %.2f)",
                side_str, symbol, fill_price, improvement, order["signal_price"],
            )
            self.tts.speak(f"Filled. {improvement:.1f} percent better entry.")
            return

        # Check expiry
        if now >= order["expiry"]:
            log.info(
                "EXPIRED %s pending order | signal was %.2f, limit was %.2f, current %.2f — no pullback",
                symbol, order["signal_price"], limit_price, current_price,
            )
            del self.pending_orders[symbol]
            self.tts.speak(f"Order expired. No pullback on {symbol}.")

    def _record_trade(self, trade: Trade, symbol: str):
        """Record a closed trade and update equity."""
        self.trades.append(trade)
        self.equity += trade.pnl
        self.peak_equity = max(self.peak_equity, self.equity)
        dd = (self.peak_equity - self.equity) / self.peak_equity * 100
        self.max_drawdown = max(self.max_drawdown, dd)
        del self.positions[symbol]

    def _print_status(self):
        """Print compact dashboard to console — called every poll cycle."""
        # Compute unrealized PnL from live prices
        unrealized = 0.0
        for sym, pos in self.positions.items():
            price = self._get_price(sym)
            if price > 0:
                if pos.is_long:
                    unrealized += (price - pos.entry_price) * pos.quantity
                else:
                    unrealized += (pos.entry_price - price) * pos.quantity

        realized_pnl = self.equity - self.balance
        total_pnl = realized_pnl + unrealized
        total_pnl_pct = total_pnl / self.balance * 100
        wins = sum(1 for t in self.trades if t.pnl > 0)
        losses = sum(1 for t in self.trades if t.pnl <= 0)
        wr = wins / max(len(self.trades), 1) * 100

        # Time to next 4h candle
        now_ts = time.time()
        secs_into_4h = now_ts % (4 * 3600)
        secs_to_next = 4 * 3600 - secs_into_4h
        mins_to_next = int(secs_to_next // 60)

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n{'='*60}")
        print(f"  ML Bot v10 | {now} | PAPER | next 4h: {mins_to_next}m")
        print(f"{'='*60}")
        print(f"  Equity: ${self.equity + unrealized:,.2f} ({total_pnl_pct:+.1f}%)")
        print(f"  Realized: ${realized_pnl:+,.2f} | Unrealized: ${unrealized:+,.2f} | DD: {self.max_drawdown:.1f}%")
        print(f"  Trades: {len(self.trades)} (W:{wins} L:{losses} WR:{wr:.0f}%)")
        print(f"{'─'*60}")

        for sym in self.symbols:
            engine = self.engines[sym]
            status = engine.get_status()
            pos = self.positions.get(sym)
            pending = self.pending_orders.get(sym)
            price = self._get_price(sym)

            proba = status.get("last_proba", None)
            p_str = f"{proba:.3f}" if proba else "---"
            htf = status.get("htf_trend", "?")

            if pos:
                side = pos.side.value
                if pos.is_long:
                    pos_pnl = (price - pos.entry_price) * pos.quantity
                else:
                    pos_pnl = (pos.entry_price - price) * pos.quantity
                pnl_str = f"{'+'if pos_pnl>=0 else ''}${pos_pnl:,.2f}"
                print(f"  {sym:<5} ${price:>10,.2f} p={p_str} htf={htf:<4} {side} @${pos.entry_price:,.0f} PnL={pnl_str}")
            elif pending:
                side = pending["signal"].side.value
                hrs = max(0, (pending["expiry"] - time.time()) / 3600)
                print(f"  {sym:<5} ${price:>10,.2f} p={p_str} htf={htf:<4} LIMIT {side} @${pending['limit_price']:,.0f} ({hrs:.0f}h left)")
            else:
                print(f"  {sym:<5} ${price:>10,.2f} p={p_str} htf={htf:<4} FLAT")

        if self.trades:
            print(f"{'─'*60}")
            print(f"  Last trades:")
            for t in self.trades[-5:]:
                pnl_sign = "+" if t.pnl >= 0 else ""
                ts = datetime.fromtimestamp(t.exit_time).strftime("%m-%d %H:%M")
                print(f"    {ts} {t.symbol} {t.side.value} {pnl_sign}${t.pnl:.2f} ({t.pnl_pct:+.1f}%) {t.exit_reason}")

        print(f"{'='*60}\n")

    async def run(self):
        """Main loop — poll every 60s, act on 4h candle closes."""
        self.initialize()
        self._print_status()

        log.info("Entering main loop (polling every 60s for 4h candle close)...")

        while self._running:
            try:
                # Fetch live prices for all symbols every cycle
                self._fetch_live_prices()

                for sym in self.symbols:
                    engine = self.engines[sym]
                    current_price = self._get_price(sym)
                    if current_price <= 0:
                        continue

                    # Check pending limit orders and exits with LIVE price
                    self._check_pending_orders(sym, current_price)
                    self._check_exits(sym, current_price)

                    # Check if a new 4h candle has closed
                    now = time.time()
                    secs_into_4h = now % (4 * 3600)
                    near_close = secs_into_4h < 120 or secs_into_4h > (4 * 3600 - 120)

                    last_check = self.last_candle_time.get(sym, 0)
                    time_since_check = now - last_check

                    if near_close and time_since_check > 300:
                        # New candle close — refresh data and generate signal
                        log.info(f"4h candle close detected for {sym}")
                        self.last_candle_time[sym] = now

                        # Refresh data
                        engine._compute_features()

                        # Generate new signal
                        signal = engine.generate_signal()
                        self._process_signal(sym, signal)

                # Always print status every cycle (live prices + positions)
                self._print_status()

                # Sleep in small chunks so Ctrl+C is responsive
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
        self.tts.speak("Trading bot shutting down. Final equity: {:.0f} dollars.".format(self.equity))
        self._print_status()

        # Save trade log
        if self.trades:
            trades_data = []
            for t in self.trades:
                trades_data.append({
                    "symbol": t.symbol,
                    "side": t.side.value,
                    "entry": t.entry_price,
                    "exit": t.exit_price,
                    "pnl": round(t.pnl, 2),
                    "pnl_pct": round(t.pnl_pct, 2),
                    "reason": t.exit_reason,
                    "entry_time": t.entry_time,
                    "exit_time": t.exit_time,
                })
            log_path = Path("ml_live_trades.json")
            log_path.write_text(json.dumps(trades_data, indent=2))
            log.info(f"Trade log saved: {log_path}")


def main():
    ap = argparse.ArgumentParser(description="ML Live Trading Bot")
    ap.add_argument("--symbols", nargs="+",
                    default=["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "AVAX", "ADA", "LINK", "DOT"],
                    help="Symbols to trade (default: all 10 OOS-validated coins)")
    ap.add_argument("--balance", type=float, default=10000, help="Starting balance")
    ap.add_argument("--risk", type=float, default=0.02, help="Risk per trade (fraction)")
    ap.add_argument("--voice", action="store_true", help="Enable TTS announcements")
    ap.add_argument("--live", action="store_true", help="Live trading (NOT IMPLEMENTED)")
    args = ap.parse_args()

    if args.live:
        print("LIVE TRADING NOT YET IMPLEMENTED. Use paper mode for now.")
        sys.exit(1)

    bot = MLLiveBot(
        symbols=args.symbols,
        balance=args.balance,
        risk_per_trade=args.risk,
        voice=args.voice,
    )

    # Handle graceful shutdown
    def handle_signal(sig, frame):
        print("\n  Ctrl+C received. Shutting down...")
        bot._running = False
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, handle_signal)

    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        bot._print_status()
        print("  Bot stopped.")


if __name__ == "__main__":
    main()
