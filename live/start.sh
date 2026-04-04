#!/bin/bash
# ============================================================
# ML Trading Bot v10 + Web Dashboard — Full Stack Launcher
# ============================================================
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8

SYMBOLS="BTC ETH SOL BNB XRP DOGE AVAX ADA LINK DOT"
BALANCE=10000
DASH_PORT=5050

echo "============================================================"
echo "  ML Trading Bot v10 — 10 Coins"
echo "  8.6yr validated | Ensemble Sharpe 1.11 | 144 folds"
echo "============================================================"
echo "  Symbols: $SYMBOLS"
echo "  Balance: \$$BALANCE"
echo "  Dashboard: http://localhost:$DASH_PORT"
echo "============================================================"
echo ""

# Start dashboard in background
echo "[1/2] Starting web dashboard on port $DASH_PORT..."
python web_dashboard.py --symbols $SYMBOLS --port $DASH_PORT &
DASH_PID=$!
sleep 2

# Start bot in foreground
echo "[2/2] Starting trading bot..."
echo ""
python ml_live.py --symbols $SYMBOLS --balance $BALANCE

# Cleanup dashboard when bot exits
echo "Stopping dashboard..."
kill $DASH_PID 2>/dev/null
echo "Done."
