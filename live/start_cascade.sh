#!/bin/bash
# ============================================================
# Cascade Bot — [4,5,8,9,13,45] Harmonic Momentum
# Full Stack: Bot + Web Dashboard
# ============================================================
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8

SYMBOLS="BTC ETH SOL BNB XRP DOGE AVAX ADA"
BALANCE=10000
DASH_PORT=5050

echo "============================================================"
echo "  CASCADE V2 [4, 5, 8, 9, 13, 45] Harmonic Momentum"
echo "  OOS Sharpe 1.103 | Calmar 1.456 | Soft exit<=3 | Hold 13d"
echo "============================================================"
echo "  Symbols: $SYMBOLS"
echo "  Balance: \$$BALANCE"
echo "  Dashboard: http://localhost:$DASH_PORT"
echo "  Strategy: ALL 6 momentums positive -> LONG"
echo "            ANY breaks -> EXIT"
echo "============================================================"
echo ""

# Start dashboard in background
echo "[1/2] Starting web dashboard on port $DASH_PORT..."
python cascade_dashboard.py --port $DASH_PORT &
DASH_PID=$!
sleep 2

# Start bot in foreground
echo "[2/2] Starting cascade bot..."
echo ""
python cascade_live.py --symbols $SYMBOLS --balance $BALANCE "$@"

# Cleanup
echo "Stopping dashboard..."
kill $DASH_PID 2>/dev/null
echo "Done."
