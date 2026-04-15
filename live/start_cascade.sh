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
echo "[1/4] Starting web dashboard on port $DASH_PORT..."
python cascade_dashboard.py --port $DASH_PORT &
DASH_PID=$!
sleep 2

# Start LTF bot in background (all tiers)
echo "[2/4] Starting LTF bot (ETH 5m VWAP + ADA/XRP/DOGE 15m multi-factor)..."
python ltf_live.py &
LTF_PID=$!
sleep 2

# Start Kraken paper-trading mirror in background (shadow-audits cascade fills)
echo "[3/4] Starting Kraken paper mirror (sidecar)..."
python kraken_mirror.py &
MIRROR_PID=$!
sleep 1

# Start cascade bot in foreground
echo "[4/4] Starting cascade bot..."
echo ""
python cascade_live.py --symbols $SYMBOLS --balance $BALANCE "$@"

# Cleanup
echo "Stopping dashboard + LTF bot + Kraken mirror..."
kill $DASH_PID 2>/dev/null
kill $LTF_PID 2>/dev/null
kill $MIRROR_PID 2>/dev/null
echo "Done."
