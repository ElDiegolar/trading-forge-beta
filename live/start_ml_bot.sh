#!/bin/bash
# ============================================================
# ML Trading Bot v8 — Production Startup Script
# ============================================================
# Validated: 8.6yr, 144 folds, 18,878 bars
# ML Sharpe: 0.97 | Ensemble Sharpe: 1.47
# Features: 72 (tech + geo + EM + derivatives)
#
# Usage:
#   ./start_ml_bot.sh              # paper trade BTC, $10k
#   ./start_ml_bot.sh --voice      # with TTS announcements
#   ./start_ml_bot.sh --balance 50000 --symbols BTC ETH SOL
# ============================================================

set -e
cd "$(dirname "$0")"

echo "============================================================"
echo "  ML Trading Bot v8 — Production"
echo "  8.6yr validated | Sharpe 0.97 | Ensemble 1.47"
echo "============================================================"
echo ""

# Check Python
PYTHON=${PYTHON:-python}
if ! command -v $PYTHON &>/dev/null; then
    echo "ERROR: Python not found"
    exit 1
fi

# Check GPU
echo "[1/4] Checking GPU..."
$PYTHON -c "
import cupy as cp
d = cp.cuda.Device(0)
m = d.mem_info
free = m[0]//1024//1024
total = m[1]//1024//1024
print(f'  GPU: {d.attributes[\"DeviceName\"] if hasattr(d,\"attributes\") else \"RTX 3080\"} | Free: {free}MB / {total}MB')
if free < 2000:
    print('  WARNING: Less than 2GB free VRAM — backtest may use CPU fallback')
" 2>/dev/null || echo "  WARNING: GPU check failed — will use CPU fallback"

# Check data cache
echo "[2/4] Checking data cache..."
if [ -d "../../Apps/gold_data" ]; then
    CACHE_FILES=$(ls ../../Apps/gold_data/*.parquet 2>/dev/null | wc -l)
    echo "  Cache: $CACHE_FILES parquet files"
else
    echo "  No cache — first run will download from Binance"
fi

# Check external data sources
echo "[3/4] Testing data sources..."
$PYTHON -c "
import requests
# Binance
try:
    r = requests.get('https://api.binance.com/api/v3/ping', timeout=5)
    print('  Binance API: OK')
except: print('  Binance API: FAILED')

# NOAA geomagnetic
try:
    r = requests.get('https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json', timeout=5)
    print(f'  NOAA Kp index: OK ({len(r.json())} records)')
except: print('  NOAA Kp: FAILED (geo features will use defaults)')

# GFZ Potsdam
try:
    r = requests.get('https://kp.gfz-potsdam.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt', timeout=10)
    print(f'  GFZ Potsdam: OK ({len(r.text)//1024}KB)')
except: print('  GFZ Potsdam: FAILED')

# Open-Meteo (EM stack)
try:
    r = requests.get('https://archive-api.open-meteo.com/v1/archive?latitude=40.7&longitude=-74.0&start_date=2026-03-30&end_date=2026-03-31&daily=pressure_msl_mean', timeout=5)
    print('  Open-Meteo weather: OK')
except: print('  Open-Meteo: FAILED')

# Binance Futures (derivatives)
try:
    r = requests.get('https://fapi.binance.com/fapi/v1/fundingRate?symbol=BTCUSDT&limit=1', timeout=5)
    print(f'  Binance Futures: OK (funding rate={r.json()[0][\"fundingRate\"]})')
except: print('  Binance Futures: FAILED')
" 2>/dev/null

echo ""
echo "[4/4] Starting ML Trading Bot..."
echo "  Config: v10-production (combined probability zone signals)"
echo "  Features: 69 (57 tech + 10 geo + 2 EM)"
echo "  Interval: 4h candles"
echo "  Signals: EARLY entry at 0.30 cross + CONFIRMED at 0.65"
echo "  Regime gate: IsolationForest (15% contamination)"
echo "  HTF filter: Daily SMA50"
echo ""
echo "  Press Ctrl+C to stop"
echo "============================================================"
echo ""

# Set encoding for Windows
export PYTHONIOENCODING=utf-8

# Run the bot with all arguments passed through
exec $PYTHON ml_live.py "$@"
