#!/usr/bin/env python3
"""
ML Trading Bot — Interactive Web Dashboard
============================================
Real-time web UI showing:
  - Live prices + ML probability gauge
  - Positions with unrealized PnL
  - Trade history with charts
  - Feature importance visualization
  - Geomagnetic / EM status
  - Model confidence over time

Usage:
  python web_dashboard.py                # starts on http://localhost:5050
  python web_dashboard.py --port 5050
"""
import argparse
import json
import logging
import os
import sys
import time
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template_string, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "E:/Apps")

log = logging.getLogger("dashboard")

app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# State shared with the bot
_state = {
    "symbols": [],
    "equity": 10000,
    "balance": 10000,
    "unrealized": 0,
    "max_drawdown": 0,
    "positions": {},
    "pending_orders": {},
    "trades": [],
    "engines": {},
    "live_prices": {},
    "proba_history": {},  # symbol -> [(timestamp, proba)]
    "price_history": {},  # symbol -> [(timestamp, price)]
    "last_update": 0,
}

LOG_FILE = Path(__file__).parent / "ml_live.log"
TRADE_FILE = Path(__file__).parent / "ml_live_trades.json"
CONFIG_FILE = Path(__file__).parent / "ml_config_v10_production.json"


def _read_state():
    """Read bot state from log file and trade file."""
    import requests

    # Live prices
    for sym in _state["symbols"] or ["BTC", "ETH", "SOL"]:
        try:
            r = requests.get("https://api.binance.com/api/v3/ticker/price",
                           params={"symbol": f"{sym}USDT"}, timeout=3)
            _state["live_prices"][sym] = float(r.json()["price"])
        except:
            pass

    # Trades from file
    if TRADE_FILE.exists():
        try:
            _state["trades"] = json.loads(TRADE_FILE.read_text())
        except:
            pass

    # Config
    if CONFIG_FILE.exists():
        try:
            _state["config"] = json.loads(CONFIG_FILE.read_text())
        except:
            pass

    # Parse log for latest signals
    if LOG_FILE.exists():
        try:
            lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").split("\n")
            for line in lines[-100:]:
                if "proba=" in line:
                    parts = line.split("proba=")
                    if len(parts) > 1:
                        try:
                            proba = float(parts[1].split(",")[0].split()[0])
                            # Extract symbol
                            for sym in ["BTC", "ETH", "SOL", "DOT"]:
                                if sym in line:
                                    if sym not in _state["proba_history"]:
                                        _state["proba_history"][sym] = []
                                    ts = line[:19] if len(line) > 19 else ""
                                    _state["proba_history"][sym].append({"time": ts, "proba": proba})
                                    _state["proba_history"][sym] = _state["proba_history"][sym][-50:]
                                    break
                        except:
                            pass

                if "OPEN " in line and ("LONG" in line or "SHORT" in line):
                    _state["last_trade_log"] = line.strip()
                if "FILLED" in line:
                    _state["last_fill_log"] = line.strip()
                if "EXPIRED" in line:
                    _state["last_expire_log"] = line.strip()
        except:
            pass

    _state["last_update"] = time.time()


# Background state updater
def _state_loop():
    while True:
        try:
            _read_state()
            socketio.emit("state_update", _get_dashboard_data())
        except Exception as e:
            log.debug(f"State loop error: {e}")
        time.sleep(5)


def _get_dashboard_data():
    """Package state for the frontend."""
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "prices": _state["live_prices"],
        "equity": _state.get("equity", 10000),
        "balance": _state.get("balance", 10000),
        "unrealized": _state.get("unrealized", 0),
        "max_drawdown": _state.get("max_drawdown", 0),
        "trades": _state.get("trades", [])[-20:],
        "proba_history": _state.get("proba_history", {}),
        "config": _state.get("config", {}),
        "last_trade": _state.get("last_trade_log", ""),
        "last_fill": _state.get("last_fill_log", ""),
        "symbols": _state.get("symbols", ["BTC", "ETH", "SOL"]),
    }


DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ML Trading Bot v10</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.7.5/socket.io.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  body { background:#0a0e17; color:#e0e6ed; font-family:'Courier New',monospace; font-size:14px; }
  .header { background:#111827; padding:12px 20px; border-bottom:1px solid #1e293b; display:flex; justify-content:space-between; align-items:center; }
  .header h1 { color:#22d3ee; font-size:18px; }
  .header .status { color:#4ade80; font-size:12px; }
  .grid { display:grid; grid-template-columns:1fr 1fr 1fr; gap:12px; padding:12px; }
  .grid-2 { display:grid; grid-template-columns:1fr 1fr; gap:12px; padding:0 12px 12px; }
  .card { background:#111827; border:1px solid #1e293b; border-radius:8px; padding:16px; }
  .card h3 { color:#94a3b8; font-size:11px; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px; }
  .big-num { font-size:28px; font-weight:bold; }
  .green { color:#4ade80; }
  .red { color:#f87171; }
  .yellow { color:#fbbf24; }
  .cyan { color:#22d3ee; }
  .dim { color:#64748b; }
  .symbol-row { display:flex; justify-content:space-between; align-items:center; padding:10px 0; border-bottom:1px solid #1e293b; }
  .symbol-row:last-child { border:none; }
  .symbol-name { font-size:16px; font-weight:bold; color:#22d3ee; }
  .proba-bar { width:100px; height:8px; background:#1e293b; border-radius:4px; overflow:hidden; display:inline-block; vertical-align:middle; margin-left:8px; }
  .proba-fill { height:100%; border-radius:4px; transition:width 0.5s; }
  .trade-row { padding:6px 0; border-bottom:1px solid #1e293b; font-size:12px; }
  .chart-container { height:200px; }
  .badge { padding:2px 8px; border-radius:4px; font-size:11px; font-weight:bold; }
  .badge-long { background:#065f46; color:#4ade80; }
  .badge-short { background:#7f1d1d; color:#f87171; }
  .badge-flat { background:#1e293b; color:#64748b; }
  .badge-limit { background:#78350f; color:#fbbf24; }
  .badge-bull { background:#065f46; color:#4ade80; }
  .badge-bear { background:#7f1d1d; color:#f87171; }
  .log-line { font-size:11px; color:#94a3b8; padding:2px 0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
</style>
</head>
<body>

<div class="header">
  <h1>ML Trading Bot v10</h1>
  <div>
    <span class="status" id="conn-status">Connecting...</span>
    <span class="dim" id="clock"></span>
  </div>
</div>

<div class="grid">
  <div class="card">
    <h3>Equity</h3>
    <div class="big-num" id="equity">$10,000.00</div>
    <div class="dim" id="pnl-line">PnL: $0.00 (0.0%)</div>
  </div>
  <div class="card">
    <h3>Unrealized</h3>
    <div class="big-num" id="unrealized">$0.00</div>
    <div class="dim" id="dd-line">Max DD: 0.0%</div>
  </div>
  <div class="card">
    <h3>Trades</h3>
    <div class="big-num" id="trade-count">0</div>
    <div class="dim" id="wr-line">W:0 L:0 WR:0%</div>
  </div>
</div>

<div class="grid-2">
  <div class="card">
    <h3>Positions</h3>
    <div id="positions">
      <div class="dim">Loading...</div>
    </div>
  </div>
  <div class="card">
    <h3>ML Probability</h3>
    <div class="chart-container">
      <canvas id="proba-chart"></canvas>
    </div>
  </div>
</div>

<div class="grid-2">
  <div class="card">
    <h3>Recent Trades</h3>
    <div id="trades-list">
      <div class="dim">No trades yet</div>
    </div>
  </div>
  <div class="card">
    <h3>Activity Log</h3>
    <div id="log-lines">
      <div class="dim">Waiting for signals...</div>
    </div>
  </div>
</div>

<div style="padding:12px">
  <div class="card">
    <h3>Configuration</h3>
    <div id="config-info" class="dim" style="font-size:11px;">Loading...</div>
  </div>
</div>

<script>
const socket = io();
let probaChart = null;

socket.on('connect', () => {
  document.getElementById('conn-status').textContent = 'LIVE';
  document.getElementById('conn-status').style.color = '#4ade80';
});

socket.on('disconnect', () => {
  document.getElementById('conn-status').textContent = 'DISCONNECTED';
  document.getElementById('conn-status').style.color = '#f87171';
});

socket.on('state_update', (data) => {
  document.getElementById('clock').textContent = data.timestamp;

  // Equity
  const equity = data.equity + (data.unrealized || 0);
  const pnl = equity - data.balance;
  const pnlPct = (pnl / data.balance * 100).toFixed(1);
  document.getElementById('equity').textContent = '$' + equity.toLocaleString('en-US', {minimumFractionDigits:2});
  document.getElementById('equity').className = 'big-num ' + (pnl >= 0 ? 'green' : 'red');
  document.getElementById('pnl-line').textContent = `PnL: ${pnl>=0?'+':''}$${pnl.toFixed(2)} (${pnlPct}%)`;

  // Unrealized
  const ur = data.unrealized || 0;
  document.getElementById('unrealized').textContent = `${ur>=0?'+':''}$${ur.toFixed(2)}`;
  document.getElementById('unrealized').className = 'big-num ' + (ur >= 0 ? 'green' : 'red');
  document.getElementById('dd-line').textContent = `Max DD: ${(data.max_drawdown||0).toFixed(1)}%`;

  // Trades
  const trades = data.trades || [];
  const wins = trades.filter(t => t.pnl > 0).length;
  const losses = trades.filter(t => t.pnl <= 0).length;
  const wr = trades.length > 0 ? (wins/trades.length*100).toFixed(0) : 0;
  document.getElementById('trade-count').textContent = trades.length;
  document.getElementById('wr-line').textContent = `W:${wins} L:${losses} WR:${wr}%`;

  // Positions
  const symbols = data.symbols || ['BTC','ETH','SOL'];
  let posHtml = '';
  symbols.forEach(sym => {
    const price = data.prices[sym] || 0;
    const proba = (data.proba_history[sym] || []).slice(-1)[0];
    const p = proba ? proba.proba : 0;
    const pPct = (p * 100).toFixed(1);
    const barColor = p > 0.65 ? '#4ade80' : p > 0.30 ? '#fbbf24' : '#f87171';

    posHtml += `<div class="symbol-row">
      <div>
        <span class="symbol-name">${sym}</span>
        <span class="dim">$${price.toLocaleString('en-US',{minimumFractionDigits:2})}</span>
      </div>
      <div>
        <span class="dim">p=${pPct}%</span>
        <div class="proba-bar"><div class="proba-fill" style="width:${p*100}%;background:${barColor}"></div></div>
      </div>
    </div>`;
  });
  document.getElementById('positions').innerHTML = posHtml || '<div class="dim">No symbols</div>';

  // Trades list
  let trHtml = '';
  trades.slice(-10).reverse().forEach(t => {
    const pnlClass = t.pnl > 0 ? 'green' : 'red';
    const badge = t.side === 'LONG' ? 'badge-long' : 'badge-short';
    trHtml += `<div class="trade-row">
      <span class="badge ${badge}">${t.side}</span>
      <span>${t.symbol}</span>
      <span class="${pnlClass}">$${t.pnl.toFixed(2)} (${t.pnl_pct.toFixed(1)}%)</span>
      <span class="dim">${t.reason||''}</span>
    </div>`;
  });
  document.getElementById('trades-list').innerHTML = trHtml || '<div class="dim">No trades yet</div>';

  // Log
  let logHtml = '';
  if (data.last_trade) logHtml += `<div class="log-line">${data.last_trade}</div>`;
  if (data.last_fill) logHtml += `<div class="log-line">${data.last_fill}</div>`;
  document.getElementById('log-lines').innerHTML = logHtml || '<div class="dim">Waiting...</div>';

  // Config
  if (data.config) {
    const c = data.config;
    document.getElementById('config-info').textContent =
      `v${c.version||'?'} | ${c.symbols?.join(', ')||'?'} | ${c.features||'?'} features | ` +
      `Early: 0.30 cross | Confirmed: 0.65 | Pullback: 1% limit`;
  }

  // Proba chart
  updateProbaChart(data.proba_history);
});

function updateProbaChart(history) {
  const ctx = document.getElementById('proba-chart');
  if (!ctx) return;

  const datasets = [];
  const colors = {'BTC':'#f7931a','ETH':'#627eea','SOL':'#9945ff','DOT':'#e6007a'};

  Object.keys(history).forEach(sym => {
    const points = history[sym] || [];
    datasets.push({
      label: sym,
      data: points.map((p,i) => ({x:i, y:p.proba})),
      borderColor: colors[sym] || '#22d3ee',
      borderWidth: 1.5,
      pointRadius: 0,
      fill: false,
      tension: 0.3,
    });
  });

  // Zone lines
  const zoneLines = [
    {y:0.65, color:'#4ade80', label:'BUY'},
    {y:0.30, color:'#fbbf24', label:'EARLY'},
    {y:0.15, color:'#f87171', label:'EXIT'},
  ];

  if (probaChart) {
    probaChart.data.datasets = datasets;
    probaChart.update('none');
  } else {
    probaChart = new Chart(ctx, {
      type: 'line',
      data: { datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { display: false },
          y: { min:0, max:1, grid:{color:'#1e293b'}, ticks:{color:'#64748b'} }
        },
        plugins: {
          legend: { labels:{color:'#94a3b8', font:{size:10}} },
          annotation: {
            annotations: Object.fromEntries(zoneLines.map((z,i) => [
              'line'+i, {type:'line', yMin:z.y, yMax:z.y, borderColor:z.color, borderWidth:1, borderDash:[4,4],
              label:{display:true, content:z.label, position:'start', color:z.color, font:{size:9}}}
            ]))
          }
        }
      }
    });
  }
}

// Clock
setInterval(() => {
  document.getElementById('clock').textContent = new Date().toLocaleTimeString();
}, 1000);
</script>
<script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-annotation"></script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)


@app.route("/api/state")
def api_state():
    return jsonify(_get_dashboard_data())


def main():
    ap = argparse.ArgumentParser(description="ML Bot Web Dashboard")
    ap.add_argument("--port", type=int, default=5050)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    _state["symbols"] = args.symbols

    # Start background state reader
    t = threading.Thread(target=_state_loop, daemon=True)
    t.start()

    log.info(f"Dashboard: http://{args.host}:{args.port}")
    socketio.run(app, host=args.host, port=args.port, debug=False, allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    main()
