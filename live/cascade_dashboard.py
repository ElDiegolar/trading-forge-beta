#!/usr/bin/env python3
"""
CASCADE NEURAL TERMINAL -- Cyberpunk Trading Dashboard
======================================================
Reads cascade_state.json and serves a neon-soaked cyberpunk UI at localhost:5050.
Click any coin card to see its candlestick chart with momentum reference lines.

Usage:
  python cascade_dashboard.py                  # http://localhost:5050
  python cascade_dashboard.py --port 5050
"""
import argparse
import json
import logging
import sys
import time
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template_string, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO

log = logging.getLogger("cascade_dash")

app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

STATE_FILE = Path(__file__).parent / "cascade_state.json"
LTF_STATE_FILE = Path(__file__).parent / "ltf_state.json"
TRADE_FILE = Path(__file__).parent / "cascade_trades.json"
KRAKEN_STATUS_FILE = Path(__file__).parent / "kraken_mirror_status.json"

_state = {}


def _read_state():
    global _state
    if STATE_FILE.exists():
        try:
            _state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    if TRADE_FILE.exists() and "trades" not in _state:
        try:
            _state["trades"] = json.loads(TRADE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    # Merge Kraken paper-mirror snapshot (sidecar shadows cascade fills into kraken paper)
    if KRAKEN_STATUS_FILE.exists():
        try:
            _state["kraken"] = json.loads(KRAKEN_STATUS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    # Merge LTF bot state so the dashboard can display both bots
    if LTF_STATE_FILE.exists():
        try:
            ltf = json.loads(LTF_STATE_FILE.read_text(encoding="utf-8"))
            _state["ltf"] = ltf
            # Merge LTF positions into the main positions dict for chart markers
            for k, v in ltf.get("positions", {}).items():
                _state.setdefault("positions", {})[f"ltf_{k}"] = v
            # Merge LTF trade events for chart markers
            ltf_events = ltf.get("trade_events", [])
            _state.setdefault("trade_events", []).extend(ltf_events)
            # Merge LTF engine status into alignment for tile display
            for k, eng in ltf.get("engines", {}).items():
                _state.setdefault("ltf_engines", {})[k] = eng
        except Exception:
            pass


def _state_loop():
    while True:
        try:
            _read_state()
            socketio.emit("state_update", _state)
        except Exception as e:
            log.debug(f"State loop error: {e}")
        time.sleep(5)


DASHBOARD_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CASCADE // NEURAL TERMINAL</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.7.5/socket.io.min.js"></script>
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&display=swap" rel="stylesheet">
<style>
  :root {
    --neon-cyan: #00fff9;
    --neon-pink: #ff2d6a;
    --neon-green: #39ff14;
    --neon-yellow: #ffe600;
    --neon-purple: #bf00ff;
    --neon-orange: #ff6a00;
    --bg-deep: #050810;
    --bg-panel: #0a0f1a;
    --bg-card: #0d1321;
    --border: #1a2744;
    --text-dim: #3d5a80;
    --text-mid: #7b98b8;
    --text-bright: #c8ddf0;
    --glow-cyan: 0 0 10px rgba(0,255,249,0.3), 0 0 40px rgba(0,255,249,0.1);
    --glow-pink: 0 0 10px rgba(255,45,106,0.3), 0 0 40px rgba(255,45,106,0.1);
    --glow-green: 0 0 10px rgba(57,255,20,0.3), 0 0 40px rgba(57,255,20,0.1);
  }
  * { margin:0; padding:0; box-sizing:border-box; }
  body {
    background: var(--bg-deep);
    color: var(--text-bright);
    font-family: 'Share Tech Mono', monospace;
    font-size: 13px;
    overflow-x: hidden;
  }
  body::after {
    content: '';
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    background: repeating-linear-gradient(0deg, transparent, transparent 2px, rgba(0,255,249,0.015) 2px, rgba(0,255,249,0.015) 4px);
    pointer-events: none;
    z-index: 9999;
  }

  .header {
    background: linear-gradient(180deg, #0d1321 0%, #050810 100%);
    padding: 16px 24px;
    border-bottom: 1px solid var(--neon-cyan);
    box-shadow: var(--glow-cyan);
    display: flex;
    justify-content: space-between;
    align-items: center;
    position: relative;
  }
  .header::before {
    content: '';
    position: absolute;
    bottom: -1px; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, var(--neon-cyan), transparent);
  }
  .header h1 {
    font-family: 'Orbitron', sans-serif;
    font-weight: 900; font-size: 22px;
    color: var(--neon-cyan);
    text-shadow: var(--glow-cyan);
    letter-spacing: 4px;
    cursor: pointer;
  }
  .header .sub {
    font-size: 11px; color: var(--neon-pink);
    text-shadow: var(--glow-pink);
    letter-spacing: 2px; margin-top: 2px;
  }
  .header .status { font-family: 'Orbitron', sans-serif; font-size: 11px; letter-spacing: 2px; }
  .status-live { color: var(--neon-green); text-shadow: var(--glow-green); }
  .status-dead { color: var(--neon-pink); text-shadow: var(--glow-pink); }

  .stats-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; padding: 16px 24px; }
  .stat-card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 4px; padding: 16px; position: relative; overflow: hidden;
  }
  .stat-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, var(--neon-cyan), var(--neon-purple));
  }
  .stat-card h3 {
    font-family: 'Orbitron', sans-serif; font-size: 9px; color: var(--text-dim);
    text-transform: uppercase; letter-spacing: 3px; margin-bottom: 8px;
  }
  .stat-val { font-family: 'Orbitron', sans-serif; font-size: 26px; font-weight: 700; }
  .stat-sub { font-size: 11px; color: var(--text-dim); margin-top: 4px; }
  .val-green { color: var(--neon-green); text-shadow: var(--glow-green); }
  .val-red { color: var(--neon-pink); text-shadow: var(--glow-pink); }
  .val-cyan { color: var(--neon-cyan); text-shadow: var(--glow-cyan); }
  .val-yellow { color: var(--neon-yellow); }

  .section-title {
    font-family: 'Orbitron', sans-serif; font-size: 11px; color: var(--neon-cyan);
    text-shadow: var(--glow-cyan); letter-spacing: 3px;
    padding: 0 24px 8px; text-transform: uppercase;
  }
  .coin-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
    gap: 10px; padding: 0 24px 16px;
  }
  .coin-card {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 4px; padding: 14px 16px;
    transition: border-color 0.3s, box-shadow 0.3s;
    cursor: pointer;
  }
  .coin-card:hover { border-color: var(--neon-cyan); box-shadow: var(--glow-cyan); }
  .coin-card.active { border-color: var(--neon-green); box-shadow: var(--glow-green); }
  .coin-card.ready { border-color: var(--neon-yellow); box-shadow: 0 0 10px rgba(255,230,0,0.15); }
  .coin-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
  .coin-sym {
    font-family: 'Orbitron', sans-serif; font-size: 16px; font-weight: 700;
    color: var(--neon-cyan); text-shadow: var(--glow-cyan);
  }
  .coin-price { color: var(--text-mid); font-size: 13px; }
  .align-score { font-family: 'Orbitron', sans-serif; font-size: 20px; font-weight: 900; }
  .mom-row { display: flex; gap: 6px; margin: 8px 0; }
  .mom-dot {
    flex: 1; height: 32px; border-radius: 3px;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    font-size: 10px; font-weight: bold; transition: all 0.3s;
  }
  .mom-on {
    background: rgba(57,255,20,0.15); border: 1px solid var(--neon-green);
    color: var(--neon-green); box-shadow: inset 0 0 8px rgba(57,255,20,0.2);
  }
  .mom-off {
    background: rgba(255,45,106,0.05); border: 1px solid #1a1a2e; color: #3a3a5c;
  }
  .badge {
    font-family: 'Orbitron', sans-serif; font-size: 9px; font-weight: 700;
    padding: 3px 10px; border-radius: 2px; letter-spacing: 2px; text-transform: uppercase;
  }
  .badge-long { background: rgba(57,255,20,0.15); color: var(--neon-green); border: 1px solid var(--neon-green); text-shadow: var(--glow-green); }
  .badge-flat { background: rgba(61,90,128,0.1); color: var(--text-dim); border: 1px solid var(--border); }
  .badge-ready { background: rgba(255,230,0,0.1); color: var(--neon-yellow); border: 1px solid var(--neon-yellow); }
  .pos-info { font-size: 11px; color: var(--text-dim); margin-top: 6px; }

  .trades-section { padding: 0 24px 24px; }
  .trades-panel {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 4px; padding: 16px; max-height: 250px; overflow-y: auto;
  }
  .trade-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 8px 0; border-bottom: 1px solid #111827; font-size: 12px;
  }
  .trade-row:last-child { border: none; }
  .trade-sym { color: var(--neon-cyan); font-weight: bold; }
  .trade-pnl-pos { color: var(--neon-green); }
  .trade-pnl-neg { color: var(--neon-pink); }
  .trade-reason { color: var(--text-dim); font-size: 10px; }

  .footer {
    text-align: center; padding: 12px; color: var(--text-dim);
    font-size: 10px; letter-spacing: 2px; border-top: 1px solid var(--border);
  }

  ::-webkit-scrollbar { width: 4px; }
  ::-webkit-scrollbar-track { background: var(--bg-deep); }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }
  ::-webkit-scrollbar-thumb:hover { background: var(--neon-cyan); }

  @keyframes pulse-glow { 0%, 100% { opacity: 1; } 50% { opacity: 0.6; } }
  .pulse { animation: pulse-glow 2s ease-in-out infinite; }

  /* ── Coin Detail Overlay ── */
  .overlay {
    display: none;
    position: fixed; top: 0; left: 0; right: 0; bottom: 0;
    background: rgba(5,8,16,0.95);
    z-index: 1000;
    overflow-y: auto;
  }
  .overlay.show { display: block; }
  .detail-header {
    display: flex; justify-content: space-between; align-items: center;
    padding: 20px 24px;
    border-bottom: 1px solid var(--neon-cyan);
    box-shadow: var(--glow-cyan);
  }
  .detail-title {
    font-family: 'Orbitron', sans-serif; font-weight: 900; font-size: 24px;
    letter-spacing: 4px;
  }
  .detail-close {
    font-family: 'Orbitron', sans-serif; font-size: 14px;
    color: var(--neon-pink); cursor: pointer;
    border: 1px solid var(--neon-pink); padding: 6px 16px;
    border-radius: 2px; letter-spacing: 2px;
    transition: all 0.2s;
  }
  .detail-close:hover {
    background: rgba(255,45,106,0.15); box-shadow: var(--glow-pink);
  }
  .detail-stats {
    display: grid; grid-template-columns: repeat(6,1fr);
    gap: 10px; padding: 16px 24px;
  }
  .detail-stat {
    background: var(--bg-card); border: 1px solid var(--border);
    border-radius: 4px; padding: 12px; text-align: center;
  }
  .detail-stat .label {
    font-family: 'Orbitron', sans-serif; font-size: 8px;
    color: var(--text-dim); letter-spacing: 2px; text-transform: uppercase;
  }
  .detail-stat .value {
    font-family: 'Orbitron', sans-serif; font-size: 18px; font-weight: 700;
    margin-top: 4px;
  }
  .chart-wrap {
    margin: 0 24px 16px; background: var(--bg-card);
    border: 1px solid var(--border); border-radius: 4px;
    overflow: hidden; position: relative;
  }
  .chart-legend {
    display: flex; gap: 16px; padding: 10px 16px;
    border-bottom: 1px solid var(--border); flex-wrap: wrap;
  }
  .legend-item {
    display: flex; align-items: center; gap: 6px; font-size: 11px;
  }
  .legend-swatch {
    width: 20px; height: 3px; border-radius: 1px;
  }
  #chart-container { width: 100%; height: 500px; }
</style>
</head>
<body>

<!-- ═══ MAIN VIEW ═══ -->
<div id="main-view">
  <div class="header">
    <div>
      <h1 onclick="closeDetail()">CASCADE // NEURAL TERMINAL</h1>
      <div class="sub">[4, 5, 8, 9, 13, 45] HARMONIC MOMENTUM</div>
    </div>
    <div style="text-align:right">
      <div class="status" id="conn-status">INITIALIZING...</div>
      <div style="color:var(--text-dim);font-size:11px;margin-top:4px" id="clock"></div>
    </div>
  </div>

  <div class="stats-grid">
    <div class="stat-card">
      <h3>Net Worth</h3>
      <div class="stat-val val-cyan" id="equity">$10,000</div>
      <div class="stat-sub" id="pnl-line">PnL: $0.00 (0.0%)</div>
    </div>
    <div class="stat-card">
      <h3>Unrealized</h3>
      <div class="stat-val" id="unrealized">$0.00</div>
      <div class="stat-sub" id="dd-line">Max Drawdown: 0.0%</div>
    </div>
    <div class="stat-card">
      <h3>Active Nodes</h3>
      <div class="stat-val val-cyan" id="pos-count">0 / 10</div>
      <div class="stat-sub" id="exposure-line">Network Load: 0%</div>
    </div>
    <div class="stat-card">
      <h3>Executions</h3>
      <div class="stat-val val-cyan" id="trade-count">0</div>
      <div class="stat-sub" id="wr-line">W:0 L:0 HIT:0%</div>
    </div>
  </div>

  <div class="section-title">PORTFOLIO MAP</div>
  <div id="coin-tiles" style="display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:8px;padding:0 24px 16px;"></div>

  <div class="section-title">ASSET NODES <span style="color:var(--text-dim);font-size:9px">// CLICK TO INSPECT</span></div>
  <div class="coin-grid" id="coins-container">
    <div class="coin-card"><div style="color:var(--text-dim)">Connecting to neural network...</div></div>
  </div>

  <!-- LTF Bot Section -->
  <div class="section-title" style="margin-top:16px">LTF ENGINES <span style="color:var(--text-dim);font-size:9px">// 5m VWAP + 15m MULTI-FACTOR + SATY ATR</span></div>
  <div id="ltf-engines" style="display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:8px;padding:0 24px 16px;">
    <div style="color:var(--text-dim);font-size:11px;padding:8px">Waiting for LTF data...</div>
  </div>

  <!-- Saty ATR Detail Section -->
  <div id="saty-section" style="display:none">
    <div class="section-title" style="margin-top:16px">SATY ATR LEVELS <span style="color:var(--text-dim);font-size:9px">// FIBONACCI ATR GRID · 8-21-34 EMA RIBBON</span></div>
    <div id="saty-detail" style="display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px;padding:0 24px 16px;"></div>
  </div>

  <!-- ═══ KRAKEN PAPER MIRROR ═══ -->
  <div class="section-title" style="margin-top:16px">
    KRAKEN PAPER MIRROR
    <span style="color:var(--text-dim);font-size:9px">// SHADOW-AUDIT VIA KRAKEN-CLI · WSL UBUNTU-24.04</span>
    <span id="kraken-status-pill" style="margin-left:10px;font-size:9px;padding:2px 8px;border-radius:2px;border:1px solid var(--text-dim);color:var(--text-dim)">OFFLINE</span>
  </div>
  <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;padding:0 24px 12px;">
    <div class="stat-card">
      <h3>PAPER BALANCE</h3>
      <div class="stat-val val-cyan" id="kraken-balance">$--</div>
      <div class="stat-sub" id="kraken-fee">Fee 0.26% · USD</div>
    </div>
    <div class="stat-card">
      <h3>UNREALIZED P&amp;L</h3>
      <div class="stat-val" id="kraken-pnl">$0</div>
      <div class="stat-sub" id="kraken-pnl-pct">0.00%</div>
    </div>
    <div class="stat-card">
      <h3>OPEN POSITIONS</h3>
      <div class="stat-val val-cyan" id="kraken-pos-count">0</div>
      <div class="stat-sub" id="kraken-pos-line">No mirrored positions</div>
    </div>
    <div class="stat-card">
      <h3>MIRROR FILLS</h3>
      <div class="stat-val val-cyan" id="kraken-trades">0</div>
      <div class="stat-sub" id="kraken-snap-age">last sync: --</div>
    </div>
  </div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:0 24px 16px;">
    <div class="trades-panel" style="max-height:240px">
      <div style="font-family:'Orbitron',sans-serif;font-size:10px;color:var(--neon-cyan);text-shadow:var(--glow-cyan);letter-spacing:2px;margin-bottom:8px">OPEN MIRROR POSITIONS</div>
      <div id="kraken-positions">
        <div style="color:var(--text-dim);font-size:11px">None</div>
      </div>
    </div>
    <div class="trades-panel" style="max-height:240px">
      <div style="font-family:'Orbitron',sans-serif;font-size:10px;color:var(--neon-cyan);text-shadow:var(--glow-cyan);letter-spacing:2px;margin-bottom:8px">RECENT MIRROR EVENTS</div>
      <div id="kraken-events">
        <div style="color:var(--text-dim);font-size:11px">No events yet — waiting for cascade fill</div>
      </div>
    </div>
  </div>

  <div class="trades-section">
    <div class="section-title">EXECUTION LOG</div>
    <div class="trades-panel" id="trades-list">
      <div style="color:var(--text-dim)">No executions recorded</div>
    </div>
  </div>

  <div class="footer">
    CASCADE V2 DUAL-TF // OOS SHARPE 1.103 // CALMAR 1.456 // CHORD-WEIGHTED // 8 NODES
  </div>
</div>

<!-- ═══ COIN DETAIL OVERLAY ═══ -->
<div class="overlay" id="coin-overlay">
  <div class="detail-header">
    <div>
      <span class="detail-title" id="detail-sym" style="color:var(--neon-cyan)">BTC</span>
      <span style="color:var(--text-mid);font-size:14px;margin-left:12px" id="detail-price">$0.00</span>
      <span id="detail-badge" style="margin-left:12px"></span>
    </div>
    <div class="detail-close" onclick="closeDetail()">ESC // BACK</div>
  </div>

  <div class="detail-stats" id="detail-mom-dots"></div>

  <div class="chart-wrap">
    <div class="chart-legend" id="chart-legend"></div>
    <div id="chart-container"></div>
  </div>

  <!-- Per-coin trade history table (1d + 4h events for the selected symbol) -->
  <div class="trades-section" style="margin-top:16px;padding:0 24px 24px 24px">
    <div class="section-title">TRADE HISTORY <span id="detail-trade-count" style="color:var(--text-dim);font-size:11px;margin-left:8px"></span></div>
    <div class="trades-panel" id="detail-trades">
      <div style="color:var(--text-dim)">No events recorded for this coin</div>
    </div>
  </div>
</div>

<script>
const PERIODS = [4, 5, 8, 9, 13, 45];
const PERIOD_COLORS = {
  4:  '#00fff9',  // cyan
  5:  '#39ff14',  // green
  8:  '#ffe600',  // yellow
  9:  '#ff6a00',  // orange
  13: '#ff2d6a',  // pink
  45: '#bf00ff',  // purple
};
const COIN_COLORS = {
  BTC:'#f7931a', ETH:'#627eea', SOL:'#9945ff', BNB:'#f3ba2f', XRP:'#00aae4',
  DOGE:'#c2a633', AVAX:'#e84142', ADA:'#0033ad', LINK:'#2a5ada', DOT:'#e6007a'
};

const socket = io();
let lastState = {};
let chart = null;
let candleSeries = null;
let momentumLines = {};

socket.on('connect', () => {
  const el = document.getElementById('conn-status');
  el.textContent = 'ONLINE'; el.className = 'status status-live pulse';
});
socket.on('disconnect', () => {
  const el = document.getElementById('conn-status');
  el.textContent = 'DISCONNECTED'; el.className = 'status status-dead';
});

socket.on('state_update', (data) => {
  if (!data || !data.symbols) return;
  lastState = data;
  document.getElementById('clock').textContent = data.timestamp || '';

  const eq = (data.equity||10000) + (data.unrealized||0);
  const bal = data.balance||10000;
  const pnl = eq - bal;
  const pnlPct = (pnl/bal*100).toFixed(1);
  const eqEl = document.getElementById('equity');
  eqEl.textContent = '$' + eq.toLocaleString('en-US',{maximumFractionDigits:0});
  eqEl.className = 'stat-val ' + (pnl>=0?'val-green':'val-red');
  document.getElementById('pnl-line').textContent = `PnL: ${pnl>=0?'+':''}$${pnl.toFixed(0)} (${pnl>=0?'+':''}${pnlPct}%)`;

  const ur = data.unrealized||0;
  const urEl = document.getElementById('unrealized');
  urEl.textContent = `${ur>=0?'+':''}$${ur.toFixed(0)}`;
  urEl.className = 'stat-val ' + (ur>=0?'val-green':'val-red');
  document.getElementById('dd-line').textContent = `Max Drawdown: ${(data.max_drawdown||0).toFixed(1)}%`;

  const positions = data.positions||{};
  const nPos = Object.keys(positions).length;
  const nSym = data.symbols.length;
  document.getElementById('pos-count').textContent = `${nPos} / ${nSym}`;
  document.getElementById('exposure-line').textContent = `Network Load: ${(nPos/nSym*100).toFixed(0)}%`;

  const trades = data.trades||[];
  const wins = trades.filter(t=>t.pnl>0).length;
  const losses = trades.filter(t=>t.pnl<=0).length;
  const wr = trades.length>0?(wins/trades.length*100).toFixed(0):0;
  document.getElementById('trade-count').textContent = trades.length;
  document.getElementById('wr-line').textContent = `W:${wins} L:${losses} HIT:${wr}%`;

  // Coin cards — merge _1d and _4h positions per symbol
  const alignment = data.alignment||{};
  const prices = data.prices||{};
  let html = '';
  data.symbols.forEach(sym => {
    const a = alignment[sym]||{};
    const moms = a.momentums||{};
    const align = a.alignment||0;
    const align4h = a.alignment_4h||0;
    const price = prices[sym]||0;

    // Find positions for this coin (could be SYM_1d, SYM_4h, or legacy SYM)
    const pos1d = positions[sym+'_1d'] || positions[sym] || null;
    const pos4h = positions[sym+'_4h'] || null;
    const hasPos = !!pos1d || !!pos4h;

    const cardClass = hasPos?'active':(align===6?'ready':'');

    // Badge: show each layer
    let badges = '';
    if (pos1d) {
      const pv = pos1d.pnl||0;
      badges += `<span class="badge badge-long">1D ${pv>=0?'+':''}$${pv.toFixed(0)}</span> `;
    }
    if (pos4h) {
      const pv = pos4h.pnl||0;
      badges += `<span class="badge badge-long" style="background:rgba(0,255,249,0.15);color:var(--neon-cyan);border-color:var(--neon-cyan)">4H ${pv>=0?'+':''}$${pv.toFixed(0)}</span> `;
    }
    if (!hasPos) {
      badges = align===6 ? '<span class="badge badge-ready">READY</span>' : '<span class="badge badge-flat">IDLE</span>';
    }

    let alignClass = 'val-red';
    if (align===6) alignClass='val-green'; else if (align>=4) alignClass='val-yellow'; else if (align>=2) alignClass='val-cyan';

    // Alignment display: show both TFs
    const alignStr = align4h > 0 ? `${align}/6 <span style="color:var(--text-dim);font-size:12px">4h:${align4h}/6</span>` : `${align}/6`;

    let dots = '';
    PERIODS.forEach(p => {
      const on = moms[String(p)]||false;
      dots += `<div class="mom-dot ${on?'mom-on':'mom-off'}"><span>${p}d</span></div>`;
    });

    // Position info lines
    let posInfo = '';
    if (pos1d) posInfo += `<div class="pos-info">1D ENTRY $${pos1d.entry.toLocaleString()} // QTY ${pos1d.qty.toFixed(6)}</div>`;
    if (pos4h) posInfo += `<div class="pos-info" style="color:var(--neon-cyan)">4H ENTRY $${pos4h.entry.toLocaleString()} // QTY ${pos4h.qty.toFixed(6)}</div>`;

    html += `
      <div class="coin-card ${cardClass}" onclick="openDetail('${sym}')">
        <div class="coin-header">
          <div>
            <span class="coin-sym" style="color:${COIN_COLORS[sym]||'var(--neon-cyan)'}">${sym}</span>
            <span class="coin-price">$${price.toLocaleString('en-US',{maximumFractionDigits:2})}</span>
          </div>
          <div style="display:flex;align-items:center;gap:10px">
            <span class="align-score ${alignClass}">${alignStr}</span>
            ${badges}
          </div>
        </div>
        <div class="mom-row">${dots}</div>
        ${posInfo}
      </div>`;
  });
  document.getElementById('coins-container').innerHTML = html;

  // ── Portfolio Map Tiles ──
  let tilesHtml = '';
  data.symbols.forEach(sym => {
    const pos1d = positions[sym+'_1d'] || positions[sym] || null;
    const pos4h = positions[sym+'_4h'] || null;
    const nPos = (pos1d?1:0) + (pos4h?1:0);
    const totalPnl = (pos1d?pos1d.pnl:0) + (pos4h?pos4h.pnl:0);
    const a = (alignment[sym]||{}).alignment||0;

    let bg, borderCol;
    if (nPos > 0) {
      bg = totalPnl >= 0 ? 'rgba(57,255,20,0.08)' : 'rgba(255,45,106,0.08)';
      borderCol = totalPnl >= 0 ? 'var(--neon-green)' : 'var(--neon-pink)';
    } else if (a === 6) {
      bg = 'rgba(255,230,0,0.05)'; borderCol = 'var(--neon-yellow)';
    } else {
      bg = 'var(--bg-card)'; borderCol = 'var(--border)';
    }

    const pnlColor = totalPnl >= 0 ? 'var(--neon-green)' : 'var(--neon-pink)';
    const pnlStr = nPos > 0 ? `<div style="font-family:Orbitron;font-size:14px;font-weight:700;color:${pnlColor};margin-top:4px">${totalPnl>=0?'+':''}$${totalPnl.toFixed(0)}</div>` : '';
    const posStr = nPos > 0 ? `<div style="font-size:10px;color:var(--text-dim)">${nPos} position${nPos>1?'s':''}</div>` : `<div style="font-size:10px;color:var(--text-dim)">${a}/6</div>`;

    tilesHtml += `<div onclick="openDetail('${sym}')" style="cursor:pointer;background:${bg};border:1px solid ${borderCol};border-radius:4px;padding:10px;text-align:center;transition:box-shadow 0.2s" onmouseenter="this.style.boxShadow='0 0 12px ${borderCol}40'" onmouseleave="this.style.boxShadow='none'">
      <div style="font-family:Orbitron;font-size:13px;font-weight:700;color:${COIN_COLORS[sym]||'var(--neon-cyan)'};letter-spacing:2px">${sym}</div>
      ${posStr}
      ${pnlStr}
    </div>`;
  });
  document.getElementById('coin-tiles').innerHTML = tilesHtml;

  // ── LTF Engines Section ──
  const ltfEngines = data.ltf_engines || {};
  const ltfPositions = data.ltf ? (data.ltf.positions || {}) : {};
  let ltfHtml = '';
  for (const [key, eng] of Object.entries(ltfEngines)) {
    const parts = key.split('_');
    const sym = parts[0] || key;
    const tf = parts[1] || '?';
    const strat = parts.slice(2).join('_') || '?';
    const pos = ltfPositions[key] || null;
    const inPos = eng.in_position || false;

    let bg, borderCol, statusStr;
    if (inPos && pos) {
      const pnl = pos.pnl || 0;
      bg = pnl >= 0 ? 'rgba(57,255,20,0.08)' : 'rgba(255,45,106,0.08)';
      borderCol = pnl >= 0 ? 'var(--neon-green)' : 'var(--neon-pink)';
      statusStr = `<div style="font-family:Orbitron;font-size:12px;font-weight:700;color:${pnl>=0?'var(--neon-green)':'var(--neon-pink)'};margin-top:2px">HOLDING ${eng.bars_held||0}b</div>`;
    } else {
      bg = 'var(--bg-card)';
      borderCol = 'var(--neon-cyan)';
      statusStr = '<div style="font-size:10px;color:var(--text-dim)">FLAT</div>';
    }

    const stratLabel = strat === 'vwap_reversion' ? 'VWAP REV' : strat === 'multi_factor' ? 'MULTI-F' : strat === 'ml_v8' ? 'ML v8' : strat === 'saty_atr' ? 'SATY ATR' : strat.toUpperCase();
    const stratColor = strat === 'ml_v8' ? 'var(--neon-orange)' : strat === 'saty_atr' ? 'var(--neon-yellow)' : 'var(--neon-purple)';

    // ML-specific: show P(up) prediction + retrain countdown
    let mlExtra = '';
    if (strat === 'ml_v8') {
      const pred = eng.last_prediction || 0;
      const predPct = (pred * 100).toFixed(1);
      const predColor = pred > 0.6 ? 'var(--neon-green)' : pred < 0.4 ? 'var(--neon-pink)' : 'var(--text-mid)';
      const barsSince = eng.bars_since_retrain || 0;
      const retrainPct = Math.min(100, barsSince / 50).toFixed(0);
      mlExtra = `<div style="margin-top:3px">
        <span style="font-family:'Share Tech Mono';font-size:11px;color:${predColor}">P(up)=${predPct}%</span>
        <div style="margin-top:2px;height:2px;background:var(--border);border-radius:1px;overflow:hidden">
          <div style="width:${retrainPct}%;height:100%;background:var(--neon-orange)"></div>
        </div>
        <div style="font-size:8px;color:var(--text-dim)">retrain ${retrainPct}%</div>
      </div>`;
    }

    // Saty-specific: show trend badge + ATR%
    let satyExtra = '';
    if (strat === 'saty_atr') {
      const trend = eng.trend || 'neutral';
      const trendColor = trend === 'bullish' ? 'var(--neon-green)' : trend === 'bearish' ? 'var(--neon-pink)' : 'var(--text-mid)';
      const trendGlyph = trend === 'bullish' ? '▲' : trend === 'bearish' ? '▼' : '◆';
      const atrPct = (eng.atr_pct || 0).toFixed(2);
      satyExtra = `<div style="margin-top:3px">
        <span style="font-family:'Share Tech Mono';font-size:11px;color:${trendColor};text-transform:uppercase;letter-spacing:1px">${trendGlyph} ${trend}</span>
        <div style="font-size:9px;color:var(--text-dim);margin-top:1px">ATR ${atrPct}% · ${(eng.trading_mode||'day').toUpperCase()}</div>
      </div>`;
    }

    ltfHtml += `<div style="background:${bg};border:1px solid ${borderCol};border-radius:4px;padding:10px;text-align:center">
      <div style="font-family:Orbitron;font-size:13px;font-weight:700;color:var(--neon-cyan);letter-spacing:1px">${sym}</div>
      <div style="font-size:10px;color:${stratColor};margin:2px 0">${tf.toUpperCase()} ${stratLabel}</div>
      <div style="font-family:'Share Tech Mono';font-size:12px;color:var(--text-bright)">$${(eng.price||0).toLocaleString(undefined,{maximumFractionDigits:4})}</div>
      ${statusStr}
      ${mlExtra}
      ${satyExtra}
    </div>`;
  }
  if (!ltfHtml) ltfHtml = '<div style="color:var(--text-dim);font-size:11px;padding:8px">LTF bot not running</div>';
  document.getElementById('ltf-engines').innerHTML = ltfHtml;

  // ── Saty ATR Detail Section ──
  const satyEngines = Object.entries(ltfEngines).filter(([k, e]) => e.strategy === 'saty_atr');
  const satySection = document.getElementById('saty-section');
  if (satyEngines.length > 0) {
    satySection.style.display = 'block';
    let satyHtml = '';
    satyEngines.forEach(([key, eng]) => {
      const sym = eng.symbol || key.split('_')[0];
      const tf = eng.timeframe || '?';
      const mode = (eng.trading_mode || 'day').toUpperCase();
      const trend = eng.trend || 'neutral';
      const trendColor = trend === 'bullish' ? 'var(--neon-green)' : trend === 'bearish' ? 'var(--neon-pink)' : 'var(--text-mid)';
      const trendGlyph = trend === 'bullish' ? '▲' : trend === 'bearish' ? '▼' : '◆';
      const price = eng.price || 0;
      const pc = eng.prev_close || 0;
      const atrPct = eng.atr_pct || 0;
      const inPos = eng.in_position || false;
      const barsHeld = eng.bars_held || 0;
      const fmt = (v) => (v || 0).toLocaleString(undefined, {maximumFractionDigits:4});

      const rows = [
        {label: '+1.618', val: eng.upper_1618, color: 'var(--neon-pink)'},
        {label: '+1.000', val: eng.upper_1000, color: 'var(--neon-orange)', hint: 'TP'},
        {label: '+0.786', val: eng.upper_0786, color: 'var(--neon-yellow)'},
        {label: '+0.618', val: eng.upper_0618, color: 'var(--neon-yellow)', hint: 'TP1'},
        {label: '+0.500', val: eng.upper_0500, color: 'var(--text-mid)'},
        {label: '+0.382', val: eng.upper_0382, color: 'var(--text-mid)'},
        {label: '+0.236', val: eng.upper_trigger, color: 'var(--neon-green)', hint: 'TRIG'},
        {label: '  PC  ', val: pc, color: 'var(--neon-cyan)', bold: true},
        {label: '−0.236', val: eng.lower_trigger, color: 'var(--neon-green)', hint: 'TRIG'},
        {label: '−0.382', val: eng.lower_0382, color: 'var(--text-mid)'},
        {label: '−0.500', val: eng.lower_0500, color: 'var(--text-mid)'},
        {label: '−0.618', val: eng.lower_0618, color: 'var(--neon-yellow)', hint: 'TP1'},
        {label: '−0.786', val: eng.lower_0786, color: 'var(--neon-yellow)'},
        {label: '−1.000', val: eng.lower_1000, color: 'var(--neon-orange)', hint: 'TP'},
        {label: '−1.618', val: eng.lower_1618, color: 'var(--neon-pink)'},
      ];

      // Locate the row whose level is closest to the current price
      let closestIdx = -1;
      let closestDist = Infinity;
      rows.forEach((lvl, i) => {
        const d = Math.abs((lvl.val || 0) - price);
        if (d < closestDist) { closestDist = d; closestIdx = i; }
      });

      const rowsHtml = rows.map((lvl, i) => {
        const isNear = i === closestIdx;
        const rowBg = isNear ? 'rgba(0,255,249,0.08)' : 'transparent';
        const marker = isNear
          ? `<span style="color:var(--neon-cyan);font-family:'Share Tech Mono';font-weight:700">◂ $${fmt(price)}</span>`
          : (lvl.hint ? `<span style="color:var(--text-dim);font-size:9px">${lvl.hint}</span>` : '');
        const labelStyle = `color:${lvl.color};${lvl.bold ? 'font-weight:700;' : ''}`;
        return `<div style="display:grid;grid-template-columns:60px 1fr 140px;gap:6px;font-family:'Share Tech Mono';font-size:11px;padding:2px 4px;background:${rowBg};border-bottom:1px dotted var(--border)">
          <span style="${labelStyle}">${lvl.label}</span>
          <span style="color:var(--text-bright);text-align:right">$${fmt(lvl.val)}</span>
          <span style="text-align:left">${marker}</span>
        </div>`;
      }).join('');

      const statusBadge = inPos
        ? `<span style="color:var(--neon-green);font-family:Orbitron;font-size:10px;font-weight:700">IN POS · ${barsHeld}b</span>`
        : `<span style="color:var(--text-dim);font-family:Orbitron;font-size:10px">FLAT</span>`;

      satyHtml += `<div style="background:var(--bg-card);border:1px solid var(--border);border-radius:4px;padding:12px">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;padding-bottom:6px;border-bottom:1px solid var(--border)">
          <div style="font-family:Orbitron;font-size:13px;font-weight:700;color:var(--neon-cyan);letter-spacing:2px">${sym} · SATY ${tf.toUpperCase()}</div>
          ${statusBadge}
        </div>
        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-bottom:10px;font-family:'Share Tech Mono';font-size:10px">
          <div><div style="color:var(--text-dim);font-size:9px">MODE</div><div style="color:var(--text-bright)">${mode}</div></div>
          <div><div style="color:var(--text-dim);font-size:9px">TREND</div><div style="color:${trendColor};text-transform:uppercase;font-weight:700">${trendGlyph} ${trend}</div></div>
          <div><div style="color:var(--text-dim);font-size:9px">ATR</div><div style="color:var(--text-bright)">${atrPct.toFixed(2)}%</div></div>
          <div><div style="color:var(--text-dim);font-size:9px">PRICE</div><div style="color:var(--neon-cyan)">$${fmt(price)}</div></div>
        </div>
        <div>${rowsHtml}</div>
      </div>`;
    });
    document.getElementById('saty-detail').innerHTML = satyHtml;
  } else {
    satySection.style.display = 'none';
  }

  // ── Execution Log: open positions + closed trades ──
  let logHtml = '';

  // Show open entries first
  Object.entries(positions).forEach(([key, pos]) => {
    const sym = key.split('_')[0];
    const tf = key.includes('_') ? key.split('_')[1].toUpperCase() : '1D';
    const pnlCls = (pos.pnl||0) >= 0 ? 'trade-pnl-pos' : 'trade-pnl-neg';
    logHtml += `<div class="trade-row">
      <span class="trade-sym">${sym}</span>
      <span class="badge badge-long" style="font-size:8px;padding:2px 6px">${tf} OPEN</span>
      <span>@ $${pos.entry.toLocaleString()}</span>
      <span class="${pnlCls}">${(pos.pnl||0)>=0?'+':''}$${(pos.pnl||0).toFixed(2)} unrlzd</span>
    </div>`;
  });

  // Then closed trades
  trades.slice(-15).reverse().forEach(t => {
    const cls = t.pnl>0?'trade-pnl-pos':'trade-pnl-neg';
    const ts = t.exit_time?new Date(t.exit_time*1000).toLocaleDateString():'';
    logHtml += `<div class="trade-row">
      <span class="trade-sym">${t.symbol}</span><span>${ts}</span>
      <span class="${cls}">${t.pnl>=0?'+':''}$${t.pnl.toFixed(2)} (${t.pnl_pct.toFixed(1)}%)</span>
      <span class="trade-reason">${t.reason||''}</span>
    </div>`;
  });
  document.getElementById('trades-list').innerHTML = logHtml||'<div style="color:var(--text-dim)">No activity</div>';

  // ── Kraken paper mirror panel ──
  const k = data.kraken;
  const pill = document.getElementById('kraken-status-pill');
  if (!k) {
    pill.textContent = 'OFFLINE';
    pill.style.color = 'var(--neon-pink)';
    pill.style.borderColor = 'var(--neon-pink)';
  } else {
    const ageSec = (Date.now()/1000) - (Date.parse(k.ts)/1000);
    const stale = ageSec > 60;
    pill.textContent = stale ? 'STALE' : 'LIVE';
    pill.style.color = stale ? 'var(--neon-yellow)' : 'var(--neon-green)';
    pill.style.borderColor = stale ? 'var(--neon-yellow)' : 'var(--neon-green)';
    pill.style.textShadow = stale ? '' : 'var(--glow-green)';

    const bal = k.balance ?? 0;
    const start = k.starting_balance ?? 10000;
    document.getElementById('kraken-balance').textContent = '$' + bal.toLocaleString('en-US',{maximumFractionDigits:2});
    document.getElementById('kraken-fee').textContent = `Fee ${((k.fee_rate||0)*100).toFixed(2)}% · start $${start.toLocaleString()}`;

    const upnl = k.unrealized_pnl ?? 0;
    const upnlPct = (k.unrealized_pnl_pct ?? 0) * 100;
    const pnlEl = document.getElementById('kraken-pnl');
    pnlEl.textContent = `${upnl>=0?'+':''}$${upnl.toFixed(2)}`;
    pnlEl.className = 'stat-val ' + (upnl>=0?'val-green':'val-red');
    document.getElementById('kraken-pnl-pct').textContent = `${upnlPct>=0?'+':''}${upnlPct.toFixed(2)}% on paper acct`;

    const kpos = k.open_positions || [];
    document.getElementById('kraken-pos-count').textContent = kpos.length;
    document.getElementById('kraken-pos-line').textContent = kpos.length
      ? kpos.map(p => p.kraken_sym).join(' · ')
      : 'No mirrored positions';

    document.getElementById('kraken-trades').textContent = k.total_trades ?? 0;
    document.getElementById('kraken-snap-age').textContent = `last sync: ${ageSec<1?'now':Math.round(ageSec)+'s ago'}`;

    // Open positions panel
    const posBox = document.getElementById('kraken-positions');
    if (kpos.length === 0) {
      posBox.innerHTML = '<div style="color:var(--text-dim);font-size:11px">None</div>';
    } else {
      posBox.innerHTML = kpos.map(p => `
        <div class="trade-row">
          <span class="trade-sym">${p.kraken_sym}</span>
          <span style="color:var(--text-mid)">qty ${(+p.qty).toFixed(6)}</span>
          <span style="color:var(--text-mid)">entry $${(+p.entry_price).toLocaleString('en-US',{maximumFractionDigits:4})}</span>
        </div>`).join('');
    }

    // Recent events panel
    const evts = k.recent_events || [];
    const evBox = document.getElementById('kraken-events');
    if (evts.length === 0) {
      evBox.innerHTML = '<div style="color:var(--text-dim);font-size:11px">No events yet — waiting for cascade fill</div>';
    } else {
      evBox.innerHTML = evts.slice(0, 12).map(e => {
        const isOpen = e.kind === 'OPEN';
        const cls = isOpen ? 'trade-pnl-pos' : (e.est_pnl > 0 ? 'trade-pnl-pos' : 'trade-pnl-neg');
        const tail = isOpen
          ? `cost $${(+e.cost||0).toFixed(2)}`
          : `pnl ${e.est_pnl>=0?'+':''}$${(+e.est_pnl||0).toFixed(2)}`;
        const t = e.ts ? e.ts.split('T')[1].slice(0,8) : '';
        return `<div class="trade-row">
          <span class="${cls}">${e.kind}</span>
          <span class="trade-sym">${e.sym}</span>
          <span style="color:var(--text-mid)">@ $${(+e.price||0).toLocaleString('en-US',{maximumFractionDigits:4})}</span>
          <span style="color:var(--text-dim);font-size:10px">${tail} · ${t}</span>
        </div>`;
      }).join('');
    }
  }
});

// ══════════════════════════════════════════════
// COIN DETAIL VIEW
// ══════════════════════════════════════════════

async function openDetail(sym) {
  const overlay = document.getElementById('coin-overlay');
  overlay.classList.add('show');

  const color = COIN_COLORS[sym] || '#00fff9';
  document.getElementById('detail-sym').textContent = sym;
  document.getElementById('detail-sym').style.color = color;

  const prices = lastState.prices || {};
  document.getElementById('detail-price').textContent = `$${(prices[sym]||0).toLocaleString('en-US',{maximumFractionDigits:2})}`;

  // Momentum dots for detail view
  const a = (lastState.alignment||{})[sym] || {};
  const moms = a.momentums || {};
  const align = a.alignment || 0;
  let dotsHtml = '';
  PERIODS.forEach(p => {
    const on = moms[String(p)] || false;
    const pColor = PERIOD_COLORS[p];
    dotsHtml += `<div class="detail-stat">
      <div class="label" style="color:${pColor}">${p} DAY</div>
      <div class="value" style="color:${on?'var(--neon-green)':'var(--neon-pink)'}">
        ${on ? 'BULL' : 'BEAR'}
      </div>
    </div>`;
  });
  document.getElementById('detail-mom-dots').innerHTML = dotsHtml;

  // Badge — check both layers
  const allPos = lastState.positions||{};
  const pos1d = allPos[sym+'_1d'] || allPos[sym] || null;
  const pos4h = allPos[sym+'_4h'] || null;
  let detBadge = '';
  if (pos1d) { const pv=pos1d.pnl||0; detBadge += `<span class="badge badge-long">1D ${pv>=0?'+':''}$${pv.toFixed(0)}</span> `; }
  if (pos4h) { const pv=pos4h.pnl||0; detBadge += `<span class="badge badge-long" style="background:rgba(0,255,249,0.15);color:var(--neon-cyan);border-color:var(--neon-cyan)">4H ${pv>=0?'+':''}$${pv.toFixed(0)}</span> `; }
  if (!pos1d && !pos4h) {
    detBadge = align===6 ? '<span class="badge badge-ready">READY</span>' : `<span class="badge badge-flat">${align}/6</span>`;
  }
  document.getElementById('detail-badge').innerHTML = detBadge;

  // Build chart legend
  let legendHtml = '<div class="legend-item"><div class="legend-swatch" style="background:#c8ddf0"></div>Price</div>';
  PERIODS.forEach(p => {
    legendHtml += `<div class="legend-item"><div class="legend-swatch" style="background:${PERIOD_COLORS[p]}"></div>${p}d ref</div>`;
  });
  document.getElementById('chart-legend').innerHTML = legendHtml;

  // Fetch OHLCV from Binance
  await loadChart(sym);
}

function closeDetail() {
  document.getElementById('coin-overlay').classList.remove('show');
  if (chart) { chart.remove(); chart = null; candleSeries = null; momentumLines = {}; }
}

// ESC key
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDetail(); });

function renderDetailTrades(sym, events) {
  // Render newest-first table of entries + exits with PnL, layer, reason
  const host = document.getElementById('detail-trades');
  const counter = document.getElementById('detail-trade-count');
  if (!events || events.length === 0) {
    host.innerHTML = '<div style="color:var(--text-dim)">No events recorded for this coin</div>';
    if (counter) counter.textContent = '';
    return;
  }
  const sorted = [...events].sort((a, b) => (b.timestamp||0) - (a.timestamp||0));
  if (counter) counter.textContent = `(${sorted.length} events)`;
  let html = `<table style="width:100%;border-collapse:collapse;font-family:'Share Tech Mono',monospace;font-size:11px">
    <thead><tr style="color:var(--text-dim);border-bottom:1px solid var(--border)">
      <th style="text-align:left;padding:6px 8px">TIME</th>
      <th style="text-align:left;padding:6px 8px">LAYER</th>
      <th style="text-align:left;padding:6px 8px">EVENT</th>
      <th style="text-align:right;padding:6px 8px">PRICE</th>
      <th style="text-align:right;padding:6px 8px">PNL</th>
      <th style="text-align:right;padding:6px 8px">P&L %</th>
      <th style="text-align:left;padding:6px 8px">REASON</th>
    </tr></thead><tbody>`;
  for (const ev of sorted.slice(0, 30)) {
    const dt = new Date((ev.timestamp||0) * 1000);
    const ts = `${String(dt.getMonth()+1).padStart(2,'0')}-${String(dt.getDate()).padStart(2,'0')} ${String(dt.getHours()).padStart(2,'0')}:${String(dt.getMinutes()).padStart(2,'0')}`;
    const isExit = ev.kind === 'exit';
    const isWin = (ev.pnl||0) > 0;
    const eventColor = isExit ? (isWin ? 'var(--neon-green)' : 'var(--neon-pink)') : (ev.layer === '4h' ? 'var(--neon-cyan)' : 'var(--neon-green)');
    const eventLabel = isExit ? 'EXIT' : 'ENTRY';
    const pnlStr = isExit ? `${(ev.pnl||0) >= 0 ? '+' : ''}$${(ev.pnl||0).toFixed(2)}` : '—';
    const pnlPctStr = isExit ? `${(ev.pnl_pct||0) >= 0 ? '+' : ''}${(ev.pnl_pct||0).toFixed(2)}%` : '—';
    const reason = (ev.reason || '').replace(/_/g, ' ');
    html += `<tr style="border-bottom:1px solid #111d30">
      <td style="padding:6px 8px;color:var(--text-mid)">${ts}</td>
      <td style="padding:6px 8px;color:${ev.layer === '4h' ? 'var(--neon-cyan)' : 'var(--neon-green)'}">${(ev.layer||'').toUpperCase()}</td>
      <td style="padding:6px 8px;color:${eventColor};font-weight:700">${eventLabel}</td>
      <td style="padding:6px 8px;text-align:right;color:var(--text-bright)">$${(ev.price||0).toLocaleString(undefined,{maximumFractionDigits:4})}</td>
      <td style="padding:6px 8px;text-align:right;color:${isExit ? (isWin ? 'var(--neon-green)' : 'var(--neon-pink)') : 'var(--text-dim)'}">${pnlStr}</td>
      <td style="padding:6px 8px;text-align:right;color:${isExit ? (isWin ? 'var(--neon-green)' : 'var(--neon-pink)') : 'var(--text-dim)'}">${pnlPctStr}</td>
      <td style="padding:6px 8px;color:var(--text-mid);font-size:10px">${reason}</td>
    </tr>`;
  }
  html += '</tbody></table>';
  host.innerHTML = html;
}

async function loadChart(sym) {
  const container = document.getElementById('chart-container');
  container.innerHTML = '';

  // Create chart
  chart = LightweightCharts.createChart(container, {
    width: container.clientWidth,
    height: 500,
    layout: {
      background: { type: 'solid', color: '#0d1321' },
      textColor: '#7b98b8',
      fontFamily: 'Share Tech Mono',
    },
    grid: {
      vertLines: { color: '#111d30' },
      horzLines: { color: '#111d30' },
    },
    crosshair: {
      mode: LightweightCharts.CrosshairMode.Normal,
      vertLine: { color: '#00fff940', labelBackgroundColor: '#0d1321' },
      horzLine: { color: '#00fff940', labelBackgroundColor: '#0d1321' },
    },
    timeScale: {
      borderColor: '#1a2744',
      timeVisible: false,
    },
    rightPriceScale: { borderColor: '#1a2744' },
  });

  // Candlestick series
  candleSeries = chart.addCandlestickSeries({
    upColor: '#39ff14',
    downColor: '#ff2d6a',
    borderUpColor: '#39ff14',
    borderDownColor: '#ff2d6a',
    wickUpColor: '#39ff1480',
    wickDownColor: '#ff2d6a80',
  });

  // Fetch 180 days of daily data from Binance
  const binanceSym = sym + 'USDT';
  const endTime = Date.now();
  const startTime = endTime - 180 * 86400000;

  try {
    const url = `https://api.binance.com/api/v3/klines?symbol=${binanceSym}&interval=1d&startTime=${startTime}&endTime=${endTime}&limit=1000`;
    const resp = await fetch(url);
    const klines = await resp.json();

    const candles = klines.map(k => ({
      time: Math.floor(k[0] / 1000),  // unix seconds
      open: parseFloat(k[1]),
      high: parseFloat(k[2]),
      low: parseFloat(k[3]),
      close: parseFloat(k[4]),
    }));

    candleSeries.setData(candles);

    // Add momentum reference lines: for each period, plot close[N bars ago] as a line
    PERIODS.forEach(period => {
      const lineData = [];
      for (let i = period; i < candles.length; i++) {
        lineData.push({
          time: candles[i].time,
          value: candles[i - period].close,
        });
      }

      const lineSeries = chart.addLineSeries({
        color: PERIOD_COLORS[period],
        lineWidth: 1,
        lineStyle: period >= 13 ? LightweightCharts.LineStyle.Dashed : LightweightCharts.LineStyle.Solid,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: false,
        title: `${period}d`,
      });
      lineSeries.setData(lineData);
      momentumLines[period] = lineSeries;
    });

    // ── Build entry/exit markers from the persisted trade_events log ──
    // The bot writes both entries and exits with their layer (1d|4h), reason,
    // and PnL. We snap each event timestamp to the nearest daily candle so they
    // line up cleanly even on the 1d chart for 4h events.
    const allEvents = (lastState.trade_events || []).filter(ev => ev.symbol === sym);
    const candleByTime = candles.map(c => c.time);
    function snapToCandle(epochSec) {
      // Binary search for the nearest candle <= epochSec, fall back to first/last
      if (!candleByTime.length) return null;
      if (epochSec <= candleByTime[0]) return candleByTime[0];
      if (epochSec >= candleByTime[candleByTime.length-1]) return candleByTime[candleByTime.length-1];
      let lo = 0, hi = candleByTime.length - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (candleByTime[mid] === epochSec) return candleByTime[mid];
        if (candleByTime[mid] < epochSec) lo = mid + 1;
        else hi = mid - 1;
      }
      // hi is the largest index with time <= epochSec
      return candleByTime[Math.max(0, hi)];
    }

    const markers = [];
    // Group multiple events on the same candle so they don't visually overlap
    const seenEntry = new Set(), seenExit = new Set();
    for (const ev of allEvents) {
      const t = snapToCandle(Math.floor(ev.timestamp));
      if (t == null) continue;
      const key = `${ev.kind}:${ev.layer}:${t}`;
      if (ev.kind === 'entry') {
        if (seenEntry.has(key)) continue;
        seenEntry.add(key);
        markers.push({
          time: t,
          position: 'belowBar',
          color: ev.layer === '4h' ? '#00fff9' : '#39ff14',
          shape: 'arrowUp',
          text: `${ev.layer.toUpperCase()} ENTRY $${(ev.price||0).toLocaleString(undefined,{maximumFractionDigits:2})}`,
        });
      } else if (ev.kind === 'exit') {
        if (seenExit.has(key)) continue;
        seenExit.add(key);
        const sign = (ev.pnl_pct||0) >= 0 ? '+' : '';
        markers.push({
          time: t,
          position: 'aboveBar',
          color: (ev.pnl_pct||0) >= 0 ? '#39ff14' : '#ff2d6a',
          shape: 'arrowDown',
          text: `${ev.layer.toUpperCase()} EXIT ${sign}${(ev.pnl_pct||0).toFixed(1)}%`,
        });
      }
    }

    // Also overlay any LIVE open positions (no exit yet) so the chart always
    // marks the current entry point even if the persisted entry event was lost.
    const posAll = lastState.positions || {};
    for (const layer of ['1d', '4h']) {
      const pos = posAll[`${sym}_${layer}`];
      if (!pos) continue;
      const t = snapToCandle(Math.floor(pos.entry_time || (Date.now()/1000)));
      if (t == null) continue;
      const key = `entry:${layer}:${t}`;
      if (seenEntry.has(key)) continue;
      seenEntry.add(key);
      markers.push({
        time: t,
        position: 'belowBar',
        color: layer === '4h' ? '#00fff9' : '#39ff14',
        shape: 'arrowUp',
        text: `${layer.toUpperCase()} OPEN $${(pos.entry||0).toLocaleString(undefined,{maximumFractionDigits:2})}`,
      });
    }

    // LightweightCharts requires markers in chronological order
    markers.sort((a, b) => a.time - b.time);
    candleSeries.setMarkers(markers);

    // Render the trade history table for this symbol (newest first)
    renderDetailTrades(sym, allEvents);

    chart.timeScale().fitContent();
  } catch (err) {
    container.innerHTML = `<div style="padding:40px;color:var(--neon-pink);text-align:center">
      CHART DATA UNAVAILABLE<br><span style="color:var(--text-dim);font-size:11px">${err.message}</span>
    </div>`;
  }

  // Resize handler
  const ro = new ResizeObserver(() => {
    if (chart) chart.applyOptions({ width: container.clientWidth });
  });
  ro.observe(container);
}

// Clock
setInterval(() => {
  const now = new Date();
  const h = String(now.getHours()).padStart(2,'0');
  const m = String(now.getMinutes()).padStart(2,'0');
  const s = String(now.getSeconds()).padStart(2,'0');
  document.getElementById('clock').textContent = `${h}:${m}:${s}`;
}, 1000);
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML)


@app.route("/api/state")
def api_state():
    return jsonify(_state)


def main():
    ap = argparse.ArgumentParser(description="Cascade Neural Terminal")
    ap.add_argument("--port", type=int, default=5050)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    t = threading.Thread(target=_state_loop, daemon=True)
    t.start()

    log.info(f"CASCADE NEURAL TERMINAL: http://{args.host}:{args.port}")
    socketio.run(app, host=args.host, port=args.port, debug=False, allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    main()
