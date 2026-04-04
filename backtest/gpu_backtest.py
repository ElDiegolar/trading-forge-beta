#!/usr/bin/env python3
"""
gpu_backtest.py — GPU-Accelerated Strategy Discovery Engine
============================================================
Brute-forces thousands of strategy parameter combinations on the RTX 3080
using CuPy vectorised operations. Tests SMA crossover, EMA crossover,
RSI mean-reversion, MACD momentum, and Bollinger Band strategies
simultaneously across all parameter permutations.

Requirements:  pip install cupy-cuda12x numpy pandas requests
Usage:         python gpu_backtest.py --symbol BTCUSDT --interval 1h --days 365
"""

import time
import argparse
import itertools
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests

try:
    import cupy as cp
    _d = cp.cuda.Device(0)
    _free = _d.mem_info[0] / 1024**2
    if _free < 1000:  # less than 1GB free — GPU busy with LLM
        raise MemoryError(f"Only {_free:.0f}MB free VRAM")
    GPU_AVAILABLE = True
except Exception as _e:
    # Fallback: cupy API shimmed to numpy (CPU mode)
    import numpy as cp
    GPU_AVAILABLE = False
    # Shim cupy-only functions onto numpy
    if not hasattr(cp, 'asnumpy'):
        cp.asnumpy = lambda x: np.asarray(x)
    if not hasattr(cp, 'asarray'):
        cp.asarray = lambda x: np.asarray(x)

# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────

log = logging.getLogger("backtest")
log.setLevel(logging.INFO)
_sh = logging.StreamHandler()
_sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
log.addHandler(_sh)

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────

@dataclass
class BacktestConfig:
    symbol: str           = "BTCUSDT"
    interval: str         = "1h"
    days: int             = 365
    fee_pct: float        = 0.075      # Binance taker fee (0.075%)
    slippage_pct: float   = 0.02       # estimated slippage
    initial_capital: float = 10_000.0
    risk_free_rate: float  = 0.04      # annualised, for Sharpe
    top_n: int            = 20         # show top N strategies
    output_dir: str       = "./backtest_results"


# ─────────────────────────────────────────────────────────────
# DATA PIPELINE
# ─────────────────────────────────────────────────────────────

INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
    "30m": 1_800_000, "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000,
    "6h": 21_600_000, "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000,
}

BARS_PER_YEAR = {
    "1m": 525_600, "5m": 105_120, "15m": 35_040, "30m": 17_520,
    "1h": 8_760, "2h": 4_380, "4h": 2_190, "6h": 1_460,
    "8h": 1_095, "12h": 730, "1d": 365,
}


CACHE_DIR = Path("./gold_data")  # reuse existing data dir


def _cache_path(symbol: str, interval: str) -> Path:
    return CACHE_DIR / f"{symbol}_{interval}_klines.parquet"


def fetch_binance_klines(symbol: str, interval: str, days: int) -> pd.DataFrame:
    """Fetch historical klines from Binance public API with disk cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(symbol, interval)
    end_ms = int(time.time() * 1000)
    start_ms = end_ms - (days * 86_400_000)
    interval_ms = INTERVAL_MS.get(interval, 3_600_000)
    limit = 1000

    # ── Load cache if it exists ──
    cached_df = None
    if cache_file.exists():
        try:
            cached_df = pd.read_parquet(cache_file)
            cached_start = int(cached_df["open_time"].min())
            cached_end = int(cached_df["open_time"].max())
            log.info(f"Cache hit: {len(cached_df)} bars ({pd.Timestamp(cached_start, unit='ms')} → {pd.Timestamp(cached_end, unit='ms')})")
        except Exception as e:
            log.warning(f"Cache read failed ({e}), refetching...")
            cached_df = None

    # ── Determine what we still need ──
    fetch_ranges = []
    if cached_df is not None:
        cached_start = int(cached_df["open_time"].min())
        cached_end = int(cached_df["open_time"].max())
        if start_ms < cached_start:
            fetch_ranges.append((start_ms, cached_start - interval_ms))
        if end_ms > cached_end + interval_ms:
            fetch_ranges.append((cached_end + interval_ms, end_ms))
    else:
        fetch_ranges.append((start_ms, end_ms))

    # ── Fetch missing ranges ──
    url = "https://api.binance.com/api/v3/klines"
    new_rows = []
    for range_start, range_end in fetch_ranges:
        cursor = range_start
        log.info(f"Fetching {symbol} {interval}: {pd.Timestamp(range_start, unit='ms')} → {pd.Timestamp(range_end, unit='ms')}...")
        while cursor < range_end:
            params = {
                "symbol": symbol,
                "interval": interval,
                "startTime": cursor,
                "endTime": range_end,
                "limit": limit,
            }
            try:
                resp = requests.get(url, params=params, timeout=15)
                resp.raise_for_status()
                data = resp.json()
            except Exception as e:
                log.warning(f"Binance API error: {e}, retrying...")
                time.sleep(2)
                continue

            if not data:
                break

            new_rows.extend(data)
            cursor = data[-1][0] + interval_ms

            if len(data) < limit:
                break

    # ── Merge cached + new ──
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore",
    ]
    if new_rows:
        new_df = pd.DataFrame(new_rows, columns=cols)
        if cached_df is not None:
            df = pd.concat([cached_df, new_df], ignore_index=True)
        else:
            df = new_df
    elif cached_df is not None:
        df = cached_df
    else:
        raise RuntimeError(f"No data returned for {symbol} {interval}")

    df = df.drop_duplicates(subset="open_time")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(np.float64)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
    df = df.sort_values("open_time").reset_index(drop=True)

    # ── Save full cache ──
    df.to_parquet(cache_file, index=False)

    # ── Filter to requested window ──
    df = df[df["open_time"] >= start_ms].reset_index(drop=True)

    log.info(f"Ready: {len(df)} bars: {df['timestamp'].iloc[0]} → {df['timestamp'].iloc[-1]}")
    return df


# ─────────────────────────────────────────────────────────────
# GPU INDICATOR ENGINE
# ─────────────────────────────────────────────────────────────

def gpu_sma(close: cp.ndarray, period: int) -> cp.ndarray:
    """Simple moving average — cumsum trick, O(n) on GPU."""
    n = close.shape[0]
    out = cp.full(n, cp.nan, dtype=cp.float64)
    cs = cp.cumsum(close)
    out[period - 1:] = (cs[period - 1:] - cp.concatenate([cp.array([0.0]), cs[:-period]])) / period
    return out


def gpu_ema(close: cp.ndarray, period: int) -> cp.ndarray:
    """Exponential moving average — pandas EWM (C-optimized) then back to GPU."""
    c = cp.asnumpy(close)
    ema = pd.Series(c).ewm(span=period, adjust=False).mean().values
    return cp.asarray(ema)


def gpu_rsi(close: cp.ndarray, period: int) -> cp.ndarray:
    """RSI via Wilder's smoothing on GPU."""
    delta = cp.diff(close)
    gain = cp.maximum(delta, 0.0)
    loss = cp.maximum(-delta, 0.0)

    # Wilder smooth: EMA with alpha=1/period → pandas ewm(alpha=1/p, adjust=False)
    # Seed with SMA of first `period` values, then let ewm run from there
    def wilder(arr, p):
        c = cp.asnumpy(arr).copy()
        # Wilder's: first value = SMA of first p bars, then ewm
        seed = np.nanmean(c[:p])
        c[:p - 1] = np.nan
        c[p - 1] = seed
        result = pd.Series(c).ewm(alpha=1.0 / p, adjust=False).mean().values.copy()
        result[:p - 1] = np.nan
        return cp.asarray(result)

    avg_gain = wilder(gain, period)
    avg_loss = wilder(loss, period)
    rs = avg_gain / cp.maximum(avg_loss, 1e-10)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Pad to match close length
    return cp.concatenate([cp.array([cp.nan]), rsi])


def gpu_macd(close: cp.ndarray, fast: int, slow: int, signal: int):
    """MACD line, signal line, histogram."""
    ema_fast = gpu_ema(close, fast)
    ema_slow = gpu_ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = gpu_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def gpu_bollinger(close: cp.ndarray, period: int, num_std: float):
    """Bollinger Bands on GPU."""
    sma = gpu_sma(close, period)
    # Rolling std via cumsum of squares
    n = close.shape[0]
    std = cp.full(n, cp.nan, dtype=cp.float64)
    cs2 = cp.cumsum(close ** 2)
    cs1 = cp.cumsum(close)
    for i in range(period - 1, n):
        s = i - period + 1
        mean = (cs1[i] - (cs1[s - 1] if s > 0 else 0)) / period
        var = (cs2[i] - (cs2[s - 1] if s > 0 else 0)) / period - mean ** 2
        std[i] = cp.sqrt(cp.maximum(var, 0.0))
    upper = sma + num_std * std
    lower = sma - num_std * std
    return upper, sma, lower


def gpu_bollinger_fast(close: cp.ndarray, period: int, num_std: float):
    """Bollinger Bands — fully vectorised on GPU."""
    n = close.shape[0]
    sma = gpu_sma(close, period)
    cs2 = cp.cumsum(close ** 2)
    cs1 = cp.cumsum(close)

    # Vectorised rolling variance
    sum1 = cs1[period - 1:] - cp.concatenate([cp.array([0.0]), cs1[:n - period]])
    sum2 = cs2[period - 1:] - cp.concatenate([cp.array([0.0]), cs2[:n - period]])
    mean = sum1 / period
    var = sum2 / period - mean ** 2
    std_full = cp.sqrt(cp.maximum(var, 0.0))

    std = cp.full(n, cp.nan, dtype=cp.float64)
    std[period - 1:] = std_full

    upper = sma + num_std * std
    lower = sma - num_std * std
    return upper, sma, lower


# ─────────────────────────────────────────────────────────────
# STRATEGY PARAMETER GRIDS
# ─────────────────────────────────────────────────────────────

def build_param_grid():
    """Generate all strategy parameter combinations to test."""
    strategies = []

    # SMA crossover: fast crosses above slow = buy, below = sell
    for fast in range(5, 55, 5):
        for slow in range(20, 205, 5):
            if fast >= slow:
                continue
            strategies.append({
                "type": "sma_cross",
                "fast": fast,
                "slow": slow,
                "label": f"SMA({fast}/{slow})",
            })

    # EMA crossover
    for fast in range(5, 35, 3):
        for slow in range(15, 105, 5):
            if fast >= slow:
                continue
            strategies.append({
                "type": "ema_cross",
                "fast": fast,
                "slow": slow,
                "label": f"EMA({fast}/{slow})",
            })

    # RSI mean reversion: buy when oversold, sell when overbought
    for period in range(7, 28, 3):
        for oversold in range(20, 40, 5):
            for overbought in range(60, 85, 5):
                strategies.append({
                    "type": "rsi",
                    "period": period,
                    "oversold": oversold,
                    "overbought": overbought,
                    "label": f"RSI({period},{oversold}/{overbought})",
                })

    # MACD
    for fast in [8, 12, 16]:
        for slow in [21, 26, 30]:
            for signal in [7, 9, 12]:
                if fast >= slow:
                    continue
                strategies.append({
                    "type": "macd",
                    "fast": fast,
                    "slow": slow,
                    "signal": signal,
                    "label": f"MACD({fast}/{slow}/{signal})",
                })

    # Bollinger Band bounce: buy at lower band, sell at upper band
    for period in [15, 20, 25, 30]:
        for num_std in [1.5, 2.0, 2.5, 3.0]:
            strategies.append({
                "type": "bollinger",
                "period": period,
                "num_std": num_std,
                "label": f"BB({period},{num_std})",
            })

    # Combined: SMA trend filter + RSI entry
    for sma_period in [50, 100, 200]:
        for rsi_period in [10, 14, 21]:
            for oversold in [25, 30, 35]:
                for overbought in [65, 70, 75]:
                    strategies.append({
                        "type": "sma_rsi",
                        "sma_period": sma_period,
                        "rsi_period": rsi_period,
                        "oversold": oversold,
                        "overbought": overbought,
                        "label": f"SMA({sma_period})+RSI({rsi_period},{oversold}/{overbought})",
                    })

    return strategies


# ─────────────────────────────────────────────────────────────
# GPU SIGNAL GENERATOR
# ─────────────────────────────────────────────────────────────

class GPUSignalEngine:
    """Precomputes all indicators on GPU, then generates signals per strategy."""

    def __init__(self, close: cp.ndarray):
        self.close = close
        self.n = len(close)
        self._cache = {}

    def _get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def sma(self, period):
        return self._get(f"sma_{period}", lambda: gpu_sma(self.close, period))

    def ema(self, period):
        return self._get(f"ema_{period}", lambda: gpu_ema(self.close, period))

    def rsi(self, period):
        return self._get(f"rsi_{period}", lambda: gpu_rsi(self.close, period))

    def macd(self, fast, slow, signal):
        return self._get(f"macd_{fast}_{slow}_{signal}",
                         lambda: gpu_macd(self.close, fast, slow, signal))

    def bollinger(self, period, num_std):
        return self._get(f"bb_{period}_{num_std}",
                         lambda: gpu_bollinger_fast(self.close, period, num_std))

    def generate_signals(self, strategy: dict) -> cp.ndarray:
        """
        Returns signal array: +1 = buy, -1 = sell, 0 = hold.
        All computed on GPU.
        """
        signals = cp.zeros(self.n, dtype=cp.float64)
        stype = strategy["type"]

        if stype == "sma_cross":
            fast = self.sma(strategy["fast"])
            slow = self.sma(strategy["slow"])
            signals[1:] = cp.where(
                (fast[1:] > slow[1:]) & (fast[:-1] <= slow[:-1]), 1.0,
                cp.where(
                    (fast[1:] < slow[1:]) & (fast[:-1] >= slow[:-1]), -1.0, 0.0
                )
            )

        elif stype == "ema_cross":
            fast = self.ema(strategy["fast"])
            slow = self.ema(strategy["slow"])
            signals[1:] = cp.where(
                (fast[1:] > slow[1:]) & (fast[:-1] <= slow[:-1]), 1.0,
                cp.where(
                    (fast[1:] < slow[1:]) & (fast[:-1] >= slow[:-1]), -1.0, 0.0
                )
            )

        elif stype == "rsi":
            rsi = self.rsi(strategy["period"])
            ob = float(strategy["overbought"])
            os_ = float(strategy["oversold"])
            signals[1:] = cp.where(
                (rsi[1:] > os_) & (rsi[:-1] <= os_), 1.0,
                cp.where(
                    (rsi[1:] < ob) & (rsi[:-1] >= ob), -1.0, 0.0
                )
            )

        elif stype == "macd":
            _, _, hist = self.macd(strategy["fast"], strategy["slow"], strategy["signal"])
            signals[1:] = cp.where(
                (hist[1:] > 0) & (hist[:-1] <= 0), 1.0,
                cp.where(
                    (hist[1:] < 0) & (hist[:-1] >= 0), -1.0, 0.0
                )
            )

        elif stype == "bollinger":
            upper, mid, lower = self.bollinger(strategy["period"], strategy["num_std"])
            signals[1:] = cp.where(
                (self.close[1:] > lower[1:]) & (self.close[:-1] <= lower[:-1]), 1.0,
                cp.where(
                    (self.close[1:] < upper[1:]) & (self.close[:-1] >= upper[:-1]), -1.0, 0.0
                )
            )

        elif stype == "sma_rsi":
            sma = self.sma(strategy["sma_period"])
            rsi = self.rsi(strategy["rsi_period"])
            ob = float(strategy["overbought"])
            os_ = float(strategy["oversold"])
            # Buy: price above SMA (uptrend) AND RSI crosses above oversold
            uptrend = self.close > sma
            signals[1:] = cp.where(
                uptrend[1:] & (rsi[1:] > os_) & (rsi[:-1] <= os_), 1.0,
                cp.where(
                    (~uptrend[1:]) | ((rsi[1:] < ob) & (rsi[:-1] >= ob)), -1.0, 0.0
                )
            )

        return signals


# ─────────────────────────────────────────────────────────────
# GPU-PARALLEL BATCH BACKTEST
# ─────────────────────────────────────────────────────────────

def backtest_batch(
    close_np: np.ndarray,
    signals_matrix: np.ndarray,
    fee_pct: float,
    slippage_pct: float,
    initial_capital: float,
    risk_free_rate: float,
    bars_per_year: int,
) -> dict:
    """
    Backtest all strategies simultaneously using numpy vectorised ops.

    CuPy handles indicator computation; numpy handles the PnL engine
    (avoids CUDA 13.1 NVRTC bool-reduction kernel bug).

    signals_matrix: (num_strategies, num_bars) — each row is a signal series
    Returns dict of metric arrays, each shape (num_strategies,).
    """
    num_strats, n = signals_matrix.shape
    cost = (fee_pct + slippage_pct) / 100.0

    # Forward-fill signals into positions (vectorised — no Python loops)
    # Replace zeros with NaN so pd ffill propagates the last non-zero signal
    pos = signals_matrix.copy()
    pos[pos == 0] = np.nan
    # pd.DataFrame.ffill is C-optimised, operates column-wise → transpose so
    # each strategy is a column, ffill, transpose back
    pos = pd.DataFrame(pos.T).ffill().fillna(0.0).values.T
    # Long only
    pos = np.maximum(pos, 0.0)

    # Bar returns
    bar_ret = np.diff(close_np) / close_np[:-1]  # (n-1,)
    bar_ret_2d = np.broadcast_to(bar_ret, (num_strats, n - 1)).copy()

    # Strategy returns
    strat_ret = pos[:, :-1] * bar_ret_2d

    # Transaction costs on position changes
    pos_diff = np.abs(np.diff(pos, axis=1))
    strat_ret[:, 1:] -= pos_diff[:, :-1] * cost

    # Equity curves
    equity = initial_capital * np.cumprod(1.0 + strat_ret, axis=1)

    # ── Metrics (all vectorised numpy) ──

    final_eq = equity[:, -1]
    total_return_pct = (final_eq / initial_capital - 1.0) * 100.0

    years = (n - 1) / bars_per_year
    ann_return = ((final_eq / initial_capital) ** (1.0 / max(years, 0.01)) - 1.0) * 100.0

    # Max drawdown
    running_max = np.maximum.accumulate(equity, axis=1)
    dd = (running_max - equity) / np.maximum(running_max, 1e-10)
    max_drawdown = np.max(dd, axis=1) * 100.0

    # Sharpe
    mean_ret = np.mean(strat_ret, axis=1)
    std_ret = np.std(strat_ret, axis=1)
    rf_bar = (1.0 + risk_free_rate) ** (1.0 / bars_per_year) - 1.0
    sharpe = (mean_ret - rf_bar) / np.maximum(std_ret, 1e-10) * np.sqrt(float(bars_per_year))

    # Sortino
    downside = np.minimum(strat_ret - rf_bar, 0.0)
    down_std = np.sqrt(np.mean(downside ** 2, axis=1))
    sortino = (mean_ret - rf_bar) / np.maximum(down_std, 1e-10) * np.sqrt(float(bars_per_year))

    # Trade counts & win rate
    active = (pos[:, :-1] > 0).astype(np.float64)
    num_trades = np.sum(pos_diff > 0, axis=1)
    winning = ((strat_ret > 0) * active).sum(axis=1)
    total_active = active.sum(axis=1)
    win_rate = winning / np.maximum(total_active, 1.0) * 100.0

    # Profit factor
    gross_profit = (np.maximum(strat_ret, 0.0) * active).sum(axis=1)
    gross_loss = (np.abs(np.minimum(strat_ret, 0.0)) * active).sum(axis=1)
    profit_factor = gross_profit / np.maximum(gross_loss, 1e-10)

    # Calmar
    calmar = ann_return / np.maximum(max_drawdown, 0.01)

    return {
        "total_return_pct": total_return_pct,
        "ann_return_pct": ann_return,
        "max_drawdown_pct": max_drawdown,
        "sharpe": sharpe,
        "sortino": sortino,
        "win_rate_pct": win_rate,
        "num_trades": num_trades,
        "profit_factor": profit_factor,
        "calmar": calmar,
        "final_equity": final_eq,
    }


# ─────────────────────────────────────────────────────────────
# BATCH PROCESSOR — CHUNKS TO FIT GPU MEMORY
# ─────────────────────────────────────────────────────────────

def estimate_batch_size(num_bars: int, gpu_mem_mb: int = 8000) -> int:
    """Estimate how many strategies fit in one GPU batch."""
    # Each strategy needs ~5 float64 arrays of length num_bars
    bytes_per_strat = num_bars * 8 * 5
    available = gpu_mem_mb * 1024 * 1024 * 0.7  # 70% of GPU mem
    batch = int(available / bytes_per_strat)
    return max(batch, 10)


def run_backtest(cfg: BacktestConfig):
    """Main entry: fetch data, sweep all strategies on GPU, rank winners."""
    t0 = time.time()

    # ── Data ──
    df = fetch_binance_klines(cfg.symbol, cfg.interval, cfg.days)
    close_np = df["close"].values.astype(np.float64)
    close_gpu = cp.asarray(close_np)
    n = len(close_gpu)
    bars_yr = BARS_PER_YEAR.get(cfg.interval, 8760)

    # ── Build strategies ──
    strategies = build_param_grid()
    num_strats = len(strategies)
    log.info(f"Testing {num_strats:,} strategy parameter combinations on GPU...")

    # ── Precompute indicators ──
    t1 = time.time()
    engine = GPUSignalEngine(close_gpu)

    # ── Generate all signals ──
    batch_size = estimate_batch_size(n)
    log.info(f"GPU batch size: {batch_size} strategies/batch, {n} bars")

    all_results = {k: [] for k in [
        "total_return_pct", "ann_return_pct", "max_drawdown_pct",
        "sharpe", "sortino", "win_rate_pct", "num_trades",
        "profit_factor", "calmar", "final_equity",
    ]}

    processed = 0
    for batch_start in range(0, num_strats, batch_size):
        batch_end = min(batch_start + batch_size, num_strats)
        batch_strats = strategies[batch_start:batch_end]
        bs = len(batch_strats)

        # Generate signal matrix on GPU, transfer to numpy for PnL
        signals = cp.zeros((bs, n), dtype=cp.float64)
        for i, strat in enumerate(batch_strats):
            signals[i] = engine.generate_signals(strat)
        signals_np = cp.asnumpy(signals)

        # Backtest batch (numpy — avoids CUDA 13.1 NVRTC bug)
        metrics = backtest_batch(
            close_np, signals_np, cfg.fee_pct, cfg.slippage_pct,
            cfg.initial_capital, cfg.risk_free_rate, bars_yr,
        )

        for k, v in metrics.items():
            all_results[k].append(v)

        processed += bs
        if processed % 500 == 0 or processed == num_strats:
            log.info(f"  Processed {processed:,}/{num_strats:,} strategies")

    # ── Concatenate results ──
    for k in all_results:
        all_results[k] = np.concatenate(all_results[k])

    t2 = time.time()
    log.info(f"GPU backtest complete: {num_strats:,} strategies × {n:,} bars in {t2-t1:.1f}s")

    # ── Build results DataFrame ──
    results_df = pd.DataFrame({
        "strategy": [s["label"] for s in strategies],
        "type": [s["type"] for s in strategies],
        "total_return_%": all_results["total_return_pct"],
        "ann_return_%": all_results["ann_return_pct"],
        "max_drawdown_%": all_results["max_drawdown_pct"],
        "sharpe": all_results["sharpe"],
        "sortino": all_results["sortino"],
        "win_rate_%": all_results["win_rate_pct"],
        "trades": all_results["num_trades"],
        "profit_factor": all_results["profit_factor"],
        "calmar": all_results["calmar"],
        "final_equity": all_results["final_equity"],
    })

    # ── Composite score: weighted rank across key metrics ──
    # Higher is better for all except max_drawdown
    results_df["dd_inv"] = 100.0 - results_df["max_drawdown_%"]
    rank_cols = ["sharpe", "sortino", "total_return_%", "dd_inv", "profit_factor", "calmar"]
    weights =   [0.30,     0.15,     0.20,             0.15,     0.10,            0.10]

    for col in rank_cols:
        results_df[f"_rank_{col}"] = results_df[col].rank(pct=True)

    results_df["composite_score"] = sum(
        w * results_df[f"_rank_{col}"] for w, col in zip(weights, rank_cols)
    )

    # Drop temp columns
    results_df = results_df.drop(columns=[c for c in results_df.columns if c.startswith("_rank_")] + ["dd_inv"])
    results_df = results_df.sort_values("composite_score", ascending=False).reset_index(drop=True)

    # ── Buy & hold benchmark ──
    bh_return = (close_np[-1] / close_np[0] - 1.0) * 100.0
    bh_equity = cfg.initial_capital * (close_np[-1] / close_np[0])

    # ── Report ──
    top = results_df.head(cfg.top_n)

    print("\n" + "=" * 100)
    print(f"  GPU BACKTEST RESULTS — {cfg.symbol} {cfg.interval} ({cfg.days} days, {n:,} bars)")
    print(f"  {num_strats:,} strategies tested in {t2-t1:.1f}s on RTX 3080")
    print(f"  Fee: {cfg.fee_pct}% + {cfg.slippage_pct}% slippage | Capital: ${cfg.initial_capital:,.0f}")
    print("=" * 100)
    print(f"\n  BENCHMARK: Buy & Hold = {bh_return:+.1f}% (${bh_equity:,.0f})")
    print()

    # Winners table
    print(f"  TOP {cfg.top_n} STRATEGIES (ranked by composite score)")
    print("  " + "-" * 96)
    print(f"  {'#':>3} {'Strategy':<35} {'Return%':>9} {'Ann%':>7} {'MaxDD%':>8} {'Sharpe':>7} {'Sortino':>8} {'WinR%':>6} {'Trades':>7} {'PF':>6} {'Score':>6}")
    print("  " + "-" * 96)

    for i, row in top.iterrows():
        beat = "*" if row["total_return_%"] > bh_return else " "
        print(
            f" {beat}{i+1:>2} {row['strategy']:<35} "
            f"{row['total_return_%']:>+8.1f} {row['ann_return_%']:>+6.1f} "
            f"{row['max_drawdown_%']:>7.1f} {row['sharpe']:>7.2f} "
            f"{row['sortino']:>8.2f} {row['win_rate_%']:>5.1f} "
            f"{int(row['trades']):>7} {row['profit_factor']:>5.2f} "
            f"{row['composite_score']:>.3f}"
        )

    beat_bh = len(results_df[results_df["total_return_%"] > bh_return])
    print("  " + "-" * 96)
    print(f"  {beat_bh}/{num_strats} strategies beat buy & hold  |  * = beats benchmark")

    # ── Breakdown by strategy type ──
    print(f"\n  BEST PER STRATEGY TYPE")
    print("  " + "-" * 80)
    for stype in results_df["type"].unique():
        sub = results_df[results_df["type"] == stype].iloc[0]
        print(f"  {stype:<12} {sub['strategy']:<35} Sharpe={sub['sharpe']:>6.2f}  Return={sub['total_return_%']:>+.1f}%  DD={sub['max_drawdown_%']:.1f}%")

    # ── Winner analysis ──
    winner = results_df.iloc[0]
    print(f"\n  {'='*60}")
    print(f"  WINNER: {winner['strategy']}")
    print(f"  {'='*60}")
    print(f"  Total Return:    {winner['total_return_%']:>+.2f}%")
    print(f"  Annual Return:   {winner['ann_return_%']:>+.2f}%")
    print(f"  Max Drawdown:    {winner['max_drawdown_%']:.2f}%")
    print(f"  Sharpe Ratio:    {winner['sharpe']:.3f}")
    print(f"  Sortino Ratio:   {winner['sortino']:.3f}")
    print(f"  Win Rate:        {winner['win_rate_%']:.1f}%")
    print(f"  Trades:          {int(winner['trades'])}")
    print(f"  Profit Factor:   {winner['profit_factor']:.3f}")
    print(f"  Calmar Ratio:    {winner['calmar']:.3f}")
    print(f"  Final Equity:    ${winner['final_equity']:,.2f}")
    vs = winner['total_return_%'] - bh_return
    print(f"  vs Buy & Hold:   {vs:+.1f}%")

    # ── Save ──
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_path = out_dir / f"{cfg.symbol}_{cfg.interval}_{ts}.csv"
    results_df.to_csv(csv_path, index=False, float_format="%.4f")
    log.info(f"Full results saved: {csv_path}")

    # Summary JSON
    summary = {
        "symbol": cfg.symbol,
        "interval": cfg.interval,
        "days": cfg.days,
        "bars": n,
        "strategies_tested": num_strats,
        "gpu_time_sec": round(t2 - t1, 2),
        "total_time_sec": round(time.time() - t0, 2),
        "buy_hold_return_pct": round(bh_return, 2),
        "winner": {
            "strategy": winner["strategy"],
            "type": winner["type"],
            "total_return_pct": round(winner["total_return_%"], 2),
            "sharpe": round(winner["sharpe"], 3),
            "max_drawdown_pct": round(winner["max_drawdown_%"], 2),
            "composite_score": round(winner["composite_score"], 4),
        },
        "beat_buy_hold": beat_bh,
    }

    import json
    json_path = out_dir / f"{cfg.symbol}_{cfg.interval}_{ts}_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n  Results: {csv_path}")
    print(f"  Summary: {json_path}")
    print()

    return results_df, summary


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="GPU-Accelerated Strategy Discovery Engine")
    ap.add_argument("--symbol", default="BTCUSDT", help="Trading pair (default: BTCUSDT)")
    ap.add_argument("--interval", default="1h", choices=list(INTERVAL_MS.keys()),
                    help="Candle interval (default: 1h)")
    ap.add_argument("--days", type=int, default=365, help="Days of history (default: 365)")
    ap.add_argument("--fee", type=float, default=0.075, help="Fee %% per trade (default: 0.075)")
    ap.add_argument("--slippage", type=float, default=0.02, help="Slippage %% (default: 0.02)")
    ap.add_argument("--capital", type=float, default=10_000, help="Starting capital (default: 10000)")
    ap.add_argument("--top", type=int, default=20, help="Show top N strategies (default: 20)")
    ap.add_argument("--output-dir", default="./backtest_results", help="Output directory")
    args = ap.parse_args()

    cfg = BacktestConfig(
        symbol=args.symbol,
        interval=args.interval,
        days=args.days,
        fee_pct=args.fee,
        slippage_pct=args.slippage,
        initial_capital=args.capital,
        top_n=args.top,
        output_dir=args.output_dir,
    )

    if GPU_AVAILABLE:
        dev = cp.cuda.Device(0)
        mem = dev.mem_info
        log.info(f"GPU: {dev.id} | Free: {mem[0]//1024//1024}MB / {mem[1]//1024//1024}MB")
    else:
        log.info("Running in CPU mode (GPU busy or unavailable)")

    run_backtest(cfg)


if __name__ == "__main__":
    main()
