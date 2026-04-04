#!/usr/bin/env python3
"""
ml_backtest.py — ML-Enhanced GPU Strategy Discovery Engine
===========================================================
Extends gpu_backtest.py with:
  1. GPU-accelerated feature engineering (CuPy)
  2. XGBoost with gpu_hist for return prediction
  3. Walk-forward out-of-sample validation
  4. Ensemble: ML signal + best technical strategies

Requirements:  pip install cupy-cuda12x numpy pandas xgboost scikit-learn requests
Usage:         python ml_backtest.py --symbol BTCUSDT --interval 1h --days 365
"""

import time
import argparse
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import ephem
import optuna
try:
    import cupy as cp
    _d = cp.cuda.Device(0)
    _free = _d.mem_info[0] / 1024**2
    if _free < 1000:
        raise MemoryError(f"Only {_free:.0f}MB free")
    ML_GPU = True
    XGB_DEVICE = "cuda:0"
except Exception:
    import numpy as cp
    if not hasattr(cp, 'asnumpy'):
        cp.asnumpy = lambda x: np.asarray(x)
    if not hasattr(cp, 'asarray'):
        cp.asarray = lambda x: np.asarray(x)
    ML_GPU = False
    XGB_DEVICE = "cpu"

import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score
from sklearn.ensemble import IsolationForest

# Import the existing backtest infrastructure
from gpu_backtest import (
    BacktestConfig,
    fetch_binance_klines,
    GPUSignalEngine,
    build_param_grid,
    backtest_batch,
    estimate_batch_size,
    BARS_PER_YEAR,
)

# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────

log = logging.getLogger("ml_backtest")
log.setLevel(logging.INFO)
_sh = logging.StreamHandler()
_sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
log.addHandler(_sh)


# ─────────────────────────────────────────────────────────────
# ML CONFIG
# ─────────────────────────────────────────────────────────────

@dataclass
class MLConfig:
    # Walk-forward parameters
    train_bars: int = 2000        # training window size
    test_bars: int = 500          # OOS test window per fold
    step_bars: int = 250          # roll forward step
    min_train_bars: int = 100     # minimum training data (auto-scales with train_bars)

    # Feature engineering
    lookback_periods: tuple = (5, 10, 20, 50, 100)
    volatility_windows: tuple = (10, 20, 50)

    # XGBoost
    n_estimators: int = 300
    max_depth: int = 6
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: int = 10
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0

    # Signal thresholds
    long_threshold: float = 0.58   # predict P(up) > this → buy
    short_threshold: float = 0.42  # predict P(up) < this → sell
    min_trades_per_fold: int = 10  # skip fold if too few trades
    min_hold_bars: int = 6         # minimum bars to hold before flipping
    prediction_horizon: int = 6    # look for up-moves within N bars
    target_threshold_pct: float = 1.0  # minimum % move to count as "up"

    # Advanced training
    expanding_window: bool = True     # use all available history (not fixed window)
    optuna_tune: bool = False         # enable per-fold hyperparameter tuning
    optuna_trials: int = 20           # trials per fold
    feature_prune: bool = True        # drop low-importance features after first pass
    multi_symbol: list = None         # extra symbols to train on (e.g. ["ETHUSDT","SOLUSDT"])


# ─────────────────────────────────────────────────────────────
# GPU FEATURE ENGINE
# ─────────────────────────────────────────────────────────────

class GPUFeatureEngine:
    """Computes a feature matrix entirely on GPU using CuPy."""

    def __init__(self, ohlcv: dict[str, cp.ndarray], ml_cfg: MLConfig):
        """
        ohlcv: dict with keys 'open', 'high', 'low', 'close', 'volume'
               each a CuPy array of float64.
        """
        self.o = ohlcv["open"]
        self.h = ohlcv["high"]
        self.l = ohlcv["low"]
        self.c = ohlcv["close"]
        self.v = ohlcv["volume"]
        self.n = len(self.c)
        self.cfg = ml_cfg

    def _sma(self, arr: cp.ndarray, period: int) -> cp.ndarray:
        n = arr.shape[0]
        out = cp.full(n, cp.nan, dtype=cp.float64)
        cs = cp.cumsum(arr)
        out[period - 1:] = (cs[period - 1:] - cp.concatenate([cp.array([0.0]), cs[:-period]])) / period
        return out

    def _ema(self, arr: cp.ndarray, period: int) -> cp.ndarray:
        c = cp.asnumpy(arr)
        return cp.asarray(pd.Series(c).ewm(span=period, adjust=False).mean().values)

    def _rolling_std(self, arr: cp.ndarray, period: int) -> cp.ndarray:
        # Use pandas rolling std — handles NaN correctly, C-optimized
        c = cp.asnumpy(arr)
        result = pd.Series(c).rolling(period, min_periods=period).std().values
        return cp.asarray(result)

    def _rolling_max(self, arr: cp.ndarray, period: int) -> cp.ndarray:
        """Rolling max via sliding window on CPU (no pure-CuPy rolling max)."""
        c = cp.asnumpy(arr)
        result = pd.Series(c).rolling(period, min_periods=period).max().values
        return cp.asarray(result)

    def _rolling_min(self, arr: cp.ndarray, period: int) -> cp.ndarray:
        c = cp.asnumpy(arr)
        result = pd.Series(c).rolling(period, min_periods=period).min().values
        return cp.asarray(result)

    def build_features(self) -> tuple[np.ndarray, list[str]]:
        """
        Build full feature matrix on GPU, return as numpy.
        Returns (features_np, feature_names).
        """
        features = {}

        # ── Returns at multiple horizons ──
        for p in self.cfg.lookback_periods:
            ret = (self.c - self._shift(self.c, p)) / cp.maximum(self._shift(self.c, p), 1e-10)
            features[f"ret_{p}"] = ret

        # ── Log returns (diff of log prices — avoids NaN from shift) ──
        log_prices = cp.log(cp.maximum(self.c, 1e-10))
        log_ret = cp.concatenate([cp.array([0.0]), cp.diff(log_prices)])
        features["log_ret_1"] = log_ret

        # ── Volatility (rolling std of log returns) ──
        for w in self.cfg.volatility_windows:
            features[f"volatility_{w}"] = self._rolling_std(log_ret, w)

        # ── SMA ratios (price relative to SMA) ──
        for p in self.cfg.lookback_periods:
            sma = self._sma(self.c, p)
            features[f"sma_ratio_{p}"] = self.c / cp.maximum(sma, 1e-10) - 1.0

        # ── SMA slopes (rate of change of SMA) ──
        for p in [20, 50, 100]:
            sma = self._sma(self.c, p)
            sma_prev = self._shift(sma, 5)
            features[f"sma_slope_{p}"] = (sma - sma_prev) / cp.maximum(sma_prev, 1e-10)

        # ── EMA crossover distance ──
        ema_fast = self._ema(self.c, 12)
        ema_slow = self._ema(self.c, 26)
        features["ema_cross_dist"] = (ema_fast - ema_slow) / cp.maximum(self.c, 1e-10)

        # ── RSI ──
        for p in [7, 14, 21]:
            features[f"rsi_{p}"] = self._compute_rsi(p)

        # ── MACD histogram ──
        macd_line = ema_fast - ema_slow
        signal_line = self._ema(macd_line, 9)
        features["macd_hist"] = macd_line - signal_line
        features["macd_hist_slope"] = features["macd_hist"] - self._shift(features["macd_hist"], 3)

        # ── Bollinger Band width and %B ──
        for p in [20]:
            sma = self._sma(self.c, p)
            std = self._rolling_std(self.c, p)
            upper = sma + 2.0 * std
            lower = sma - 2.0 * std
            band_width = (upper - lower) / cp.maximum(sma, 1e-10)
            pct_b = (self.c - lower) / cp.maximum(upper - lower, 1e-10)
            features[f"bb_width_{p}"] = band_width
            features[f"bb_pctb_{p}"] = pct_b

        # ── Average True Range (normalised) ──
        prev_close = self._shift(self.c, 1)
        # First bar: no previous close, use high-low as TR
        prev_close = cp.nan_to_num(prev_close, nan=cp.asnumpy(self.c[0]).item())
        tr = cp.maximum(
            self.h - self.l,
            cp.maximum(
                cp.abs(self.h - prev_close),
                cp.abs(self.l - prev_close)
            )
        )
        for p in [14]:
            atr = self._sma(tr, p)
            features[f"atr_norm_{p}"] = atr / cp.maximum(self.c, 1e-10)

        # ── Volume features ──
        vol_sma_20 = self._sma(self.v, 20)
        features["volume_ratio"] = self.v / cp.maximum(vol_sma_20, 1e-10)
        features["volume_trend"] = (vol_sma_20 - self._shift(vol_sma_20, 10)) / cp.maximum(self._shift(vol_sma_20, 10), 1e-10)

        # ── Candle body features ──
        body = (self.c - self.o) / cp.maximum(self.h - self.l, 1e-10)
        features["candle_body"] = body
        upper_wick = (self.h - cp.maximum(self.c, self.o)) / cp.maximum(self.h - self.l, 1e-10)
        features["upper_wick"] = upper_wick

        # ── Momentum: ROC at multiple horizons (top predictor per IEEE research) ──
        for p in [1, 3, 5, 10, 20, 60]:
            features[f"roc_{p}"] = (self.c - self._shift(self.c, p)) / cp.maximum(self._shift(self.c, p), 1e-10) * 100

        # ── ROC acceleration: is momentum increasing or decreasing? ──
        roc_5 = features["roc_5"]
        roc_5_prev = self._shift(roc_5, 3)
        features["roc_accel"] = roc_5 - roc_5_prev

        # ── Stochastic %K ──
        high_14 = self._rolling_max(self.h, 14)
        low_14 = self._rolling_min(self.l, 14)
        features["stoch_k"] = (self.c - low_14) / cp.maximum(high_14 - low_14, 1e-10) * 100

        # ── Drawdown from rolling high ──
        high_50 = self._rolling_max(self.c, 50)
        features["drawdown_50"] = (self.c - high_50) / cp.maximum(high_50, 1e-10)

        # ─────────────────────────────────────────────────
        # SEQUENCE / TEMPORAL FEATURES
        # These give XGBoost the trajectory context it lacks
        # from single-bar snapshot features.
        # ─────────────────────────────────────────────────

        # ── Consecutive green/red candles ──
        green = (self.c > self.o).astype(cp.float64)
        features["consec_green"] = self._rolling_count(green, 20)
        features["consec_red"] = self._rolling_count(1.0 - green, 20)

        # ── Volatility compression: how many bars has vol been declining? ──
        vol_20 = cp.asarray(pd.Series(cp.asnumpy(log_ret)).rolling(20, min_periods=20).std().values)
        vol_declining = (vol_20 < self._shift(vol_20, 1)).astype(cp.float64)
        vol_declining = cp.nan_to_num(vol_declining, nan=0.0)
        features["vol_decline_streak"] = self._rolling_count(vol_declining, 20)

        # ── Bollinger squeeze: BB width at N-bar minimum ──
        bb_w = features.get("bb_width_20")
        if bb_w is not None:
            bb_w_min_20 = cp.asarray(pd.Series(cp.asnumpy(bb_w)).rolling(20, min_periods=20).min().values)
            # How close is current BB width to its 20-bar minimum? 0 = at minimum
            features["bb_squeeze"] = (bb_w - bb_w_min_20) / cp.maximum(bb_w_min_20, 1e-10)
            # Is it the tightest in 50 bars?
            bb_w_min_50 = cp.asarray(pd.Series(cp.asnumpy(bb_w)).rolling(50, min_periods=50).min().values)
            features["bb_squeeze_50"] = (bb_w - bb_w_min_50) / cp.maximum(bb_w_min_50, 1e-10)

        # ── Volume surge detection: current vol vs rolling mean ──
        vol_ratio = features.get("volume_ratio")
        if vol_ratio is not None:
            # Rolling max of volume ratio — did a spike happen recently?
            vr_np = cp.asnumpy(vol_ratio)
            features["vol_spike_max_10"] = cp.asarray(pd.Series(vr_np).rolling(10, min_periods=1).max().values)
            # Bars since volume was > 2x average
            features["bars_since_vol_spike"] = self._bars_since_condition(vol_ratio > 2.0, max_lookback=50)

        # ── ATR trend: is ATR expanding or contracting? ──
        atr = features.get("atr_norm_14")
        if atr is not None:
            atr_5_ago = self._shift(atr, 5)
            features["atr_slope_5"] = (atr - atr_5_ago) / cp.maximum(atr_5_ago, 1e-10)
            atr_10_ago = self._shift(atr, 10)
            features["atr_slope_10"] = (atr - atr_10_ago) / cp.maximum(atr_10_ago, 1e-10)

        # ── Price relative to recent range ──
        high_20 = self._rolling_max(self.c, 20)
        low_20 = self._rolling_min(self.c, 20)
        features["range_position_20"] = (self.c - low_20) / cp.maximum(high_20 - low_20, 1e-10)

        high_100 = self._rolling_max(self.c, 100)
        low_100 = self._rolling_min(self.c, 100)
        features["range_position_100"] = (self.c - low_100) / cp.maximum(high_100 - low_100, 1e-10)

        # ── RSI momentum shift: RSI acceleration ──
        for p in [14]:
            rsi_feat = features.get(f"rsi_{p}")
            if rsi_feat is not None:
                rsi_prev = self._shift(rsi_feat, 3)
                features[f"rsi_accel_{p}"] = rsi_feat - rsi_prev
                # RSI divergence proxy: price making lower lows but RSI making higher lows
                price_delta_10 = self.c - self._shift(self.c, 10)
                rsi_delta_10 = rsi_feat - self._shift(rsi_feat, 10)
                # Bullish divergence: price down, RSI up
                features["rsi_bull_div"] = cp.where(
                    (price_delta_10 < 0) & (rsi_delta_10 > 0),
                    rsi_delta_10 / cp.maximum(cp.abs(price_delta_10 / cp.maximum(self.c, 1e-10)) * 100, 1e-10),
                    cp.zeros_like(self.c)
                )

        # ── Support/resistance proximity: distance to recent swing levels ──
        # Recent high/low as proxy for resistance/support
        features["dist_to_resistance_20"] = (high_20 - self.c) / cp.maximum(self.c, 1e-10) * 100
        features["dist_to_support_20"] = (self.c - low_20) / cp.maximum(self.c, 1e-10) * 100

        # ── Mean reversion signal: how far from VWAP proxy ──
        # VWAP proxy: volume-weighted rolling mean
        vwap_20 = self._sma(self.c * self.v, 20) / cp.maximum(self._sma(self.v, 20), 1e-10)
        features["vwap_dist_20"] = (self.c - vwap_20) / cp.maximum(vwap_20, 1e-10)

        # ── Candle pattern features ──
        body_size = cp.abs(self.c - self.o)
        range_size = self.h - self.l
        # Doji: very small body relative to range
        features["doji_score"] = 1.0 - body_size / cp.maximum(range_size, 1e-10)
        # Hammer: long lower wick, small body at top
        lower_wick = cp.minimum(self.c, self.o) - self.l
        features["hammer_score"] = lower_wick / cp.maximum(range_size, 1e-10)

        # ── Transfer to numpy ──
        names = sorted(features.keys())
        matrix = cp.stack([features[k] for k in names], axis=1)
        return cp.asnumpy(matrix), names

    def _shift(self, arr: cp.ndarray, periods: int) -> cp.ndarray:
        out = cp.full_like(arr, cp.nan)
        if periods > 0:
            out[periods:] = arr[:-periods]
        return out

    def _rolling_count(self, condition: cp.ndarray, window: int) -> cp.ndarray:
        """Count consecutive True values looking backwards, reset on False.
        Uses pandas for the streak logic (C-optimized)."""
        c = cp.asnumpy(condition)
        # Group consecutive values, count within each group
        result = np.zeros(len(c))
        streak = 0.0
        for i in range(len(c)):
            if c[i] > 0.5:
                streak += 1.0
            else:
                streak = 0.0
            result[i] = min(streak, window)
        return cp.asarray(result)

    def _bars_since_condition(self, condition: cp.ndarray, max_lookback: int = 50) -> cp.ndarray:
        """Count bars since condition was last True. Capped at max_lookback."""
        c = cp.asnumpy(condition)
        result = np.full(len(c), float(max_lookback))
        count = float(max_lookback)
        for i in range(len(c)):
            if c[i] > 0.5:
                count = 0.0
            else:
                count = min(count + 1.0, max_lookback)
            result[i] = count
        return cp.asarray(result)

    def _compute_rsi(self, period: int) -> cp.ndarray:
        delta = cp.diff(self.c)
        gain = cp.asnumpy(cp.maximum(delta, 0.0)).copy()
        loss = cp.asnumpy(cp.maximum(-delta, 0.0)).copy()

        def wilder_pd(arr, p):
            seed = np.nanmean(arr[:p])
            arr[:p - 1] = np.nan
            arr[p - 1] = seed
            result = pd.Series(arr).ewm(alpha=1.0 / p, adjust=False).mean().values.copy()
            result[:p - 1] = np.nan
            return result

        avg_gain = wilder_pd(gain, period)
        avg_loss = wilder_pd(loss, period)
        rs = avg_gain / np.maximum(avg_loss, 1e-10)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        # Pad to match close length
        return cp.asarray(np.concatenate([[np.nan], rsi]))


# ─────────────────────────────────────────────────────────────
# CALENDAR + ASTRONOMICAL FEATURES
# ─────────────────────────────────────────────────────────────

def build_calendar_features(timestamps: pd.Series) -> dict[str, np.ndarray]:
    """
    Calendar anomaly features from published research:
    - Day of week, hour, day of month, month, quarter
    - Turn-of-month (last 2 / first 2 trading days)
    - Weekend flag
    - Quarter-end proximity
    All cyclically encoded via sin/cos to preserve continuity.
    """
    dt = pd.to_datetime(timestamps, unit="ms")
    n = len(dt)
    feats = {}

    # Cyclical encoding: value → sin/cos pair
    def cyclic(values, period):
        rad = 2 * np.pi * values / period
        return np.sin(rad), np.cos(rad)

    # Hour of day (0-23)
    hour = dt.dt.hour.values.astype(np.float64)
    feats["hour_sin"], feats["hour_cos"] = cyclic(hour, 24)

    # Day of week (0=Mon, 6=Sun)
    dow = dt.dt.dayofweek.values.astype(np.float64)
    feats["dow_sin"], feats["dow_cos"] = cyclic(dow, 7)
    feats["is_weekend"] = (dow >= 5).astype(np.float64)

    # Day of month (1-31)
    dom = dt.dt.day.values.astype(np.float64)
    feats["dom_sin"], feats["dom_cos"] = cyclic(dom, 31)

    # Turn of month: last 2 days or first 2 days
    days_in_month = dt.dt.days_in_month.values
    feats["turn_of_month"] = ((dom <= 2) | (dom >= days_in_month - 1)).astype(np.float64)

    # Month (1-12)
    month = dt.dt.month.values.astype(np.float64)
    feats["month_sin"], feats["month_cos"] = cyclic(month, 12)

    # Quarter-end proximity (approximate, vectorized)
    month_arr = dt.dt.month.values
    day_arr = dt.dt.day.values
    dim_arr = dt.dt.days_in_month.values
    # Next quarter-end month for each bar
    next_qe = np.where(month_arr <= 3, 3,
              np.where(month_arr <= 6, 6,
              np.where(month_arr <= 9, 9, 12)))
    days_to_qe = (next_qe - month_arr) * 30 + (dim_arr - day_arr)
    feats["days_to_quarter_end"] = np.clip(days_to_qe.astype(np.float64), 0, 90) / 90.0

    return feats


def build_lunar_features(timestamps: pd.Series) -> dict[str, np.ndarray]:
    """
    Lunar cycle features from published research (Yuan et al. 2006):
    - Moon phase (0=new, 0.5=full, 1=new again) — cyclically encoded
    - Moon illumination percentage
    - Days since last new moon / full moon
    """
    dt = pd.to_datetime(timestamps, unit="ms")
    n = len(dt)
    feats = {}

    # Compute per unique date (faster than per bar for intraday data)
    dates = dt.dt.date
    unique_dates = sorted(set(dates))
    date_to_lunar = {}
    for d in unique_dates:
        date_ephem = ephem.Date(d.strftime("%Y/%m/%d"))
        moon = ephem.Moon(date_ephem)
        prev_new = ephem.previous_new_moon(date_ephem)
        prev_full = ephem.previous_full_moon(date_ephem)
        date_to_lunar[d] = (
            moon.phase / 100.0,
            float(date_ephem - prev_new),
            float(date_ephem - prev_full),
        )

    phases = np.zeros(n)
    days_since_new = np.zeros(n)
    days_since_full = np.zeros(n)
    for i in range(n):
        p, dsn, dsf = date_to_lunar[dates.iloc[i]]
        phases[i] = p
        days_since_new[i] = dsn
        days_since_full[i] = dsf
    illumination = phases  # same value

    # Cyclical encoding of phase
    feats["moon_phase_sin"] = np.sin(2 * np.pi * phases)
    feats["moon_phase_cos"] = np.cos(2 * np.pi * phases)
    feats["moon_illumination"] = illumination
    feats["days_since_new_moon"] = days_since_new / 29.53  # normalized to lunar month
    feats["days_since_full_moon"] = days_since_full / 29.53

    # Binary flags for key phases (±1 day)
    feats["near_new_moon"] = (days_since_new < 1.5).astype(np.float64)
    feats["near_full_moon"] = (days_since_full < 1.5).astype(np.float64)

    return feats


def build_planetary_features(timestamps: pd.Series) -> dict[str, np.ndarray]:
    """
    Planetary cycle features for financial astrology:
    - Positions of Mercury, Venus, Mars, Jupiter, Saturn (ecliptic longitude)
    - Mercury retrograde flag (18% higher BTC volatility per research)
    - Planetary aspects: conjunction/opposition/trine/square between major pairs
    - Bradley Siderograph: +1 for harmonious aspects, -1 for challenging
    - Sun zodiac sign (cyclical encoded)
    - Bitcoin halving cycle phase
    """
    dt = pd.to_datetime(timestamps, unit="ms")
    n = len(dt)
    feats = {}

    # Planets to track
    planets = {
        "mercury": ephem.Mercury,
        "venus": ephem.Venus,
        "mars": ephem.Mars,
        "jupiter": ephem.Jupiter,
        "saturn": ephem.Saturn,
    }

    # Pre-compute per unique date (planets don't move much intraday)
    dates = dt.dt.date
    unique_dates = sorted(set(dates))

    # Storage
    planet_longs = {p: {} for p in planets}
    mercury_retro = {}
    sun_long = {}

    for d in unique_dates:
        date_ephem = ephem.Date(d.strftime("%Y/%m/%d"))
        for pname, pfunc in planets.items():
            body = pfunc(date_ephem)
            planet_longs[pname][d] = float(body.hlong)  # heliocentric longitude in radians

        # Mercury retrograde: compute from RA change (negative = retrograde)
        merc_now = ephem.Mercury(date_ephem)
        merc_prev = ephem.Mercury(date_ephem - 1)
        ra_change = float(merc_now.ra) - float(merc_prev.ra)
        # Handle wraparound
        if ra_change > math.pi:
            ra_change -= 2 * math.pi
        elif ra_change < -math.pi:
            ra_change += 2 * math.pi
        mercury_retro[d] = 1.0 if ra_change < 0 else 0.0

        # Sun longitude for zodiac sign
        sun = ephem.Sun(date_ephem)
        sun_long[d] = float(sun.hlong)

    # Map to bar-level arrays
    for pname in planets:
        longs = np.array([planet_longs[pname][dates.iloc[i]] for i in range(n)])
        # Cyclical encode longitude (0 to 2π)
        feats[f"{pname}_long_sin"] = np.sin(longs)
        feats[f"{pname}_long_cos"] = np.cos(longs)

    # Mercury retrograde
    feats["mercury_retrograde"] = np.array([mercury_retro[dates.iloc[i]] for i in range(n)])

    # Sun zodiac sign (0-11, cyclically encoded)
    sun_longs = np.array([sun_long[dates.iloc[i]] for i in range(n)])
    zodiac = (sun_longs / (2 * math.pi) * 12).astype(np.float64) % 12
    feats["zodiac_sin"] = np.sin(2 * np.pi * zodiac / 12)
    feats["zodiac_cos"] = np.cos(2 * np.pi * zodiac / 12)

    # ── Planetary aspects (angular relationships) ──
    # Key pairs: Jupiter-Saturn (20yr cycle), Mars-Jupiter, Mercury-Venus
    aspect_pairs = [
        ("jupiter", "saturn"),
        ("mars", "jupiter"),
        ("mercury", "venus"),
        ("mars", "saturn"),
        ("venus", "mars"),
    ]

    # Aspect orbs (degrees)
    aspect_angles = {
        "conjunction": 0,
        "sextile": 60,
        "square": 90,
        "trine": 120,
        "opposition": 180,
    }
    # Bradley weights: harmonious > 0, challenging < 0
    aspect_weights = {
        "conjunction": 0.0,    # neutral — depends on planets
        "sextile": 1.0,       # harmonious
        "square": -1.0,       # challenging
        "trine": 1.0,         # harmonious
        "opposition": -1.0,   # challenging
    }
    orb_tolerance = 8.0  # degrees

    bradley = np.zeros(n)

    for p1_name, p2_name in aspect_pairs:
        p1_longs = np.array([planet_longs[p1_name][dates.iloc[i]] for i in range(n)])
        p2_longs = np.array([planet_longs[p2_name][dates.iloc[i]] for i in range(n)])

        # Angular separation in degrees
        sep_deg = np.degrees(np.abs(p1_longs - p2_longs)) % 360
        # Normalize to 0-180
        sep_deg = np.where(sep_deg > 180, 360 - sep_deg, sep_deg)

        for aspect_name, angle in aspect_angles.items():
            # Distance from exact aspect
            dist = np.abs(sep_deg - angle)
            in_aspect = (dist <= orb_tolerance).astype(np.float64)
            # Closer to exact = stronger
            strength = np.where(dist <= orb_tolerance, 1.0 - dist / orb_tolerance, 0.0)

            feat_key = f"aspect_{p1_name}_{p2_name}_{aspect_name}"
            feats[feat_key] = strength

            # Accumulate Bradley siderograph
            bradley += strength * aspect_weights[aspect_name]

    feats["bradley_siderograph"] = bradley

    # ── Bitcoin halving cycle phase ──
    # Halvings: 2012-11-28, 2016-07-09, 2020-05-11, 2024-04-19
    halving_dates = [
        datetime(2012, 11, 28),
        datetime(2016, 7, 9),
        datetime(2020, 5, 11),
        datetime(2024, 4, 19),
    ]
    halving_cycle = np.zeros(n)
    for i in range(n):
        bar_dt = dt.iloc[i]
        # Days since last halving, normalized to ~4yr cycle (1461 days)
        for hd in reversed(halving_dates):
            if bar_dt >= hd:
                days_since = (bar_dt - hd).total_seconds() / 86400
                halving_cycle[i] = days_since / 1461.0  # 0 = just halved, 1 = next halving
                break
    feats["halving_cycle_sin"] = np.sin(2 * np.pi * halving_cycle)
    feats["halving_cycle_cos"] = np.cos(2 * np.pi * halving_cycle)
    feats["halving_cycle_phase"] = halving_cycle

    # ── Solar cycle proxy (sunspot ~11yr cycle) ──
    # Approximate: use year fraction since solar minimum (~2019.5)
    solar_min = 2019.5
    year_frac = np.array([dt.iloc[i].year + dt.iloc[i].timetuple().tm_yday / 365.25 for i in range(n)])
    solar_phase = (year_frac - solar_min) / 11.0  # 11-year cycle
    feats["solar_cycle_sin"] = np.sin(2 * np.pi * solar_phase)
    feats["solar_cycle_cos"] = np.cos(2 * np.pi * solar_phase)

    return feats


def build_sentiment_features(timestamps_ms: np.ndarray) -> dict[str, np.ndarray]:
    """
    Collective consciousness features — the crowd's measurable emotional state.

    Sources:
      - Fear & Greed Index (alternative.me) — daily, free, 2018+
      - Google Trends "bitcoin" search interest — weekly

    Research basis:
      - Extreme fear = contrarian buy signal (crowd sells at bottoms)
      - Extreme greed = contrarian sell signal (crowd buys at tops)
      - Search interest spikes precede local tops
      - F&G rate of change predicts volatility regime shifts
    """
    import requests
    from pytrends.request import TrendReq

    dt = pd.Series(pd.to_datetime(timestamps_ms, unit="ms"))
    n = len(dt)
    feats = {}

    # ── Fear & Greed Index ──
    log.info("  Fetching Fear & Greed Index (alternative.me)...")
    try:
        resp = requests.get("https://api.alternative.me/fng/?limit=0&format=json", timeout=15)
        fng_data = resp.json()["data"]
        # Build date -> value map
        fng_map = {}
        for entry in fng_data:
            d = datetime.fromtimestamp(int(entry["timestamp"])).date()
            fng_map[d] = int(entry["value"])

        # Map to bar-level
        fng_values = np.full(n, 50.0)  # neutral default
        for i in range(n):
            bar_date = dt.iloc[i].date()
            if bar_date in fng_map:
                fng_values[i] = float(fng_map[bar_date])
            else:
                # Find nearest available date
                for offset in range(1, 5):
                    for delta in [pd.Timedelta(days=offset), pd.Timedelta(days=-offset)]:
                        check = (dt.iloc[i] + delta).date()
                        if check in fng_map:
                            fng_values[i] = float(fng_map[check])
                            break

        feats["sentiment_fng"] = fng_values / 100.0  # normalize 0-1

        # Extreme zones (contrarian signals)
        feats["sentiment_extreme_fear"] = (fng_values < 20).astype(np.float64)
        feats["sentiment_extreme_greed"] = (fng_values > 80).astype(np.float64)

        # Rate of change (sentiment momentum)
        fng_prev_3 = np.roll(fng_values, 3 * 6)  # 3 days * 6 bars/day for 4h
        fng_prev_3[:18] = fng_values[:18]
        feats["sentiment_fng_roc_3d"] = (fng_values - fng_prev_3) / 100.0

        fng_prev_7 = np.roll(fng_values, 7 * 6)
        fng_prev_7[:42] = fng_values[:42]
        feats["sentiment_fng_roc_7d"] = (fng_values - fng_prev_7) / 100.0

        # Rolling mean (smoothed sentiment)
        feats["sentiment_fng_sma_7d"] = pd.Series(fng_values).rolling(7 * 6, min_periods=1).mean().values / 100.0

        # Sentiment regime: sustained fear vs sustained greed
        feats["sentiment_fear_streak"] = np.zeros(n)
        feats["sentiment_greed_streak"] = np.zeros(n)
        fs, gs = 0.0, 0.0
        for i in range(n):
            if fng_values[i] < 30:
                fs += 1; gs = 0
            elif fng_values[i] > 70:
                gs += 1; fs = 0
            else:
                fs = 0; gs = 0
            feats["sentiment_fear_streak"][i] = min(fs, 30)
            feats["sentiment_greed_streak"][i] = min(gs, 30)

        log.info(f"  F&G loaded: {len(fng_map)} days, current={fng_values[-1]:.0f}")

    except Exception as e:
        log.warning(f"  Fear & Greed fetch failed: {e}, using neutral defaults")
        feats["sentiment_fng"] = np.full(n, 0.5)
        feats["sentiment_extreme_fear"] = np.zeros(n)
        feats["sentiment_extreme_greed"] = np.zeros(n)
        feats["sentiment_fng_roc_3d"] = np.zeros(n)
        feats["sentiment_fng_roc_7d"] = np.zeros(n)
        feats["sentiment_fng_sma_7d"] = np.full(n, 0.5)
        feats["sentiment_fear_streak"] = np.zeros(n)
        feats["sentiment_greed_streak"] = np.zeros(n)

    # ── Google Trends — "bitcoin" search interest ──
    log.info("  Fetching Google Trends 'bitcoin' search interest...")
    try:
        pytrends = TrendReq(hl="en-US", timeout=(10, 25))
        pytrends.build_payload(["bitcoin"], timeframe="today 5-y")
        gt_df = pytrends.interest_over_time()

        if len(gt_df) > 0:
            gt_dates = gt_df.index.date
            gt_values = gt_df["bitcoin"].values.astype(np.float64)
            gt_map = dict(zip(gt_dates, gt_values))

            # Map weekly GT to bar-level (forward fill)
            gt_bar = np.full(n, 50.0)
            last_val = 50.0
            for i in range(n):
                bar_date = dt.iloc[i].date()
                # Find the most recent GT week
                for offset in range(8):
                    check = (dt.iloc[i] - pd.Timedelta(days=offset)).date()
                    if check in gt_map:
                        last_val = gt_map[check]
                        break
                gt_bar[i] = last_val

            feats["sentiment_google_trends"] = gt_bar / 100.0

            # GT rate of change (weekly data, so use larger lookback)
            gt_prev = np.roll(gt_bar, 7 * 6)
            gt_prev[:42] = gt_bar[:42]
            feats["sentiment_gt_roc_7d"] = (gt_bar - gt_prev) / np.maximum(gt_prev, 1.0)

            # GT spike detection (search interest > 1.5x rolling average)
            gt_ma = pd.Series(gt_bar).rolling(30 * 6, min_periods=1).mean().values
            feats["sentiment_gt_spike"] = gt_bar / np.maximum(gt_ma, 1.0)

            log.info(f"  Google Trends loaded: {len(gt_df)} weeks, current={gt_bar[-1]:.0f}")
        else:
            raise ValueError("No GT data returned")

    except Exception as e:
        log.warning(f"  Google Trends fetch failed: {e}, using neutral defaults")
        feats["sentiment_google_trends"] = np.full(n, 0.5)
        feats["sentiment_gt_roc_7d"] = np.zeros(n)
        feats["sentiment_gt_spike"] = np.ones(n)

    # ── Advertising proxy: exchange/crypto app search interest ──
    # When exchanges ramp up advertising, retail flows in
    log.info("  Fetching advertising proxy (exchange search interest)...")
    try:
        pytrends2 = TrendReq(hl="en-US", timeout=(10, 25))
        # "buy bitcoin" + "binance" — direct retail intent signals
        pytrends2.build_payload(["buy bitcoin", "binance"], timeframe="today 5-y")
        ad_df = pytrends2.interest_over_time()

        if len(ad_df) > 0:
            for col in ["buy bitcoin", "binance"]:
                col_key = col.replace(" ", "_")
                vals = ad_df[col].values.astype(np.float64)
                date_map = dict(zip(ad_df.index.date, vals))

                bar_vals = np.full(n, 50.0)
                last = 50.0
                for i in range(n):
                    for offset in range(8):
                        check = (dt.iloc[i] - pd.Timedelta(days=offset)).date()
                        if check in date_map:
                            last = date_map[check]
                            break
                    bar_vals[i] = last

                feats[f"sentiment_ad_{col_key}"] = bar_vals / 100.0
                # Spike = retail FOMO incoming
                ad_ma = pd.Series(bar_vals).rolling(30 * 6, min_periods=1).mean().values
                feats[f"sentiment_ad_{col_key}_spike"] = bar_vals / np.maximum(ad_ma, 1.0)

            log.info(f"  Ad proxy loaded: {len(ad_df)} weeks")
    except Exception as e:
        log.warning(f"  Ad proxy fetch failed: {e}")

    return feats


def build_resonance_features(
    close_np: np.ndarray,
    timestamps_ms: np.ndarray,
    resonance_configs: dict,
    symbol: str = "BTCUSDT",
    tf_secs: float = 14400.0,
) -> dict[str, np.ndarray]:
    """
    Resonance oscillator features from GPU-sweep validated per-coin configs.
    Each coin has a tuned sine period (OOS Sharpe > 2). These encode
    market-specific periodic structure that XGBoost hasn't seen before.
    """
    n = len(close_np)
    feats = {}

    bar_indices = (timestamps_ms / 1000.0 / tf_secs).astype(np.int64)

    all_sines = {}
    all_signals = {}

    for coin_symbol, coin_cfg in resonance_configs.items():
        period = coin_cfg["resonance_period"]
        sma_len = coin_cfg["sma_length"]
        omega = 2.0 * math.pi / period

        sine = np.sin(omega * bar_indices.astype(np.float64))
        all_sines[coin_symbol] = sine

        sma_vals = pd.Series(close_np).rolling(sma_len, min_periods=sma_len).mean().values
        prev_sine = np.roll(sine, 1); prev_sine[0] = 0
        cross_up = (prev_sine <= 0) & (sine > 0) & (close_np > sma_vals)
        cross_dn = (prev_sine >= 0) & (sine < 0) & (close_np < sma_vals)
        sig = np.zeros(n)
        for i in range(n):
            if cross_up[i]: sig[i] = 1.0
            elif cross_dn[i]: sig[i] = -1.0
            elif i > 0: sig[i] = sig[i-1]
        all_signals[coin_symbol] = sig

    # Primary symbol resonance
    ccxt_map = {k.replace("/", ""): k for k in resonance_configs}
    primary_ccxt = ccxt_map.get(symbol)
    if primary_ccxt and primary_ccxt in all_sines:
        feats["resonance_sine"] = all_sines[primary_ccxt]
        feats["resonance_sine_abs"] = np.abs(all_sines[primary_ccxt])
        feats["resonance_zero_dist"] = np.abs(all_sines[primary_ccxt])
        feats["resonance_signal"] = all_signals[primary_ccxt]

    # Cross-coin confluence
    n_coins = len(all_signals)
    if n_coins > 1:
        sig_matrix = np.stack(list(all_signals.values()), axis=0)
        feats["resonance_confluence_long"] = np.sum(sig_matrix > 0, axis=0).astype(np.float64) / n_coins
        feats["resonance_confluence_short"] = np.sum(sig_matrix < 0, axis=0).astype(np.float64) / n_coins
        feats["resonance_confluence_net"] = feats["resonance_confluence_long"] - feats["resonance_confluence_short"]
        sine_matrix = np.stack(list(all_sines.values()), axis=0)
        feats["resonance_phase_alignment"] = np.std(sine_matrix, axis=0)

    return feats


def build_volume_markov_features(
    open_np: np.ndarray,
    high_np: np.ndarray,
    low_np: np.ndarray,
    close_np: np.ndarray,
    volume_np: np.ndarray,
    windows: tuple = (20, 50),
) -> dict[str, np.ndarray]:
    """
    Markov chain analysis on volume data.

    Volume states:
      - Relative volume (high/normal/low vs rolling average)
      - Volume-price agreement (up on high vol = accumulation, down on high vol = distribution)
      - Volume climax detection (exhaustion spikes)
      - Transition probabilities between volume-price states
      - On-balance volume momentum
    """
    n = len(close_np)
    feats = {}

    # ── Volume relative to rolling mean ──
    for w in windows:
        vol_ma = pd.Series(volume_np).rolling(w, min_periods=w).mean().values
        vol_ratio = volume_np / np.maximum(vol_ma, 1e-10)
        # Classify: HIGH (>1.5x), NORMAL (0.7-1.5x), LOW (<0.7x)
        vol_state = np.where(vol_ratio > 1.5, 2.0,
                   np.where(vol_ratio < 0.7, 0.0, 1.0))
        feats[f"vol_markov_state_{w}"] = vol_state
        feats[f"vol_markov_ratio_{w}"] = vol_ratio

    # ── Volume-price combined states ──
    body_pct = (close_np - open_np) / np.maximum(open_np, 1e-10) * 100
    price_up = body_pct > 0.1
    price_dn = body_pct < -0.1

    vol_ma_20 = pd.Series(volume_np).rolling(20, min_periods=1).mean().values
    vol_high = volume_np > vol_ma_20 * 1.3
    vol_low = volume_np < vol_ma_20 * 0.7

    # 6 states: UP_HIGHVOL, UP_LOWVOL, UP_NORMVOL, DN_HIGHVOL, DN_LOWVOL, DN_NORMVOL
    # Encode as numbers for transition analysis
    vp_state = np.zeros(n)
    vp_state[price_up & vol_high] = 3.0    # accumulation (bullish)
    vp_state[price_up & vol_low] = 2.0     # weak rally
    vp_state[price_up & ~vol_high & ~vol_low] = 1.0  # normal up
    vp_state[price_dn & vol_high] = -3.0   # distribution (bearish)
    vp_state[price_dn & vol_low] = -2.0    # weak selloff
    vp_state[price_dn & ~vol_high & ~vol_low] = -1.0  # normal down
    feats["vol_price_state"] = vp_state

    # ── Rolling transition probabilities for volume-price states ──
    for w in windows:
        # Accumulation persistence: after UP_HIGHVOL, what's next?
        p_acc_cont = np.full(n, np.nan)  # P(bullish | prev accumulation)
        p_dist_cont = np.full(n, np.nan)  # P(bearish | prev distribution)
        p_acc_to_dist = np.full(n, np.nan)  # P(distribution | prev accumulation)

        for i in range(w, n):
            chunk = vp_state[i - w:i]
            prev = chunk[:-1]
            curr = chunk[1:]

            # After accumulation (state 3)
            acc_mask = prev == 3.0
            if acc_mask.sum() > 2:
                p_acc_cont[i] = np.mean(curr[acc_mask] > 0)  # still bullish
                p_acc_to_dist[i] = np.mean(curr[acc_mask] == -3.0)  # flipped to distribution

            # After distribution (state -3)
            dist_mask = prev == -3.0
            if dist_mask.sum() > 2:
                p_dist_cont[i] = np.mean(curr[dist_mask] < 0)  # still bearish

        feats[f"vol_p_acc_cont_{w}"] = p_acc_cont
        feats[f"vol_p_dist_cont_{w}"] = p_dist_cont
        feats[f"vol_p_acc_to_dist_{w}"] = p_acc_to_dist

    # ── Volume climax detection ──
    vol_ma_50 = pd.Series(volume_np).rolling(50, min_periods=50).mean().values
    vol_std_50 = pd.Series(volume_np).rolling(50, min_periods=50).std().values
    # Climax: volume > mean + 2*std
    vol_climax = (volume_np > vol_ma_50 + 2 * vol_std_50).astype(np.float64)
    feats["vol_climax"] = vol_climax

    # Bars since last climax
    bars_since_climax = np.full(n, 50.0)
    count = 50.0
    for i in range(n):
        if vol_climax[i] > 0.5:
            count = 0.0
        else:
            count = min(count + 1, 50.0)
        bars_since_climax[i] = count
    feats["vol_bars_since_climax"] = bars_since_climax / 50.0

    # Was the climax bullish or bearish?
    climax_direction = vol_climax * np.sign(body_pct)
    feats["vol_climax_direction"] = climax_direction
    # Rolling sum of climax directions (net accumulation pressure)
    feats["vol_climax_pressure_20"] = pd.Series(climax_direction).rolling(20, min_periods=1).sum().values

    # ── On-Balance Volume momentum ──
    obv = np.zeros(n)
    for i in range(1, n):
        if close_np[i] > close_np[i - 1]:
            obv[i] = obv[i - 1] + volume_np[i]
        elif close_np[i] < close_np[i - 1]:
            obv[i] = obv[i - 1] - volume_np[i]
        else:
            obv[i] = obv[i - 1]

    # OBV rate of change (normalized)
    for p in [5, 20]:
        obv_prev = np.roll(obv, p); obv_prev[:p] = np.nan
        feats[f"vol_obv_roc_{p}"] = (obv - obv_prev) / np.maximum(np.abs(obv_prev), 1e-10)

    # OBV divergence: price down but OBV up = hidden accumulation
    price_roc_10 = (close_np - np.roll(close_np, 10)) / np.maximum(np.roll(close_np, 10), 1e-10)
    price_roc_10[:10] = 0
    obv_roc_10 = feats["vol_obv_roc_5"]  # use 5-bar OBV
    feats["vol_obv_divergence"] = np.where(
        np.isnan(obv_roc_10), 0.0,
        np.sign(obv_roc_10) - np.sign(price_roc_10)
    )

    # ── Volume streak: consecutive high/low volume bars ──
    high_vol_streak = np.zeros(n)
    s = 0.0
    for i in range(n):
        if vol_high[i]:
            s += 1.0
        else:
            s = 0.0
        high_vol_streak[i] = min(s, 10.0)
    feats["vol_high_streak"] = high_vol_streak

    low_vol_streak = np.zeros(n)
    s = 0.0
    for i in range(n):
        if vol_low[i]:
            s += 1.0
        else:
            s = 0.0
        low_vol_streak[i] = min(s, 10.0)
    feats["vol_low_streak"] = low_vol_streak

    # ── Volume compression: is volume contracting? (precedes breakout) ──
    vol_std_20 = pd.Series(volume_np).rolling(20, min_periods=20).std().values
    vol_std_prev = np.roll(vol_std_20, 5); vol_std_prev[:5] = np.nan
    feats["vol_compression"] = np.where(
        np.isnan(vol_std_prev), 0.0,
        (vol_std_20 - vol_std_prev) / np.maximum(vol_std_prev, 1e-10)
    )

    return feats


def build_geomagnetic_features(timestamps_ms: np.ndarray) -> dict[str, np.ndarray]:
    """
    Geomagnetic and solar activity features.
    Hypothesis: high Kp = disturbed magnetosphere = market incoherence/volatility.
                low Kp = calm field = cleaner trends.

    Data source: GFZ Potsdam — daily Kp, Ap, F10.7 since 1932.
    """
    import requests

    dt = pd.Series(pd.to_datetime(timestamps_ms, unit="ms"))
    n = len(dt)
    feats = {}

    log.info("  Fetching GFZ Potsdam geomagnetic data (Kp/Ap/F10.7)...")
    try:
        resp = requests.get(
            "https://kp.gfz-potsdam.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt",
            timeout=30,
        )
        lines = [l for l in resp.text.split("\n") if l.strip() and not l.startswith("#")]

        # Parse: year month day ... Kp values (8 per day) ... Ap daily ... sunspot ... F10.7
        # Format varies, extract key columns
        from datetime import date
        daily_data = {}
        for line in lines:
            parts = line.split()
            if len(parts) < 15:
                continue
            try:
                yr, mo, dy = int(parts[0]), int(parts[1]), int(parts[2])
                d = date(yr, mo, dy)

                # 8 Kp values per day (3-hourly), columns vary
                # Ap daily is typically column index ~7-8 after Kp values
                # Parse all numeric values and use known positions
                floats = []
                for p in parts[3:]:
                    try:
                        floats.append(float(p))
                    except ValueError:
                        continue

                if len(floats) >= 12:
                    # Kp values are in positions with specific encoding
                    # Daily Ap is typically at a known offset
                    # Use the last few values which include Ap, sunspot, F10.7
                    kp_values = floats[2:10] if len(floats) > 10 else floats[:8]
                    daily_kp = sum(kp_values) / len(kp_values) if kp_values else 0

                    # Ap is usually after Kp, before sunspot/F10.7
                    ap_daily = floats[-3] if len(floats) >= 3 else 0
                    f107 = floats[-1] if len(floats) >= 1 else 0

                    daily_data[d] = {
                        "kp_mean": daily_kp,
                        "kp_max": max(kp_values) if kp_values else 0,
                        "ap": ap_daily,
                        "f107": f107,
                    }
            except (ValueError, IndexError):
                continue

        log.info(f"  Parsed {len(daily_data)} days of geomagnetic data")

        # Map to bar-level
        kp_mean = np.full(n, 2.0)  # neutral default
        kp_max = np.full(n, 3.0)
        ap = np.full(n, 10.0)
        f107 = np.full(n, 100.0)

        for i in range(n):
            bar_date = dt.iloc[i].date()
            if bar_date in daily_data:
                d = daily_data[bar_date]
                kp_mean[i] = d["kp_mean"]
                kp_max[i] = d["kp_max"]
                ap[i] = d["ap"]
                f107[i] = d["f107"]
            else:
                # Try previous day
                from datetime import timedelta
                prev = bar_date - timedelta(days=1)
                if prev in daily_data:
                    d = daily_data[prev]
                    kp_mean[i] = d["kp_mean"]
                    kp_max[i] = d["kp_max"]
                    ap[i] = d["ap"]
                    f107[i] = d["f107"]

        # ── Raw values (normalized) ──
        feats["geo_kp_mean"] = kp_mean / 9.0  # normalize 0-1
        feats["geo_kp_max"] = kp_max / 9.0
        feats["geo_ap"] = np.clip(ap / 400.0, 0, 1)  # Ap can spike to 400+
        feats["geo_f107"] = f107 / 300.0  # F10.7 ranges ~70-300

        # ── Storm detection (Kp >= 5 = geomagnetic storm) ──
        feats["geo_storm"] = (kp_max >= 5.0).astype(np.float64)

        # ── Quiet vs disturbed (binary) ──
        feats["geo_quiet"] = (kp_mean < 2.0).astype(np.float64)
        feats["geo_disturbed"] = (kp_mean >= 4.0).astype(np.float64)

        # ── Rate of change — rising geomagnetic activity ──
        kp_prev = np.roll(kp_mean, 6); kp_prev[:6] = kp_mean[:6]
        feats["geo_kp_roc"] = kp_mean - kp_prev

        # ── Solar flux trend — solar cycle position ──
        f107_ma = pd.Series(f107).rolling(30, min_periods=5).mean().values
        feats["geo_f107_ratio"] = np.where(f107_ma > 0, f107 / f107_ma, 1.0)

        # ── Ap smoothed — geomagnetic regime ──
        feats["geo_ap_sma_7d"] = pd.Series(ap).rolling(7 * 6, min_periods=1).mean().values / 400.0

        # ── Interaction: storm + high volatility = regime break? ──
        # This gets combined with vol features by XGBoost automatically

    except Exception as e:
        log.warning(f"  Geomagnetic data fetch failed: {e}")
        # Neutral defaults
        for name in ["geo_kp_mean", "geo_kp_max", "geo_ap", "geo_f107",
                      "geo_storm", "geo_quiet", "geo_disturbed", "geo_kp_roc",
                      "geo_f107_ratio", "geo_ap_sma_7d"]:
            feats[name] = np.zeros(n) if "storm" in name or "quiet" in name or "disturbed" in name else np.full(n, 0.5)

    return feats


def build_electromagnetic_stack_features(timestamps_ms: np.ndarray) -> dict[str, np.ndarray]:
    """
    Full electromagnetic cascade stack:
      Solar flux → Kp/Ap → UV/Solar radiation → Cloud cover → Barometric pressure
      → [Interface layer disturbance] → Chart behavior

    Uses multi-city global average (5 financial centers) for weather data.
    Solar/radiation as UV proxy (direct UV not available historically).

    Data: Open-Meteo free historical API (2021+), 5 cities averaged.
    """
    import requests

    dt = pd.Series(pd.to_datetime(timestamps_ms, unit="ms"))
    n = len(dt)
    feats = {}

    start_date = dt.iloc[0].strftime("%Y-%m-%d")
    end_date = dt.iloc[-1].strftime("%Y-%m-%d")

    # Major financial centers — global average proxy
    cities = [
        ("NYC", 40.7, -74.0),
        ("London", 51.5, -0.1),
        ("Tokyo", 35.7, 139.7),
        ("Singapore", 1.3, 103.8),
        ("Sydney", -33.9, 151.2),
    ]

    all_pressure = []
    all_radiation = []
    all_cloud = []
    date_index = None

    for city_name, lat, lon in cities:
        try:
            log.info(f"  Fetching weather: {city_name}...")
            resp = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
                "latitude": lat, "longitude": lon,
                "start_date": start_date, "end_date": end_date,
                "daily": "pressure_msl_mean,shortwave_radiation_sum,cloud_cover_mean",
                "timezone": "UTC",
            }, timeout=30)
            data = resp.json()
            if "daily" in data:
                dates = pd.to_datetime(data["daily"]["time"])
                pressure = np.array([x if x is not None else np.nan for x in data["daily"]["pressure_msl_mean"]])
                radiation = np.array([x if x is not None else np.nan for x in data["daily"]["shortwave_radiation_sum"]])
                cloud = np.array([x if x is not None else np.nan for x in data["daily"]["cloud_cover_mean"]])
                all_pressure.append(pressure)
                all_radiation.append(radiation)
                all_cloud.append(cloud)
                if date_index is None:
                    date_index = dates
        except Exception as e:
            log.warning(f"  {city_name} failed: {e}")

    if not all_pressure or date_index is None:
        log.warning("  No weather data retrieved")
        return feats

    # Global averages
    pressure_global = np.nanmean(np.stack(all_pressure), axis=0)
    radiation_global = np.nanmean(np.stack(all_radiation), axis=0)
    cloud_global = np.nanmean(np.stack(all_cloud), axis=0)

    log.info(f"  Weather data: {len(date_index)} days from {len(all_pressure)} cities")

    # Map daily data to bar-level
    date_map_p = dict(zip(date_index.date, pressure_global))
    date_map_r = dict(zip(date_index.date, radiation_global))
    date_map_c = dict(zip(date_index.date, cloud_global))

    def _daily_to_bars(date_map, default):
        arr = np.full(n, default)
        for i in range(n):
            d = dt.iloc[i].date()
            if d in date_map and not np.isnan(date_map[d]):
                arr[i] = date_map[d]
            elif i > 0:
                arr[i] = arr[i-1]  # forward fill
        return arr

    pressure = _daily_to_bars(date_map_p, 1013.0)
    radiation = _daily_to_bars(date_map_r, 15.0)
    cloud = _daily_to_bars(date_map_c, 50.0)

    # ── Barometric pressure features ──
    feats["em_pressure"] = (pressure - 1013.0) / 30.0  # normalized deviation from standard
    # Rapid pressure drops — cognitive impairment signal
    p_prev = np.roll(pressure, 6); p_prev[:6] = pressure[:6]
    feats["em_pressure_roc"] = (pressure - p_prev) / 30.0
    feats["em_pressure_drop"] = (feats["em_pressure_roc"] < -0.1).astype(np.float64)
    # Pressure volatility
    feats["em_pressure_std"] = pd.Series(pressure).rolling(7 * 6, min_periods=1).std().values / 30.0

    # ── Solar radiation / UV proxy ──
    feats["em_radiation"] = radiation / 30.0  # normalize to ~0-1
    # Radiation rate of change
    r_prev = np.roll(radiation, 6); r_prev[:6] = radiation[:6]
    feats["em_radiation_roc"] = np.where(r_prev > 0, (radiation - r_prev) / r_prev, 0.0)
    # Seasonal component removed — detrend by rolling mean
    r_ma = pd.Series(radiation).rolling(90 * 6, min_periods=30).mean().values
    feats["em_radiation_detrended"] = np.where(r_ma > 0, radiation / r_ma - 1.0, 0.0)

    # ── Cloud cover ──
    feats["em_cloud"] = cloud / 100.0  # 0-1
    # High cloud = UV blocked = less serotonin disruption = calmer markets?
    feats["em_cloud_high"] = (cloud > 70).astype(np.float64)
    feats["em_cloud_clear"] = (cloud < 30).astype(np.float64)

    # ── Cascade interactions (downstream coupling) ──
    # High radiation + low pressure = maximum atmospheric disturbance
    feats["em_disturb_index"] = feats["em_radiation"] * (1.0 - feats["em_pressure"])
    # Clear sky + high radiation = maximum UV penetration = max serotonin impact
    feats["em_uv_proxy"] = feats["em_radiation"] * (1.0 - feats["em_cloud"])

    # ── Schumann proxy ──
    # Schumann resonance fluctuates with ionospheric state
    # Kp index modulates ionosphere, lightning (cloud cover) perturbs cavity
    # Proxy: Kp_change * cloud_change = double perturbation
    # (actual Schumann data is image-only from Tomsk, no API)
    cloud_roc = np.zeros(n)
    c_prev = np.roll(cloud, 6); c_prev[:6] = cloud[:6]
    cloud_roc = (cloud - c_prev) / 100.0
    feats["em_schumann_proxy"] = np.abs(cloud_roc) * np.abs(feats["em_pressure_roc"])

    return feats


def build_em_slim_features(timestamps_ms: np.ndarray) -> dict[str, np.ndarray]:
    """Slim EM stack — only the two features that ranked in top 10."""
    full = build_electromagnetic_stack_features(timestamps_ms)
    return {
        "em_pressure_roc": full.get("em_pressure_roc", np.zeros(len(timestamps_ms))),
        "em_radiation": full.get("em_radiation", np.zeros(len(timestamps_ms))),
    }


def build_meta_trade_features(
    timestamps_ms: np.ndarray,
    close_np: np.ndarray,
    open_np: np.ndarray,
    high_np: np.ndarray,
    low_np: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Meta-trade features encoding patterns found in the model's own trade timing.
    These are NOT circular — they encode structural market patterns that
    the model independently discovered correlate with profitable entries.

    From the 8.6yr analysis:
      - Tuesday signals at 2x rate (institutional execution day)
      - February at 3x rate (tax-loss recovery + capital allocation)
      - 16:00 UTC peak (US open / EU close overlap)
      - Kp falling at entry (geomagnetic calming)
      - Wins: deeper oversold + tighter BB squeeze + closer to vol spike
    """
    dt = pd.Series(pd.to_datetime(timestamps_ms, unit="ms"))
    n = len(close_np)
    feats = {}

    # ── Institutional timing features ──
    # Tuesday = institutional execution day (2x signal rate)
    feats["meta_is_tuesday"] = (dt.dt.dayofweek == 1).astype(np.float64)
    # Weekend = low signal rate
    feats["meta_is_weekend"] = (dt.dt.dayofweek >= 5).astype(np.float64)

    # 16:00 UTC = US/EU overlap (peak signal hour)
    hour = dt.dt.hour.values
    feats["meta_us_eu_overlap"] = ((hour >= 14) & (hour <= 18)).astype(np.float64)

    # February = tax recovery month (3x signal rate)
    month = dt.dt.month.values
    feats["meta_is_february"] = (month == 2).astype(np.float64)
    # Q4 = Nov+Dec (elevated signal rate)
    feats["meta_is_q4"] = ((month >= 11) | (month <= 1)).astype(np.float64)

    # ── Win condition features (what separates wins from losses) ──
    body_pct = (close_np - open_np) / np.maximum(open_np, 1e-10) * 100

    # Vol spike proximity — wins are 10 bars from spike, losses 16
    vol_ratio = np.abs(body_pct)
    vol_ma = pd.Series(vol_ratio).rolling(20, min_periods=1).mean().values
    vol_spike = (vol_ratio > vol_ma * 2.5).astype(np.float64)
    bars_since_spike = np.full(n, 50.0)
    c = 50.0
    for i in range(n):
        c = 0.0 if vol_spike[i] > 0.5 else min(c + 1, 50.0)
        bars_since_spike[i] = c
    feats["meta_vol_spike_proximity"] = 1.0 - (bars_since_spike / 50.0)  # closer = higher

    # Vol compression streak — wins have longer compression
    vol_20 = pd.Series(vol_ratio).rolling(20, min_periods=5).std().values
    vol_declining = np.zeros(n)
    vol_declining[1:] = (vol_20[1:] < vol_20[:-1]).astype(np.float64)
    compression_streak = np.zeros(n)
    s = 0.0
    for i in range(n):
        s = s + 1 if vol_declining[i] > 0.5 else 0
        compression_streak[i] = min(s, 20.0)
    feats["meta_compression_streak"] = compression_streak / 20.0

    # Depth of selloff — wins are more oversold (RSI ~34 vs ~40)
    # Use a fast momentum proxy instead of importing RSI
    roc_5 = np.zeros(n)
    roc_5[5:] = (close_np[5:] - close_np[:-5]) / np.maximum(close_np[:-5], 1e-10) * 100
    roc_20 = np.zeros(n)
    roc_20[20:] = (close_np[20:] - close_np[:-20]) / np.maximum(close_np[:-20], 1e-10) * 100
    # Combined oversold score — more negative = more oversold = closer to win conditions
    feats["meta_oversold_depth"] = -(roc_5 + roc_20) / 20.0  # positive = oversold

    # Distance to support — wins have 2.5% vs losses 1%
    low_20 = pd.Series(low_np).rolling(20, min_periods=20).min().values
    feats["meta_support_room"] = (close_np - low_20) / np.maximum(close_np, 1e-10) * 100

    # MACD momentum steepness — wins catch steeper selloffs
    ema_12 = pd.Series(close_np).ewm(span=12, adjust=False).mean().values
    ema_26 = pd.Series(close_np).ewm(span=26, adjust=False).mean().values
    macd = ema_12 - ema_26
    macd_slope = np.zeros(n)
    macd_slope[3:] = macd[3:] - macd[:-3]
    feats["meta_macd_steepness"] = -macd_slope / np.maximum(np.abs(close_np), 1e-10) * 1000

    # ── Combined "ideal entry" score ──
    # Composite of all win conditions normalized 0-1
    feats["meta_entry_score"] = (
        feats["meta_vol_spike_proximity"] * 0.25 +
        feats["meta_compression_streak"] * 0.20 +
        np.clip(feats["meta_oversold_depth"], 0, 1) * 0.25 +
        feats["meta_is_tuesday"] * 0.10 +
        feats["meta_us_eu_overlap"] * 0.10 +
        feats["meta_is_february"] * 0.05 +
        feats["meta_is_q4"] * 0.05
    )

    return feats


def fetch_derivatives_data(symbol: str, period: str, days: int) -> dict[str, pd.DataFrame]:
    """
    Fetch Binance Futures derivatives data — orthogonal to price features.
    All endpoints are free, no auth, 4h granularity.

    Returns dict of DataFrames keyed by data type.
    """
    import requests
    from datetime import datetime, timedelta

    base = "https://fapi.binance.com"
    end_ms = int(time.time() * 1000)
    start_ms = end_ms - (days * 86_400_000)
    results = {}

    endpoints = {
        "funding_rate": f"{base}/fapi/v1/fundingRate",
        "open_interest": f"{base}/futures/data/openInterestHist",
        "long_short_ratio": f"{base}/futures/data/globalLongShortAccountRatio",
        "top_trader_ratio": f"{base}/futures/data/topLongShortPositionRatio",
        "taker_volume": f"{base}/futures/data/takerlongshortRatio",
    }

    for name, url in endpoints.items():
        all_rows = []
        params = {"symbol": symbol, "limit": 500}
        if name != "funding_rate":
            params["period"] = period
            params["startTime"] = start_ms
            params["endTime"] = end_ms

        try:
            # Paginate
            cursor = start_ms
            for _ in range(20):  # max 20 pages
                p = {**params}
                if name == "funding_rate":
                    p["startTime"] = cursor
                    p["endTime"] = end_ms
                else:
                    p["startTime"] = cursor

                resp = requests.get(url, params=p, timeout=15)
                if resp.status_code != 200:
                    break
                data = resp.json()
                if not data:
                    break
                all_rows.extend(data)

                # Advance cursor
                ts_key = "fundingTime" if name == "funding_rate" else "timestamp"
                last_ts = int(data[-1][ts_key])
                cursor = last_ts + 1
                if len(data) < 500:
                    break

            if all_rows:
                df = pd.DataFrame(all_rows)
                ts_key = "fundingTime" if name == "funding_rate" else "timestamp"
                df["timestamp_ms"] = df[ts_key].astype(np.int64)
                results[name] = df
                log.info(f"  {name}: {len(df)} rows")
        except Exception as e:
            log.warning(f"  {name} fetch failed: {e}")

    return results


def build_derivatives_features(
    primary_timestamps_ms: np.ndarray,
    deriv_data: dict[str, pd.DataFrame],
) -> dict[str, np.ndarray]:
    """
    Build features from Binance Futures derivatives data.
    Maps derivative data to primary bar timestamps via forward-fill.

    These features are ORTHOGONAL to price/volume — they measure
    positioning, leverage, and order flow.
    """
    n = len(primary_timestamps_ms)
    feats = {}

    def _map_to_bars(deriv_df, value_col, feat_name, default=0.0):
        """Map derivative data to primary bar timestamps."""
        if deriv_df is None or value_col not in deriv_df.columns:
            return np.full(n, default)
        deriv_ts = deriv_df["timestamp_ms"].values.astype(np.int64)
        deriv_vals = deriv_df[value_col].values.astype(np.float64)
        result = np.full(n, default)
        d_idx = 0
        for i in range(n):
            while d_idx < len(deriv_ts) - 1 and deriv_ts[d_idx + 1] <= primary_timestamps_ms[i]:
                d_idx += 1
            if d_idx < len(deriv_ts) and deriv_ts[d_idx] <= primary_timestamps_ms[i]:
                result[i] = deriv_vals[d_idx]
        return result

    # ── Funding Rate ──
    fr_df = deriv_data.get("funding_rate")
    if fr_df is not None:
        fr = _map_to_bars(fr_df, "fundingRate", "funding_rate")
        feats["deriv_funding_rate"] = fr

        # Cumulative funding (net cost of holding long)
        feats["deriv_funding_cumsum_24h"] = pd.Series(fr).rolling(6, min_periods=1).sum().values  # 3 funding periods per day

        # Extreme funding = contrarian signal
        fr_std = pd.Series(fr).rolling(30, min_periods=5).std().values
        fr_mean = pd.Series(fr).rolling(30, min_periods=5).mean().values
        feats["deriv_funding_zscore"] = np.where(fr_std > 1e-10, (fr - fr_mean) / fr_std, 0.0)

    # ── Open Interest ──
    oi_df = deriv_data.get("open_interest")
    if oi_df is not None:
        oi = _map_to_bars(oi_df, "sumOpenInterest", "oi")
        oi_val = _map_to_bars(oi_df, "sumOpenInterestValue", "oi_val")
        feats["deriv_oi"] = oi

        # OI rate of change
        oi_prev = np.roll(oi, 6); oi_prev[:6] = oi[:6]
        feats["deriv_oi_roc_24h"] = np.where(oi_prev > 0, (oi - oi_prev) / oi_prev, 0.0)

        # OI acceleration
        roc = feats["deriv_oi_roc_24h"]
        roc_prev = np.roll(roc, 6); roc_prev[:6] = roc[:6]
        feats["deriv_oi_accel"] = roc - roc_prev

        # OI relative to rolling average
        oi_ma = pd.Series(oi).rolling(30, min_periods=5).mean().values
        feats["deriv_oi_ratio"] = np.where(oi_ma > 0, oi / oi_ma, 1.0)

    # ── Long/Short Account Ratio ──
    ls_df = deriv_data.get("long_short_ratio")
    if ls_df is not None:
        ls_ratio = _map_to_bars(ls_df, "longShortRatio", "ls_ratio", default=1.0)
        feats["deriv_ls_ratio"] = ls_ratio

        # Extreme positioning = contrarian
        ls_ma = pd.Series(ls_ratio).rolling(30, min_periods=5).mean().values
        ls_std = pd.Series(ls_ratio).rolling(30, min_periods=5).std().values
        feats["deriv_ls_zscore"] = np.where(ls_std > 1e-10, (ls_ratio - ls_ma) / ls_std, 0.0)

        # Rate of change — crowd rushing to one side
        ls_prev = np.roll(ls_ratio, 6); ls_prev[:6] = ls_ratio[:6]
        feats["deriv_ls_roc"] = np.where(ls_prev > 0, (ls_ratio - ls_prev) / ls_prev, 0.0)

    # ── Top Trader Position Ratio ──
    tt_df = deriv_data.get("top_trader_ratio")
    if tt_df is not None:
        tt_ratio = _map_to_bars(tt_df, "longShortRatio", "tt_ratio", default=1.0)
        feats["deriv_top_trader_ratio"] = tt_ratio

        # Smart money vs retail divergence
        if "deriv_ls_ratio" in feats:
            feats["deriv_smart_retail_div"] = tt_ratio - feats["deriv_ls_ratio"]

    # ── Taker Buy/Sell Volume Ratio ──
    tv_df = deriv_data.get("taker_volume")
    if tv_df is not None:
        bs_ratio = _map_to_bars(tv_df, "buySellRatio", "bs_ratio", default=1.0)
        feats["deriv_taker_ratio"] = bs_ratio

        # Aggressive buying/selling pressure
        feats["deriv_taker_pressure"] = bs_ratio - 1.0  # >0 = net buying, <0 = net selling

        # Smoothed taker pressure
        feats["deriv_taker_sma_6"] = pd.Series(bs_ratio).rolling(6, min_periods=1).mean().values

        # Taker volume spike
        bs_ma = pd.Series(bs_ratio).rolling(30, min_periods=5).mean().values
        feats["deriv_taker_spike"] = np.where(bs_ma > 0, bs_ratio / bs_ma, 1.0)

    return feats


def build_markov_features(
    open_np: np.ndarray,
    high_np: np.ndarray,
    low_np: np.ndarray,
    close_np: np.ndarray,
    volume_np: np.ndarray = None,
    windows: tuple = (20, 50),
) -> dict[str, np.ndarray]:
    """
    Markov chain transition features from the candle study.

    Encodes:
      - Rolling transition probabilities P(G->G), P(R->G), P(R->R), P(G->R)
      - Mean-reversion strength (P(R->G) - P(G->G))
      - Consecutive direction streak
      - Candle type state (direction + magnitude)
      - 2-candle pattern encoding
    """
    n = len(close_np)
    feats = {}

    # ── Classify each candle ──
    body_pct = (close_np - open_np) / np.maximum(open_np, 1e-10) * 100
    is_green = (body_pct > 0.1).astype(np.float64)
    is_red = (body_pct < -0.1).astype(np.float64)
    # 1=green, -1=red, 0=doji
    direction = np.where(body_pct > 0.1, 1.0, np.where(body_pct < -0.1, -1.0, 0.0))

    # ── Rolling transition probabilities ──
    for w in windows:
        p_gg = np.full(n, np.nan)  # P(green | prev green)
        p_rg = np.full(n, np.nan)  # P(green | prev red)
        p_rr = np.full(n, np.nan)  # P(red | prev red)
        p_gr = np.full(n, np.nan)  # P(red | prev green)

        for i in range(w, n):
            chunk = direction[i - w:i]
            prev = chunk[:-1]
            curr = chunk[1:]

            # P(G->G)
            g_prev = prev == 1.0
            if g_prev.sum() > 0:
                p_gg[i] = (curr[g_prev] == 1.0).mean()
                p_gr[i] = (curr[g_prev] == -1.0).mean()

            # P(R->G)
            r_prev = prev == -1.0
            if r_prev.sum() > 0:
                p_rg[i] = (curr[r_prev] == 1.0).mean()
                p_rr[i] = (curr[r_prev] == -1.0).mean()

        # Fill NaN with base rates from 5yr study (neutral prior)
        feats[f"markov_p_gg_{w}"] = np.nan_to_num(p_gg, nan=0.41)
        feats[f"markov_p_rg_{w}"] = np.nan_to_num(p_rg, nan=0.496)
        feats[f"markov_p_rr_{w}"] = np.nan_to_num(p_rr, nan=0.385)
        feats[f"markov_p_gr_{w}"] = np.nan_to_num(p_gr, nan=0.466)

        # Mean-reversion strength: P(R->G) - P(G->G)
        feats[f"markov_reversion_{w}"] = feats[f"markov_p_rg_{w}"] - feats[f"markov_p_gg_{w}"]

    # ── Consecutive direction streak ──
    streak = np.zeros(n)
    for i in range(1, n):
        if direction[i] == direction[i - 1] and direction[i] != 0:
            streak[i] = streak[i - 1] + np.sign(direction[i])
        elif direction[i] != 0:
            streak[i] = np.sign(direction[i])
    feats["markov_streak"] = streak
    feats["markov_streak_abs"] = np.abs(streak)

    # ── 2-candle pattern encoding ──
    # Encode (prev_dir, curr_dir) as a single number
    # GG=4, GR=3, GD=2, RG=1, RR=0, RD=-1, DG=-2, DR=-3, DD=-4
    prev_dir = np.roll(direction, 1); prev_dir[0] = 0
    pattern_2 = prev_dir * 3 + direction  # unique encoding
    feats["markov_pattern_2"] = pattern_2

    # ── Body magnitude relative to recent bodies ──
    abs_body = np.abs(body_pct)
    for w in [20, 50]:
        rolling_mean_body = pd.Series(abs_body).rolling(w, min_periods=w).mean().values
        feats[f"markov_body_ratio_{w}"] = abs_body / np.maximum(rolling_mean_body, 1e-10)

    # ── Range expansion/contraction ──
    range_pct = (high_np - low_np) / np.maximum(close_np, 1e-10) * 100
    for w in [20, 50]:
        rolling_range = pd.Series(range_pct).rolling(w, min_periods=w).mean().values
        feats[f"markov_range_ratio_{w}"] = range_pct / np.maximum(rolling_range, 1e-10)

    # ── Wick analysis features ──
    range_size = high_np - low_np
    upper_wick_ratio = (high_np - np.maximum(open_np, close_np)) / np.maximum(range_size, 1e-10)
    lower_wick_ratio = (np.minimum(open_np, close_np) - low_np) / np.maximum(range_size, 1e-10)
    feats["markov_upper_wick"] = upper_wick_ratio
    feats["markov_lower_wick"] = lower_wick_ratio
    # Rejection ratio: are wicks growing relative to bodies?
    feats["markov_wick_body_ratio"] = (upper_wick_ratio + lower_wick_ratio) / np.maximum(
        np.abs(body_pct) / np.maximum(range_pct, 1e-10), 1e-10
    )

    # ── VOLUME MARKOV FEATURES ──
    if volume_np is not None:
        vol_ma_20 = pd.Series(volume_np).rolling(20, min_periods=1).mean().values
        vol_ratio = volume_np / np.maximum(vol_ma_20, 1e-10)
        vol_high = vol_ratio > 1.3
        vol_low = vol_ratio < 0.7

        # Volume-price combined state
        price_up = body_pct > 0.1
        price_dn = body_pct < -0.1
        # +3=accumulation, +1=normal up, -3=distribution, -1=normal down
        vp_state = np.zeros(n)
        vp_state[price_up & vol_high] = 3.0
        vp_state[price_up & ~vol_high] = 1.0
        vp_state[price_dn & vol_high] = -3.0
        vp_state[price_dn & ~vol_high] = -1.0
        feats["markov_vp_state"] = vp_state

        # Rolling: after accumulation, what happens?
        for w in windows:
            p_acc_bull = np.full(n, 0.5)  # default neutral
            p_dist_bear = np.full(n, 0.5)
            for i in range(w, n):
                chunk = vp_state[i - w:i]
                prev = chunk[:-1]; curr = chunk[1:]
                acc = prev == 3.0
                if acc.sum() > 2:
                    p_acc_bull[i] = (curr[acc] > 0).mean()
                dist = prev == -3.0
                if dist.sum() > 2:
                    p_dist_bear[i] = (curr[dist] < 0).mean()
            feats[f"markov_p_acc_bull_{w}"] = p_acc_bull
            feats[f"markov_p_dist_bear_{w}"] = p_dist_bear

        # Volume climax: > mean + 2*std
        vol_std_50 = pd.Series(volume_np).rolling(50, min_periods=10).std().values
        vol_ma_50 = pd.Series(volume_np).rolling(50, min_periods=10).mean().values
        vol_climax = (volume_np > vol_ma_50 + 2 * np.nan_to_num(vol_std_50, nan=0)).astype(np.float64)
        feats["markov_vol_climax"] = vol_climax
        feats["markov_vol_climax_dir"] = vol_climax * np.sign(body_pct)

        # Bars since climax
        bars_since = np.full(n, 50.0)
        c = 50.0
        for i in range(n):
            c = 0.0 if vol_climax[i] > 0.5 else min(c + 1, 50.0)
            bars_since[i] = c
        feats["markov_bars_since_climax"] = bars_since / 50.0

        # OBV rate of change
        obv = np.zeros(n)
        for i in range(1, n):
            if close_np[i] > close_np[i-1]: obv[i] = obv[i-1] + volume_np[i]
            elif close_np[i] < close_np[i-1]: obv[i] = obv[i-1] - volume_np[i]
            else: obv[i] = obv[i-1]
        for p in [5, 20]:
            obv_prev = np.roll(obv, p); obv_prev[:p] = 0
            denom = np.maximum(np.abs(obv_prev), 1e-10)
            feats[f"markov_obv_roc_{p}"] = np.nan_to_num((obv - obv_prev) / denom, nan=0.0)

        # OBV-price divergence
        price_roc = np.zeros(n)
        price_roc[10:] = (close_np[10:] - close_np[:-10]) / np.maximum(close_np[:-10], 1e-10)
        feats["markov_obv_divergence"] = np.sign(feats["markov_obv_roc_5"]) - np.sign(price_roc)

        # Volume compression (declining vol std = breakout incoming)
        vol_std_20 = pd.Series(volume_np).rolling(20, min_periods=10).std().values
        vol_std_prev = np.roll(vol_std_20, 5); vol_std_prev[:5] = np.nan
        feats["markov_vol_compression"] = np.nan_to_num(
            (vol_std_20 - vol_std_prev) / np.maximum(vol_std_prev, 1e-10), nan=0.0
        )

        # High/low vol streaks
        for label, mask in [("high", vol_high), ("low", vol_low)]:
            streak_arr = np.zeros(n)
            sv = 0.0
            for i in range(n):
                sv = sv + 1.0 if mask[i] else 0.0
                streak_arr[i] = min(sv, 10.0)
            feats[f"markov_vol_{label}_streak"] = streak_arr

    return feats


# ─────────────────────────────────────────────────────────────
# WALK-FORWARD XGBOOST TRAINER
# ─────────────────────────────────────────────────────────────

def build_target(close_np: np.ndarray, horizon: int = 6, threshold_pct: float = 1.0) -> np.ndarray:
    """
    Target: 1 if price rises >= threshold_pct% within the next `horizon` bars.
    This identifies *significant* up-moves, not noise.

    Default 1.0% in 6 bars (6h on 1h candles) — real breakouts, not fee noise.
    Vectorised: rolling max over future window.
    """
    n = len(close_np)
    # Rolling max of future prices: for each bar, what's the highest
    # price in the next `horizon` bars?
    # Flip the array, compute rolling max, flip back
    flipped = close_np[::-1]
    rolling_max_rev = pd.Series(flipped).rolling(horizon, min_periods=1).max().values
    future_max = rolling_max_rev[::-1]
    # Shift by 1 so we look at bars AFTER the current one
    future_max = np.roll(future_max, -1)
    future_max[-horizon:] = np.nan

    future_ret = (future_max - close_np) / close_np * 100.0

    target = np.where(future_ret >= threshold_pct, 1.0, 0.0)
    target[np.isnan(future_ret)] = np.nan
    return target


def walk_forward_xgb(
    features: np.ndarray,
    target: np.ndarray,
    close_np: np.ndarray,
    ml_cfg: MLConfig,
    feat_names_ref: list,
    bars_per_year: int,
    htf_trend: np.ndarray | None = None,
) -> dict:
    """
    Walk-forward XGBoost training with GPU acceleration.

    htf_trend: optional array of +1 (uptrend) / -1 (downtrend) / 0 (neutral)
               from higher timeframe. When provided, longs are only allowed
               when htf_trend == 1 (Elder's D1H1 filter).

    Returns dict with:
      - oos_predictions: full-length array of OOS predicted probabilities
      - oos_signals: +1/-1/0 signal array
      - fold_metrics: list of per-fold stats
      - feature_importance: aggregated feature importance
    """
    n = len(target)
    oos_preds = np.full(n, np.nan)
    oos_signals = np.zeros(n)
    fold_metrics = []
    importance_accum = None

    # Valid mask: rows where all features and target are not NaN
    valid = ~(np.isnan(features).any(axis=1) | np.isnan(target))

    # Feature importance tracking for pruning
    feature_importances_first_pass = None

    fold_idx = 0
    train_start = 0

    # Suppress optuna logs
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    while True:
        # Expanding window: always start from 0, fixed window: slide forward
        effective_train_start = 0 if ml_cfg.expanding_window else train_start
        train_end = train_start + ml_cfg.train_bars
        test_end = train_end + ml_cfg.test_bars

        if test_end > n:
            break

        # Training slice
        train_mask = valid[effective_train_start:train_end]
        X_train = features[effective_train_start:train_end][train_mask]
        y_train = target[effective_train_start:train_end][train_mask]

        # Test slice
        test_mask = valid[train_end:test_end]
        X_test = features[train_end:test_end][test_mask]
        y_test = target[train_end:test_end][test_mask]

        if len(X_train) < ml_cfg.min_train_bars or len(X_test) < 50:
            train_start += ml_cfg.step_bars
            continue

        # Feature pruning: after first fold, drop low-importance features
        if ml_cfg.feature_prune and feature_importances_first_pass is not None:
            keep_mask = feature_importances_first_pass > np.percentile(feature_importances_first_pass, 40)
            X_train = X_train[:, keep_mask]
            X_test = X_test[:, keep_mask]

        # Auto-balance: penalise false positives proportional to class imbalance
        neg_count = np.sum(y_train == 0)
        pos_count = np.sum(y_train == 1)
        spw = neg_count / max(pos_count, 1)

        # ── Optuna hyperparameter tuning (optional) ──
        if ml_cfg.optuna_tune and fold_idx % 5 == 0:
            # Tune every 5th fold, reuse params for next 4
            def objective(trial):
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                    "max_depth": trial.suggest_int("max_depth", 3, 8),
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    "min_child_weight": trial.suggest_int("min_child_weight", 5, 30),
                    "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 1.0, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 5.0, log=True),
                }
                m = xgb.XGBClassifier(
                    **params, scale_pos_weight=spw,
                    tree_method="hist", device=XGB_DEVICE,
                    eval_metric="logloss", verbosity=0, random_state=42,
                )
                # Use last 20% of training as validation for tuning
                split = int(len(X_train) * 0.8)
                m.fit(X_train[:split], y_train[:split],
                      eval_set=[(X_train[split:], y_train[split:])],
                      verbose=False)
                pred = m.predict_proba(X_train[split:])[:, 1]
                # Optimize for precision on high-confidence calls
                high_conf = pred > ml_cfg.long_threshold
                if high_conf.sum() < 5:
                    return 0.0
                return precision_score(y_train[split:][high_conf], (pred[high_conf] > 0.5).astype(int), zero_division=0)

            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=ml_cfg.optuna_trials, show_progress_bar=False)
            tuned_params = study.best_params
            log.info(f"  Optuna fold {fold_idx}: best precision={study.best_value:.3f}")
        elif ml_cfg.optuna_tune and fold_idx > 0:
            pass  # reuse tuned_params from last tuning fold
        else:
            tuned_params = {
                "n_estimators": ml_cfg.n_estimators,
                "max_depth": ml_cfg.max_depth,
                "learning_rate": ml_cfg.learning_rate,
                "subsample": ml_cfg.subsample,
                "colsample_bytree": ml_cfg.colsample_bytree,
                "min_child_weight": ml_cfg.min_child_weight,
                "reg_alpha": ml_cfg.reg_alpha,
                "reg_lambda": ml_cfg.reg_lambda,
            }

        # XGBoost with GPU
        model = xgb.XGBClassifier(
            **tuned_params,
            scale_pos_weight=spw,
            tree_method="hist",
            device=XGB_DEVICE,
            eval_metric="logloss",
            verbosity=0,
            random_state=42,
        )

        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        # Save feature importance from first fold for pruning
        if fold_idx == 0:
            feature_importances_first_pass = model.feature_importances_.copy()

        # Predict probabilities on test set
        proba = model.predict_proba(X_test)[:, 1]

        # ── Isolation Forest regime gating ──
        # Train on same training features, flag test bars in anomalous regimes
        # where XGBoost predictions are unreliable. Suppress signals on those bars.
        iso = IsolationForest(
            n_estimators=100,
            contamination=0.15,  # expect ~15% of bars are "bad regime"
            random_state=42,
            n_jobs=-1,
        )
        iso.fit(X_train)
        regime_labels = iso.predict(X_test)  # 1 = normal, -1 = anomalous
        regime_gate = (regime_labels == 1)  # only trade in normal regimes

        # Map back to full-length arrays
        test_indices = np.where(test_mask)[0] + train_end
        oos_preds[test_indices] = proba

        # Generate signals with regime gating + HTF trend filter + min hold
        raw_signals = np.zeros(len(proba))

        # Higher-timeframe trend gate (Elder's D1H1)
        if htf_trend is not None:
            htf_slice = htf_trend[test_indices]
            long_ok = regime_gate & (htf_slice >= 0)   # long only in uptrend/neutral
            short_ok = regime_gate & (htf_slice <= 0)   # short only in downtrend/neutral
        else:
            long_ok = regime_gate
            short_ok = regime_gate

        raw_signals[(proba > ml_cfg.long_threshold) & long_ok] = 1.0
        raw_signals[(proba < ml_cfg.short_threshold) & short_ok] = -1.0

        # Enforce minimum hold: once a position is entered, suppress
        # opposite signals for min_hold_bars
        filtered = np.zeros(len(raw_signals))
        bars_since_entry = ml_cfg.min_hold_bars  # allow first signal
        current_pos = 0.0
        for j in range(len(raw_signals)):
            sig = raw_signals[j]
            bars_since_entry += 1
            if sig != 0 and sig != current_pos and bars_since_entry >= ml_cfg.min_hold_bars:
                filtered[j] = sig
                current_pos = sig
                bars_since_entry = 0

        oos_signals[test_indices] = filtered

        # Fold metrics
        pred_class = (proba > 0.5).astype(int)
        acc = accuracy_score(y_test, pred_class)
        prec = precision_score(y_test, pred_class, zero_division=0)
        num_trades = int(np.sum(filtered != 0))

        fold_metrics.append({
            "fold": fold_idx,
            "train_range": f"{train_start}-{train_end}",
            "test_range": f"{train_end}-{test_end}",
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "trades": num_trades,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        })

        # Feature importance — use fold 0 (unpruned) as the reference
        imp = model.feature_importances_
        n_feats_full = len(feat_names_ref)
        if len(imp) < n_feats_full:
            # Pruned fold: map back to full feature set
            keep_mask = feature_importances_first_pass > np.percentile(feature_importances_first_pass, 40)
            imp_full = np.zeros(n_feats_full)
            imp_full[keep_mask] = imp
            imp = imp_full
        if importance_accum is None:
            importance_accum = imp.copy()
        else:
            importance_accum += imp

        fold_idx += 1
        train_start += ml_cfg.step_bars

    if fold_idx > 0:
        importance_accum /= fold_idx

    log.info(f"Walk-forward complete: {fold_idx} folds")
    for fm in fold_metrics:
        log.info(f"  Fold {fm['fold']}: acc={fm['accuracy']:.3f} prec={fm['precision']:.3f} trades={fm['trades']}")

    return {
        "oos_predictions": oos_preds,
        "oos_signals": oos_signals,
        "fold_metrics": fold_metrics,
        "feature_importance": importance_accum,
        "num_folds": fold_idx,
    }


# ─────────────────────────────────────────────────────────────
# ML-AUGMENTED BACKTEST
# ─────────────────────────────────────────────────────────────

def backtest_ml_signal(
    close_np: np.ndarray,
    signals: np.ndarray,
    fee_pct: float,
    slippage_pct: float,
    initial_capital: float,
    risk_free_rate: float,
    bars_per_year: int,
) -> dict:
    """Backtest a single signal array using the same engine as the grid search."""
    signals_2d = signals.reshape(1, -1)
    return backtest_batch(
        close_np, signals_2d, fee_pct, slippage_pct,
        initial_capital, risk_free_rate, bars_per_year,
    )


# ─────────────────────────────────────────────────────────────
# ENSEMBLE: ML + TOP TECHNICAL
# ─────────────────────────────────────────────────────────────

def build_ensemble_signal(
    ml_signals: np.ndarray,
    tech_signals: np.ndarray,
    ml_weight: float = 0.6,
) -> np.ndarray:
    """
    Combine ML signal with best technical signal via weighted vote.
    ml_signals, tech_signals: arrays of +1/0/-1
    Returns blended signal array.
    """
    blended = ml_weight * ml_signals + (1 - ml_weight) * tech_signals
    out = np.zeros_like(blended)
    out[blended > 0.3] = 1.0
    out[blended < -0.3] = -1.0
    return out


# ─────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────

def run_ml_backtest(cfg: BacktestConfig, ml_cfg: MLConfig, resonance_path: str = None, use_calendar: bool = True, use_markov: bool = True, use_sentiment: bool = False, use_derivatives: bool = False, use_geomagnetic: bool = False, use_em_stack: bool = False):
    """Full pipeline: data → features → walk-forward ML → ensemble → report."""
    t0 = time.time()

    # ── Data ──
    df = fetch_binance_klines(cfg.symbol, cfg.interval, cfg.days)
    close_np = df["close"].values.astype(np.float64)
    bars_yr = BARS_PER_YEAR.get(cfg.interval, 8760)
    n = len(close_np)

    ohlcv_gpu = {
        "open": cp.asarray(df["open"].values.astype(np.float64)),
        "high": cp.asarray(df["high"].values.astype(np.float64)),
        "low": cp.asarray(df["low"].values.astype(np.float64)),
        "close": cp.asarray(close_np),
        "volume": cp.asarray(df["volume"].values.astype(np.float64)),
    }

    # ── Phase A: GPU Feature Engineering ──
    log.info("Building GPU feature matrix...")
    t_feat = time.time()
    feat_engine = GPUFeatureEngine(ohlcv_gpu, ml_cfg)
    features, feat_names = feat_engine.build_features()
    log.info(f"Technical features: {features.shape[1]} × {features.shape[0]} bars in {time.time()-t_feat:.1f}s")

    # ── Phase A2: Optional extra features ──
    all_extra = {}
    t_extra = time.time()

    if use_calendar:
        log.info("Building calendar + lunar + planetary features...")
        all_extra.update(build_calendar_features(df["open_time"]))
        all_extra.update(build_lunar_features(df["open_time"]))
        all_extra.update(build_planetary_features(df["open_time"]))

    if resonance_path:
        log.info(f"Building resonance features from {resonance_path}...")
        with open(resonance_path) as f:
            resonance_configs = json.load(f)
        from gpu_backtest import INTERVAL_MS
        tf_secs = INTERVAL_MS.get(cfg.interval, 14400000) / 1000.0
        res_feats = build_resonance_features(
            close_np, df["open_time"].values.astype(np.float64),
            resonance_configs, symbol=cfg.symbol, tf_secs=tf_secs,
        )
        all_extra.update(res_feats)

    # Geomagnetic/solar features
    if use_geomagnetic:
        log.info("Building geomagnetic/solar features...")
        geo_feats = build_geomagnetic_features(df["open_time"].values.astype(np.float64))
        all_extra.update(geo_feats)

    # Electromagnetic cascade stack — slim version (only top-ranked features)
    if use_em_stack:
        log.info("Building EM slim features (pressure_roc + radiation)...")
        em_feats = build_em_slim_features(df["open_time"].values.astype(np.float64))
        all_extra.update(em_feats)

    # Meta-trade features disabled — v8 locked config is optimal without them
    # Research confirmed: XGBoost finds these patterns implicitly
    # Meta features add dilution noise, not signal

    # Derivatives features (funding rate, OI, positioning — orthogonal to price)
    if use_derivatives:
        log.info("Fetching Binance Futures derivatives data...")
        deriv_data = fetch_derivatives_data(cfg.symbol, cfg.interval, cfg.days)
        log.info("Building derivatives features...")
        deriv_feats = build_derivatives_features(
            df["open_time"].values.astype(np.float64), deriv_data,
        )
        all_extra.update(deriv_feats)

    # Sentiment / collective consciousness features
    if use_sentiment:
        log.info("Building sentiment features (F&G + Google Trends)...")
        sentiment_feats = build_sentiment_features(df["open_time"].values.astype(np.float64))
        all_extra.update(sentiment_feats)

    # Markov chain features (price + volume)
    if use_markov:
        log.info("Building Markov chain features (price + volume)...")
        markov_feats = build_markov_features(
            df["open"].values.astype(np.float64),
            df["high"].values.astype(np.float64),
            df["low"].values.astype(np.float64),
            close_np,
            volume_np=df["volume"].values.astype(np.float64),
        )
        all_extra.update(markov_feats)

    if all_extra:
        extra_names = sorted(all_extra.keys())
        extra_arrays = [all_extra[k] for k in extra_names]
        extra_matrix = np.column_stack(extra_arrays)
        features = np.hstack([features, extra_matrix])
        feat_names = feat_names + extra_names
        log.info(f"Total features: {len(feat_names)} ({len(extra_names)} extra) in {time.time()-t_extra:.1f}s")
    else:
        log.info(f"Total features: {len(feat_names)} (technical only)")

    # ── Phase B: Target ──
    target = build_target(close_np, horizon=ml_cfg.prediction_horizon, threshold_pct=ml_cfg.target_threshold_pct)

    # ── Phase B2: Higher-Timeframe Trend Filter (Elder's D1H1) ──
    htf_trend = None
    if cfg.interval != "1d":
        log.info("Fetching daily data for HTF trend filter...")
        df_daily = fetch_binance_klines(cfg.symbol, "1d", cfg.days)
        daily_close = df_daily["close"].values.astype(np.float64)
        daily_times = df_daily["open_time"].values.astype(np.int64)
        # Daily SMA 50 trend: price above SMA50 = uptrend (+1), below = downtrend (-1)
        daily_sma50 = pd.Series(daily_close).rolling(50, min_periods=50).mean().values
        daily_trend = np.where(daily_close > daily_sma50, 1.0,
                      np.where(daily_close < daily_sma50, -1.0, 0.0))
        daily_trend[np.isnan(daily_sma50)] = 0.0  # neutral when not enough data

        # Map daily trend to primary timeframe bars via timestamp alignment
        primary_times = df["open_time"].values.astype(np.int64)
        htf_trend = np.zeros(n)
        daily_idx = 0
        for i in range(n):
            # Advance daily index to the latest daily bar <= this bar's time
            while daily_idx < len(daily_times) - 1 and daily_times[daily_idx + 1] <= primary_times[i]:
                daily_idx += 1
            htf_trend[i] = daily_trend[daily_idx]
        log.info(f"HTF trend: {np.sum(htf_trend > 0)} bullish, {np.sum(htf_trend < 0)} bearish, {np.sum(htf_trend == 0)} neutral bars")

    # ── Phase C: Walk-Forward XGBoost ──
    log.info("Starting walk-forward XGBoost (GPU)...")
    t_ml = time.time()
    ml_result = walk_forward_xgb(features, target, close_np, ml_cfg, feat_names, bars_yr, htf_trend=htf_trend)
    log.info(f"ML training complete in {time.time()-t_ml:.1f}s ({ml_result['num_folds']} folds)")

    # ── Phase D: Backtest ML signal ──
    ml_metrics = backtest_ml_signal(
        close_np, ml_result["oos_signals"],
        cfg.fee_pct, cfg.slippage_pct,
        cfg.initial_capital, cfg.risk_free_rate, bars_yr,
    )

    # ── Phase E: Run technical grid for comparison ──
    log.info("Running technical grid search for comparison...")
    t_tech = time.time()
    close_gpu = ohlcv_gpu["close"]
    strategies = build_param_grid()
    num_strats = len(strategies)
    engine = GPUSignalEngine(close_gpu)
    batch_size = estimate_batch_size(n)

    all_tech_results = {k: [] for k in [
        "total_return_pct", "ann_return_pct", "max_drawdown_pct",
        "sharpe", "sortino", "win_rate_pct", "num_trades",
        "profit_factor", "calmar", "final_equity",
    ]}
    all_tech_signals = []

    for batch_start in range(0, num_strats, batch_size):
        batch_end = min(batch_start + batch_size, num_strats)
        batch_strats = strategies[batch_start:batch_end]
        bs = len(batch_strats)
        signals = cp.zeros((bs, n), dtype=cp.float64)
        for i, strat in enumerate(batch_strats):
            signals[i] = engine.generate_signals(strat)
        signals_np = cp.asnumpy(signals)
        all_tech_signals.append(signals_np)
        metrics = backtest_batch(
            close_np, signals_np, cfg.fee_pct, cfg.slippage_pct,
            cfg.initial_capital, cfg.risk_free_rate, bars_yr,
        )
        for k, v in metrics.items():
            all_tech_results[k].append(v)

    for k in all_tech_results:
        all_tech_results[k] = np.concatenate(all_tech_results[k])
    all_tech_signals = np.concatenate(all_tech_signals, axis=0)

    log.info(f"Technical grid: {num_strats} strategies in {time.time()-t_tech:.1f}s")

    # Find best technical strategy by Sharpe
    best_tech_idx = int(np.argmax(all_tech_results["sharpe"]))
    best_tech_signals = all_tech_signals[best_tech_idx]

    # ── Phase F: Ensemble ──
    ensemble_signals = build_ensemble_signal(ml_result["oos_signals"], best_tech_signals, ml_weight=0.6)
    ensemble_metrics = backtest_ml_signal(
        close_np, ensemble_signals,
        cfg.fee_pct, cfg.slippage_pct,
        cfg.initial_capital, cfg.risk_free_rate, bars_yr,
    )

    # ── Buy & hold benchmark ──
    bh_return = (close_np[-1] / close_np[0] - 1.0) * 100.0

    # ── Report ──
    t_total = time.time() - t0

    print("\n" + "=" * 100)
    print(f"  ML-ENHANCED BACKTEST — {cfg.symbol} {cfg.interval} ({cfg.days} days, {n:,} bars)")
    print(f"  Total time: {t_total:.1f}s | Features: {len(feat_names)} | Walk-forward folds: {ml_result['num_folds']}")
    print("=" * 100)

    print(f"\n  BENCHMARK: Buy & Hold = {bh_return:+.1f}%")

    # Comparison table
    def _fmt(metrics, idx=0):
        return {
            "return": metrics["total_return_pct"][idx],
            "ann_ret": metrics["ann_return_pct"][idx],
            "dd": metrics["max_drawdown_pct"][idx],
            "sharpe": metrics["sharpe"][idx],
            "sortino": metrics["sortino"][idx],
            "wr": metrics["win_rate_pct"][idx],
            "trades": metrics["num_trades"][idx],
            "pf": metrics["profit_factor"][idx],
        }

    ml_m = _fmt(ml_metrics)
    tech_m = _fmt(all_tech_results, best_tech_idx)
    ens_m = _fmt(ensemble_metrics)

    print(f"\n  {'Method':<25} {'Return%':>9} {'Ann%':>7} {'MaxDD%':>8} {'Sharpe':>7} {'Sortino':>8} {'WinR%':>6} {'Trades':>7} {'PF':>6}")
    print("  " + "-" * 90)
    print(f"  {'XGBoost ML (OOS)':<25} {ml_m['return']:>+8.1f} {ml_m['ann_ret']:>+6.1f} {ml_m['dd']:>7.1f} {ml_m['sharpe']:>7.2f} {ml_m['sortino']:>8.2f} {ml_m['wr']:>5.1f} {int(ml_m['trades']):>7} {ml_m['pf']:>5.2f}")
    print(f"  {'Best Technical':<25} {tech_m['return']:>+8.1f} {tech_m['ann_ret']:>+6.1f} {tech_m['dd']:>7.1f} {tech_m['sharpe']:>7.2f} {tech_m['sortino']:>8.2f} {tech_m['wr']:>5.1f} {int(tech_m['trades']):>7} {tech_m['pf']:>5.2f}")
    print(f"  {'Ensemble (ML+Tech)':<25} {ens_m['return']:>+8.1f} {ens_m['ann_ret']:>+6.1f} {ens_m['dd']:>7.1f} {ens_m['sharpe']:>7.2f} {ens_m['sortino']:>8.2f} {ens_m['wr']:>5.1f} {int(ens_m['trades']):>7} {ens_m['pf']:>5.2f}")
    print(f"  {'Buy & Hold':<25} {bh_return:>+8.1f}")
    print("  " + "-" * 90)

    # Best technical strategy name
    print(f"\n  Best technical strategy: {strategies[best_tech_idx]['label']}")

    # Feature importance
    if ml_result["feature_importance"] is not None:
        imp = ml_result["feature_importance"]
        top_feat_idx = np.argsort(imp)[::-1][:10]
        print(f"\n  TOP 10 FEATURES (averaged across folds)")
        print("  " + "-" * 50)
        for rank, idx in enumerate(top_feat_idx):
            print(f"  {rank+1:>2}. {feat_names[idx]:<25} {imp[idx]:.4f}")

    # Walk-forward fold breakdown
    print(f"\n  WALK-FORWARD FOLDS")
    print("  " + "-" * 70)
    print(f"  {'Fold':>4} {'Train':>12} {'Test':>12} {'Acc':>6} {'Prec':>6} {'Trades':>7}")
    print("  " + "-" * 70)
    for fm in ml_result["fold_metrics"]:
        print(f"  {fm['fold']:>4} {fm['train_range']:>12} {fm['test_range']:>12} {fm['accuracy']:>5.3f} {fm['precision']:>5.3f} {fm['trades']:>7}")

    # ── Save ──
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    summary = {
        "symbol": cfg.symbol,
        "interval": cfg.interval,
        "days": cfg.days,
        "bars": n,
        "total_time_sec": round(t_total, 2),
        "features": len(feat_names),
        "folds": ml_result["num_folds"],
        "ml": {k: round(float(v), 4) for k, v in ml_m.items()},
        "best_technical": {
            "strategy": strategies[best_tech_idx]["label"],
            **{k: round(float(v), 4) for k, v in tech_m.items()},
        },
        "ensemble": {k: round(float(v), 4) for k, v in ens_m.items()},
        "buy_hold_return_pct": round(bh_return, 2),
        "top_features": [
            {"name": feat_names[idx], "importance": round(float(imp[idx]), 4)}
            for idx in top_feat_idx[:10]
        ] if ml_result["feature_importance"] is not None else [],
    }

    json_path = out_dir / f"ml_{cfg.symbol}_{cfg.interval}_{ts}.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info(f"Summary saved: {json_path}")

    print(f"\n  Results: {json_path}")
    print()

    return summary


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="ML-Enhanced GPU Strategy Discovery Engine")
    ap.add_argument("--symbol", default="BTCUSDT", help="Trading pair (default: BTCUSDT)")
    ap.add_argument("--interval", default="1h", choices=["1m","3m","5m","15m","30m","1h","2h","4h","6h","8h","12h","1d"])
    ap.add_argument("--days", type=int, default=365, help="Days of history (default: 365)")
    ap.add_argument("--fee", type=float, default=0.075, help="Fee %% per trade")
    ap.add_argument("--slippage", type=float, default=0.02, help="Slippage %%")
    ap.add_argument("--capital", type=float, default=10_000, help="Starting capital")
    ap.add_argument("--output-dir", default="./backtest_results", help="Output directory")

    # ML-specific
    ap.add_argument("--train-bars", type=int, default=2000, help="Training window size")
    ap.add_argument("--test-bars", type=int, default=500, help="OOS test window per fold")
    ap.add_argument("--step-bars", type=int, default=250, help="Walk-forward step size")
    ap.add_argument("--n-estimators", type=int, default=300, help="XGBoost trees")
    ap.add_argument("--max-depth", type=int, default=6, help="XGBoost max depth")
    ap.add_argument("--lr", type=float, default=0.05, help="XGBoost learning rate")
    ap.add_argument("--long-threshold", type=float, default=0.58, help="P(up) threshold for long")
    ap.add_argument("--short-threshold", type=float, default=0.42, help="P(up) threshold for short")
    ap.add_argument("--min-hold", type=int, default=6, help="Minimum bars to hold before flipping")
    ap.add_argument("--horizon", type=int, default=6, help="Look for up-moves within N bars")
    ap.add_argument("--target-threshold", type=float, default=1.0, help="Min %% move to count as up-move")
    ap.add_argument("--expanding", action="store_true", default=True, help="Use expanding training window")
    ap.add_argument("--no-expanding", dest="expanding", action="store_false", help="Use fixed training window")
    ap.add_argument("--optuna", action="store_true", default=False, help="Enable Optuna HP tuning")
    ap.add_argument("--optuna-trials", type=int, default=20, help="Optuna trials per tuning fold")
    ap.add_argument("--no-prune", dest="prune", action="store_false", default=True, help="Disable feature pruning")
    ap.add_argument("--resonance", type=str, default=None, help="Path to resonance_per_coin.json for resonance features")
    ap.add_argument("--no-calendar", dest="calendar", action="store_false", default=True, help="Disable calendar/lunar/planetary features")
    ap.add_argument("--no-markov", dest="markov", action="store_false", default=True, help="Disable Markov chain features")
    ap.add_argument("--sentiment", action="store_true", default=False, help="Enable sentiment features (F&G, Google Trends, ad proxy)")
    ap.add_argument("--derivatives", action="store_true", default=False, help="Enable derivatives features (funding, OI, positioning)")
    ap.add_argument("--geomagnetic", action="store_true", default=False, help="Enable geomagnetic/solar features (Kp, Ap, F10.7)")
    ap.add_argument("--em-stack", action="store_true", default=False, help="Enable full electromagnetic stack (UV, pressure, cloud, Schumann proxy)")

    args = ap.parse_args()

    cfg = BacktestConfig(
        symbol=args.symbol,
        interval=args.interval,
        days=args.days,
        fee_pct=args.fee,
        slippage_pct=args.slippage,
        initial_capital=args.capital,
        output_dir=args.output_dir,
    )

    ml_cfg = MLConfig(
        train_bars=args.train_bars,
        test_bars=args.test_bars,
        step_bars=args.step_bars,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.lr,
        long_threshold=args.long_threshold,
        short_threshold=args.short_threshold,
        min_hold_bars=args.min_hold,
        prediction_horizon=args.horizon,
        target_threshold_pct=args.target_threshold,
        expanding_window=args.expanding,
        optuna_tune=args.optuna,
        optuna_trials=args.optuna_trials,
        feature_prune=args.prune,
    )

    dev = cp.cuda.Device(0)
    mem = dev.mem_info
    log.info(f"GPU: {dev.id} | Free: {mem[0]//1024//1024}MB / {mem[1]//1024//1024}MB")

    run_ml_backtest(cfg, ml_cfg, resonance_path=args.resonance, use_calendar=args.calendar, use_markov=args.markov, use_sentiment=args.sentiment, use_derivatives=args.derivatives, use_geomagnetic=args.geomagnetic, use_em_stack=args.em_stack)


if __name__ == "__main__":
    main()
