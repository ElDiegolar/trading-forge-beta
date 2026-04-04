"""
ML Signal Generator — Live Deployment Module
=============================================
Generates high-conviction trading signals using the v6 ML ensemble:
  - 57 GPU-computed features (technical + sequence + ROC)
  - XGBoost with gpu_hist on RTX 3080
  - Isolation Forest regime gating
  - Daily SMA50 trend filter (Elder's D1H1)

Backtested performance (5yr OOS, 4h BTCUSDT):
  ML standalone: +169%, Sharpe 0.80, PF 1.14, 36 trades
  Ensemble:      +451%, Sharpe 1.09, 23.7% max DD

Usage:
  from ml_signal import MLSignalEngine
  engine = MLSignalEngine(symbol="BTCUSDT")
  await engine.initialize()           # fetch history + train model
  signal = engine.generate_signal()   # returns Signal or None
"""
import asyncio
import json
import logging
import math
import pickle
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import cupy as cp
import xgboost as xgb
from sklearn.ensemble import IsolationForest

# Add parent path for gpu_backtest imports
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from gpu_backtest import fetch_binance_klines, gpu_sma, gpu_ema, gpu_rsi, gpu_macd, gpu_bollinger_fast, BARS_PER_YEAR
from models import Signal, Side, SignalMode, Regime

log = logging.getLogger("ml_signal")

# ─────────────────────────────────────────────────────────────
# CONFIG — v6 champion configuration
# ─────────────────────────────────────────────────────────────

@dataclass
class MLSignalConfig:
    # Data
    symbol: str = "BTCUSDT"
    ccxt_symbol: str = "BTC/USDT"
    interval: str = "4h"
    history_days: int = 500        # fetch enough history for training
    retrain_hours: int = 24        # retrain every N hours

    # Training — v8 config (8.6yr backtest: ML Sharpe 0.97, Ensemble Sharpe 1.47)
    train_bars: int = 750          # shorter window adapts faster
    n_estimators: int = 300
    max_depth: int = 6
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: int = 10
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0

    # Signal thresholds — fine-tuned
    long_threshold: float = 0.65   # was 0.70 — less selective, more trades
    short_threshold: float = 0.30
    min_hold_bars: int = 4         # was 3 — hold one bar longer (16h)

    # Target — fine-tuned
    prediction_horizon: int = 3    # bars
    target_threshold_pct: float = 1.5  # was 2.0 — lower bar catches more moves

    # Risk
    sl_pct: float = 3.0           # stop loss %
    tp_pct: float = 6.0           # take profit %
    signal_strength_min: float = 0.65  # minimum model confidence

    # Regime gating
    iso_contamination: float = 0.15

    # Model persistence
    model_dir: str = "./ml_models"


# ─────────────────────────────────────────────────────────────
# FEATURE ENGINE (matches v6 backtest exactly)
# ─────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────
# RESONANCE CONFIGS (from GPU sweep — OOS validated)
# ─────────────────────────────────────────────────────────────

RESONANCE_CONFIGS_FILE = Path(__file__).parent / "resonance_per_coin.json"

def load_resonance_configs() -> dict:
    """Load per-coin resonance params from GPU sweep results."""
    if RESONANCE_CONFIGS_FILE.exists():
        with open(RESONANCE_CONFIGS_FILE) as f:
            return json.load(f)
    return {}


class LiveFeatureEngine:
    """Computes the v6+resonance feature set from OHLCV data."""

    def __init__(self, df: pd.DataFrame, symbol: str = "BTCUSDT"):
        self.df = df
        self.symbol = symbol
        self.o = cp.asarray(df["open"].values.astype(np.float64))
        self.h = cp.asarray(df["high"].values.astype(np.float64))
        self.l = cp.asarray(df["low"].values.astype(np.float64))
        self.c = cp.asarray(df["close"].values.astype(np.float64))
        self.v = cp.asarray(df["volume"].values.astype(np.float64))
        self.n = len(self.c)
        self.resonance_configs = load_resonance_configs()

    def build(self) -> tuple[np.ndarray, list[str]]:
        features = {}

        # Returns
        for p in [5, 10, 20, 50, 100]:
            shifted = self._shift(self.c, p)
            features[f"ret_{p}"] = (self.c - shifted) / cp.maximum(shifted, 1e-10)

        # Log returns
        log_prices = cp.log(cp.maximum(self.c, 1e-10))
        log_ret = cp.concatenate([cp.array([0.0]), cp.diff(log_prices)])
        features["log_ret_1"] = log_ret

        # Volatility
        for w in [10, 20, 50]:
            features[f"volatility_{w}"] = cp.asarray(
                pd.Series(cp.asnumpy(log_ret)).rolling(w, min_periods=w).std().values
            )

        # SMA ratios
        for p in [5, 10, 20, 50, 100]:
            sma = gpu_sma(self.c, p)
            features[f"sma_ratio_{p}"] = self.c / cp.maximum(sma, 1e-10) - 1.0

        # SMA slopes
        for p in [20, 50, 100]:
            sma = gpu_sma(self.c, p)
            features[f"sma_slope_{p}"] = (sma - self._shift(sma, 5)) / cp.maximum(self._shift(sma, 5), 1e-10)

        # EMA cross
        ema_fast = gpu_ema(self.c, 12)
        ema_slow = gpu_ema(self.c, 26)
        features["ema_cross_dist"] = (ema_fast - ema_slow) / cp.maximum(self.c, 1e-10)

        # RSI
        for p in [7, 14, 21]:
            features[f"rsi_{p}"] = gpu_rsi(self.c, p)

        # MACD
        _, _, hist = gpu_macd(self.c, 12, 26, 9)
        features["macd_hist"] = hist
        features["macd_hist_slope"] = hist - self._shift(hist, 3)

        # Bollinger
        sma20 = gpu_sma(self.c, 20)
        std20 = cp.asarray(pd.Series(cp.asnumpy(self.c)).rolling(20, min_periods=20).std().values)
        upper = sma20 + 2.0 * std20
        lower = sma20 - 2.0 * std20
        features["bb_width_20"] = (upper - lower) / cp.maximum(sma20, 1e-10)
        features["bb_pctb_20"] = (self.c - lower) / cp.maximum(upper - lower, 1e-10)

        # ATR
        prev_close = cp.nan_to_num(self._shift(self.c, 1), nan=float(cp.asnumpy(self.c[0])))
        tr = cp.maximum(self.h - self.l, cp.maximum(cp.abs(self.h - prev_close), cp.abs(self.l - prev_close)))
        atr = gpu_sma(tr, 14)
        features["atr_norm_14"] = atr / cp.maximum(self.c, 1e-10)

        # Volume
        vol_sma = gpu_sma(self.v, 20)
        features["volume_ratio"] = self.v / cp.maximum(vol_sma, 1e-10)
        features["volume_trend"] = (vol_sma - self._shift(vol_sma, 10)) / cp.maximum(self._shift(vol_sma, 10), 1e-10)

        # Candle body
        features["candle_body"] = (self.c - self.o) / cp.maximum(self.h - self.l, 1e-10)
        features["upper_wick"] = (self.h - cp.maximum(self.c, self.o)) / cp.maximum(self.h - self.l, 1e-10)

        # ROC (v6 enhanced)
        for p in [1, 3, 5, 10, 20, 60]:
            shifted = self._shift(self.c, p)
            features[f"roc_{p}"] = (self.c - shifted) / cp.maximum(shifted, 1e-10) * 100
        roc5 = features["roc_5"]
        features["roc_accel"] = roc5 - self._shift(roc5, 3)

        # Stochastic
        high_14 = cp.asarray(pd.Series(cp.asnumpy(self.h)).rolling(14, min_periods=14).max().values)
        low_14 = cp.asarray(pd.Series(cp.asnumpy(self.l)).rolling(14, min_periods=14).min().values)
        features["stoch_k"] = (self.c - low_14) / cp.maximum(high_14 - low_14, 1e-10) * 100

        # Drawdown
        high_50 = cp.asarray(pd.Series(cp.asnumpy(self.c)).rolling(50, min_periods=50).max().values)
        features["drawdown_50"] = (self.c - high_50) / cp.maximum(high_50, 1e-10)

        # Sequence features
        green = (self.c > self.o).astype(cp.float64)
        features["consec_green"] = cp.asarray(self._streak(cp.asnumpy(green)))
        features["consec_red"] = cp.asarray(self._streak(1.0 - cp.asnumpy(green)))

        vol20_np = pd.Series(cp.asnumpy(log_ret)).rolling(20, min_periods=20).std().values
        vol_dec = np.zeros(len(vol20_np))
        vol_dec[1:] = (vol20_np[1:] < vol20_np[:-1]).astype(float)
        features["vol_decline_streak"] = cp.asarray(self._streak(vol_dec))

        bb_w_np = cp.asnumpy(features["bb_width_20"])
        bb_min20 = pd.Series(bb_w_np).rolling(20, min_periods=20).min().values
        features["bb_squeeze"] = cp.asarray((bb_w_np - bb_min20) / np.maximum(bb_min20, 1e-10))
        bb_min50 = pd.Series(bb_w_np).rolling(50, min_periods=50).min().values
        features["bb_squeeze_50"] = cp.asarray((bb_w_np - bb_min50) / np.maximum(bb_min50, 1e-10))

        vr_np = cp.asnumpy(features["volume_ratio"])
        features["vol_spike_max_10"] = cp.asarray(pd.Series(vr_np).rolling(10, min_periods=1).max().values)
        features["bars_since_vol_spike"] = cp.asarray(self._bars_since(vr_np > 2.0))

        atr_np = cp.asnumpy(features["atr_norm_14"])
        atr_5 = np.roll(atr_np, 5); atr_5[:5] = np.nan
        features["atr_slope_5"] = cp.asarray((atr_np - atr_5) / np.maximum(atr_5, 1e-10))
        atr_10 = np.roll(atr_np, 10); atr_10[:10] = np.nan
        features["atr_slope_10"] = cp.asarray((atr_np - atr_10) / np.maximum(atr_10, 1e-10))

        high_20 = cp.asarray(pd.Series(cp.asnumpy(self.c)).rolling(20, min_periods=20).max().values)
        low_20 = cp.asarray(pd.Series(cp.asnumpy(self.c)).rolling(20, min_periods=20).min().values)
        features["range_position_20"] = (self.c - low_20) / cp.maximum(high_20 - low_20, 1e-10)

        high_100 = cp.asarray(pd.Series(cp.asnumpy(self.c)).rolling(100, min_periods=100).max().values)
        low_100 = cp.asarray(pd.Series(cp.asnumpy(self.c)).rolling(100, min_periods=100).min().values)
        features["range_position_100"] = (self.c - low_100) / cp.maximum(high_100 - low_100, 1e-10)

        rsi14 = features.get("rsi_14")
        if rsi14 is not None:
            features["rsi_accel_14"] = rsi14 - self._shift(rsi14, 3)
            price_d10 = self.c - self._shift(self.c, 10)
            rsi_d10 = rsi14 - self._shift(rsi14, 10)
            features["rsi_bull_div"] = cp.where(
                (price_d10 < 0) & (rsi_d10 > 0),
                rsi_d10 / cp.maximum(cp.abs(price_d10 / cp.maximum(self.c, 1e-10)) * 100, 1e-10),
                cp.zeros_like(self.c)
            )

        features["dist_to_resistance_20"] = (high_20 - self.c) / cp.maximum(self.c, 1e-10) * 100
        features["dist_to_support_20"] = (self.c - low_20) / cp.maximum(self.c, 1e-10) * 100

        vwap = gpu_sma(self.c * self.v, 20) / cp.maximum(gpu_sma(self.v, 20), 1e-10)
        features["vwap_dist_20"] = (self.c - vwap) / cp.maximum(vwap, 1e-10)

        body_size = cp.abs(self.c - self.o)
        range_size = self.h - self.l
        features["doji_score"] = 1.0 - body_size / cp.maximum(range_size, 1e-10)
        features["hammer_score"] = (cp.minimum(self.c, self.o) - self.l) / cp.maximum(range_size, 1e-10)

        # ─── Resonance oscillator features ───
        # Uses per-coin cycle periods from GPU sweep (OOS validated, Sharpe > 2)
        if self.resonance_configs:
            timestamps = self.df["open_time"].values.astype(np.float64)
            # Timeframe in seconds (detect from data)
            if len(timestamps) > 1:
                tf_ms = float(timestamps[1] - timestamps[0])
                tf_secs = tf_ms / 1000.0
            else:
                tf_secs = 14400.0  # default 4h

            bar_indices = (timestamps / 1000.0 / tf_secs).astype(np.int64)

            # Compute sine oscillators for all coins
            all_sines = {}
            all_signals = {}  # +1 long, -1 short, 0 flat
            for coin_symbol, coin_cfg in self.resonance_configs.items():
                period = coin_cfg["resonance_period"]
                sma_len = coin_cfg["sma_length"]
                omega = 2.0 * math.pi / period

                sine = np.sin(omega * bar_indices.astype(np.float64))
                all_sines[coin_symbol] = sine

                # Signal: sine cross above 0 + price > SMA = long
                close_np = cp.asnumpy(self.c)
                sma_vals = pd.Series(close_np).rolling(sma_len, min_periods=sma_len).mean().values
                prev_sine = np.roll(sine, 1); prev_sine[0] = 0
                cross_up = (prev_sine <= 0) & (sine > 0) & (close_np > sma_vals)
                cross_dn = (prev_sine >= 0) & (sine < 0) & (close_np < sma_vals)
                sig = np.zeros(self.n)
                # Forward-fill signals
                for i in range(self.n):
                    if cross_up[i]: sig[i] = 1.0
                    elif cross_dn[i]: sig[i] = -1.0
                    elif i > 0: sig[i] = sig[i-1]
                all_signals[coin_symbol] = sig

            # Features from the primary symbol's resonance
            ccxt_to_binance = {k: k.replace("/", "") for k in self.resonance_configs}
            binance_to_ccxt = {v: k for k, v in ccxt_to_binance.items()}
            primary_ccxt = binance_to_ccxt.get(self.symbol)

            if primary_ccxt and primary_ccxt in all_sines:
                features["resonance_sine"] = cp.asarray(all_sines[primary_ccxt])
                features["resonance_sine_abs"] = cp.abs(features["resonance_sine"])
                # Distance to zero crossing (timing feature)
                features["resonance_zero_dist"] = cp.abs(features["resonance_sine"])
                features["resonance_signal"] = cp.asarray(all_signals[primary_ccxt])

            # Cross-coin confluence: how many coins agree on direction?
            n_coins = len(all_signals)
            if n_coins > 1:
                sig_matrix = np.stack(list(all_signals.values()), axis=0)  # (coins, bars)
                long_count = np.sum(sig_matrix > 0, axis=0).astype(np.float64) / n_coins
                short_count = np.sum(sig_matrix < 0, axis=0).astype(np.float64) / n_coins
                features["resonance_confluence_long"] = cp.asarray(long_count)
                features["resonance_confluence_short"] = cp.asarray(short_count)
                features["resonance_confluence_net"] = cp.asarray(long_count - short_count)

                # Phase alignment: std of sine values across coins (low = aligned)
                sine_matrix = np.stack(list(all_sines.values()), axis=0)
                features["resonance_phase_alignment"] = cp.asarray(np.std(sine_matrix, axis=0))

        names = sorted(features.keys())
        matrix = cp.stack([features[k] for k in names], axis=1)
        return cp.asnumpy(matrix), names

    def _shift(self, arr, p):
        out = cp.full_like(arr, cp.nan)
        if p > 0:
            out[p:] = arr[:-p]
        return out

    def _streak(self, arr):
        result = np.zeros(len(arr))
        s = 0.0
        for i in range(len(arr)):
            s = s + 1.0 if arr[i] > 0.5 else 0.0
            result[i] = min(s, 20)
        return result

    def _bars_since(self, condition, max_lb=50):
        result = np.full(len(condition), float(max_lb))
        count = float(max_lb)
        for i in range(len(condition)):
            count = 0.0 if condition[i] else min(count + 1, max_lb)
            result[i] = count
        return result


# ─────────────────────────────────────────────────────────────
# ML SIGNAL ENGINE
# ─────────────────────────────────────────────────────────────

class MLSignalEngine:
    """
    Live ML signal generator for the adaptive-scalper.

    Call flow:
      1. initialize() — fetches history, trains model
      2. update(new_candle_df) — append new data
      3. generate_signal() — returns Signal or None
    """

    def __init__(self, cfg: MLSignalConfig = None):
        self.cfg = cfg or MLSignalConfig()
        self.model: Optional[xgb.XGBClassifier] = None
        self.iso_model: Optional[IsolationForest] = None
        self.df_4h: Optional[pd.DataFrame] = None
        self.df_daily: Optional[pd.DataFrame] = None
        self.features: Optional[np.ndarray] = None
        self.feat_names: Optional[list] = None
        self.htf_trend: Optional[np.ndarray] = None
        self.last_train_time: float = 0
        self.bars_since_last_signal: int = 999
        self.current_position: float = 0.0  # +1 long, -1 short, 0 flat

        Path(self.cfg.model_dir).mkdir(parents=True, exist_ok=True)

    def initialize(self):
        """Fetch history and train initial model."""
        log.info(f"Initializing ML engine for {self.cfg.symbol} {self.cfg.interval}...")

        # Fetch 4h data
        self.df_4h = fetch_binance_klines(self.cfg.symbol, self.cfg.interval, self.cfg.history_days)
        log.info(f"4h data: {len(self.df_4h)} bars")

        # Fetch daily data for HTF filter
        self.df_daily = fetch_binance_klines(self.cfg.symbol, "1d", self.cfg.history_days)
        log.info(f"Daily data: {len(self.df_daily)} bars")

        # Compute features
        self._compute_features()

        # Train model
        self._train_model()

        log.info("ML engine initialized")

    def _compute_features(self):
        """Compute v8 feature matrix: technical + geo + EM + derivatives + HTF trend."""
        engine = LiveFeatureEngine(self.df_4h, symbol=self.cfg.symbol)
        self.features, self.feat_names = engine.build()

        # Import backtest feature builders
        sys.path.insert(0, "E:/Apps")
        from ml_backtest import (
            build_geomagnetic_features,
            build_em_slim_features,
            fetch_derivatives_data,
            build_derivatives_features,
        )

        timestamps_ms = self.df_4h["open_time"].values.astype(np.float64)
        extra = {}

        # Geomagnetic (Kp, Ap, F10.7)
        try:
            log.info("Computing geomagnetic features...")
            extra.update(build_geomagnetic_features(timestamps_ms))
        except Exception as e:
            log.warning(f"Geomagnetic features failed: {e}")

        # EM slim (pressure_roc, radiation)
        try:
            log.info("Computing EM slim features...")
            extra.update(build_em_slim_features(timestamps_ms))
        except Exception as e:
            log.warning(f"EM features failed: {e}")

        # Derivatives (funding rate, OI, positioning)
        try:
            log.info("Fetching derivatives data...")
            deriv_data = fetch_derivatives_data(self.cfg.symbol, self.cfg.interval, self.cfg.history_days)
            extra.update(build_derivatives_features(timestamps_ms, deriv_data))
        except Exception as e:
            log.warning(f"Derivatives features failed: {e}")

        # Merge extra features
        if extra:
            extra_names = sorted(extra.keys())
            extra_matrix = np.column_stack([extra[k] for k in extra_names])
            self.features = np.hstack([self.features, extra_matrix])
            self.feat_names = self.feat_names + extra_names
            log.info(f"Total features: {len(self.feat_names)} ({len(extra_names)} extra)")

        # Daily SMA50 trend filter
        daily_close = self.df_daily["close"].values.astype(np.float64)
        daily_times = self.df_daily["open_time"].values.astype(np.int64)
        daily_sma50 = pd.Series(daily_close).rolling(50, min_periods=50).mean().values
        daily_trend = np.where(daily_close > daily_sma50, 1.0,
                      np.where(daily_close < daily_sma50, -1.0, 0.0))
        daily_trend[np.isnan(daily_sma50)] = 0.0

        primary_times = self.df_4h["open_time"].values.astype(np.int64)
        n = len(primary_times)
        self.htf_trend = np.zeros(n)
        daily_idx = 0
        for i in range(n):
            while daily_idx < len(daily_times) - 1 and daily_times[daily_idx + 1] <= primary_times[i]:
                daily_idx += 1
            self.htf_trend[i] = daily_trend[daily_idx]

    def _build_target(self, close_np):
        """Build target for training."""
        n = len(close_np)
        h = self.cfg.prediction_horizon
        flipped = close_np[::-1]
        rolling_max_rev = pd.Series(flipped).rolling(h, min_periods=1).max().values
        future_max = rolling_max_rev[::-1]
        future_max = np.roll(future_max, -1)
        future_max[-h:] = np.nan
        future_ret = (future_max - close_np) / close_np * 100.0
        target = np.where(future_ret >= self.cfg.target_threshold_pct, 1.0, 0.0)
        target[np.isnan(future_ret)] = np.nan
        return target

    def _train_model(self):
        """Train XGBoost + IsolationForest on all available data."""
        close_np = self.df_4h["close"].values.astype(np.float64)
        target = self._build_target(close_np)

        # Valid mask
        valid = ~(np.isnan(self.features).any(axis=1) | np.isnan(target))

        # Use all valid data for training (leave last test_bars for validation)
        val_size = 250
        train_end = len(target) - val_size
        train_mask = valid[:train_end]
        X_train = self.features[:train_end][train_mask]
        y_train = target[:train_end][train_mask]

        val_mask = valid[train_end:]
        X_val = self.features[train_end:][val_mask]
        y_val = target[train_end:][val_mask]

        if len(X_train) < 100 or len(X_val) < 20:
            log.warning(f"Insufficient data: train={len(X_train)}, val={len(X_val)}")
            return

        # Class balance
        neg_count = np.sum(y_train == 0)
        pos_count = np.sum(y_train == 1)
        spw = neg_count / max(pos_count, 1)

        self.model = xgb.XGBClassifier(
            n_estimators=self.cfg.n_estimators,
            max_depth=self.cfg.max_depth,
            learning_rate=self.cfg.learning_rate,
            subsample=self.cfg.subsample,
            colsample_bytree=self.cfg.colsample_bytree,
            min_child_weight=self.cfg.min_child_weight,
            reg_alpha=self.cfg.reg_alpha,
            reg_lambda=self.cfg.reg_lambda,
            scale_pos_weight=spw,
            tree_method="hist",
            device="cuda:0",
            eval_metric="logloss",
            verbosity=0,
            random_state=42,
        )

        self.model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        # Isolation Forest
        self.iso_model = IsolationForest(
            n_estimators=100,
            contamination=self.cfg.iso_contamination,
            random_state=42,
            n_jobs=-1,
        )
        self.iso_model.fit(X_train)

        # Log validation metrics
        val_proba = self.model.predict_proba(X_val)[:, 1]
        high_conf = val_proba > self.cfg.long_threshold
        if high_conf.sum() > 0:
            from sklearn.metrics import precision_score
            prec = precision_score(y_val[high_conf], (val_proba[high_conf] > 0.5).astype(int), zero_division=0)
            log.info(f"Model trained: val precision={prec:.3f} on {high_conf.sum()} high-conf bars")
        else:
            log.info("Model trained: no high-confidence predictions on validation set")

        self.last_train_time = time.time()

        # Save model
        model_path = Path(self.cfg.model_dir) / f"{self.cfg.symbol}_{self.cfg.interval}_model.json"
        self.model.save_model(str(model_path))
        log.info(f"Model saved: {model_path}")

    def generate_signal(self) -> Optional[Signal]:
        """
        v10 Combined signal generator:
          - EARLY entry: proba crosses UP through 0.30 (probability zone transition)
          - CONFIRMED entry: proba > 0.65 (high conviction)
          - EXIT: proba drops below 0.15
        Both gated by regime filter + HTF trend.
        """
        if self.model is None or self.features is None:
            return None

        # Check if retrain needed
        hours_since_train = (time.time() - self.last_train_time) / 3600
        if hours_since_train > self.cfg.retrain_hours:
            log.info("Retraining model (scheduled)...")
            self._compute_features()
            self._train_model()

        # Get latest bar features
        latest_idx = len(self.features) - 1
        X_latest = self.features[latest_idx:latest_idx + 1]

        if np.isnan(X_latest).any():
            return None

        # Predict
        proba = self.model.predict_proba(X_latest)[0, 1]

        # Track previous probability for crossover detection
        prev_proba = getattr(self, "_prev_proba", None)
        self._prev_proba = proba

        # Regime gate
        regime_label = self.iso_model.predict(X_latest)[0]
        if regime_label == -1:
            log.debug(f"Regime gate: anomalous bar, skipping (proba={proba:.3f})")
            return None

        # HTF trend gate
        htf = self.htf_trend[latest_idx] if self.htf_trend is not None else 0

        # Minimum hold enforcement
        self.bars_since_last_signal += 1

        # Decision
        close = float(self.df_4h["close"].iloc[-1])
        atr_val = float(self.features[latest_idx, self.feat_names.index("atr_norm_14")] * close) if "atr_norm_14" in self.feat_names else close * 0.02

        # Detect probability zone crossings
        cross_up_30 = prev_proba is not None and prev_proba < 0.30 and proba >= 0.30
        confirmed_long = proba > self.cfg.long_threshold
        exit_signal = proba < 0.15

        # LONG: early entry (cross 0.30) OR confirmed (>0.65)
        if (cross_up_30 or confirmed_long) and htf >= 0 and self.bars_since_last_signal >= self.cfg.min_hold_bars:
            sl_price = close * (1 - self.cfg.sl_pct / 100)
            tp_price = close * (1 + self.cfg.tp_pct / 100)
            self.bars_since_last_signal = 0
            self.current_position = 1.0

            entry_type = "CONFIRMED" if confirmed_long else "EARLY (0.30 cross)"
            log.info(f"LONG [{entry_type}]: proba={proba:.3f}, close={close:.2f}, SL={sl_price:.2f}, TP={tp_price:.2f}")

            return Signal(
                symbol=self.cfg.ccxt_symbol,
                side=Side.LONG,
                mode=SignalMode.MOMENTUM,
                strength=float(proba),
                entry_price=close,
                sl_price=sl_price,
                tp_price=tp_price,
                atr=atr_val,
                regime=Regime.TRENDING if htf > 0 else Regime.NEUTRAL,
                reasons=[
                    f"ML: {proba:.1%} ({entry_type})",
                    f"HTF: {'BULL' if htf > 0 else 'NEUTRAL'}",
                    f"Regime: NORMAL",
                ],
            )

        # SHORT: proba < 0.30 with bearish HTF
        elif proba < self.cfg.short_threshold and htf <= 0 and self.bars_since_last_signal >= self.cfg.min_hold_bars:
            sl_price = close * (1 + self.cfg.sl_pct / 100)
            tp_price = close * (1 - self.cfg.tp_pct / 100)
            self.bars_since_last_signal = 0
            self.current_position = -1.0

            log.info(f"SHORT: proba={proba:.3f}, close={close:.2f}")

            return Signal(
                symbol=self.cfg.ccxt_symbol,
                side=Side.SHORT,
                mode=SignalMode.MOMENTUM,
                strength=float(1.0 - proba),
                entry_price=close,
                sl_price=sl_price,
                tp_price=tp_price,
                atr=atr_val,
                regime=Regime.TRENDING if htf < 0 else Regime.NEUTRAL,
                reasons=[
                    f"ML: {1.0 - proba:.1%}",
                    f"HTF: {'BEAR' if htf < 0 else 'NEUTRAL'}",
                ],
            )

        # EXIT signal (for the live bot to close positions)
        elif exit_signal and self.current_position != 0:
            log.info(f"EXIT signal: proba={proba:.3f} dropped below 0.15")
            self.current_position = 0.0

        return None

    def get_status(self) -> dict:
        """Return current engine status for dashboard."""
        if self.features is None:
            return {"status": "not_initialized"}

        latest = self.features[-1:]
        proba = self.model.predict_proba(latest)[0, 1] if self.model and not np.isnan(latest).any() else None
        htf = self.htf_trend[-1] if self.htf_trend is not None else 0

        return {
            "status": "active",
            "symbol": self.cfg.symbol,
            "interval": self.cfg.interval,
            "bars": len(self.features),
            "features": len(self.feat_names) if self.feat_names else 0,
            "last_proba": round(float(proba), 4) if proba is not None else None,
            "htf_trend": "BULL" if htf > 0 else ("BEAR" if htf < 0 else "NEUTRAL"),
            "hours_since_train": round((time.time() - self.last_train_time) / 3600, 1),
            "bars_since_signal": self.bars_since_last_signal,
            "position": "LONG" if self.current_position > 0 else ("SHORT" if self.current_position < 0 else "FLAT"),
        }


# ─────────────────────────────────────────────────────────────
# CLI — standalone test
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    cfg = MLSignalConfig()
    engine = MLSignalEngine(cfg)
    engine.initialize()

    signal = engine.generate_signal()
    if signal:
        print(f"\nSIGNAL: {signal.side.value} {signal.symbol}")
        print(f"  Strength: {signal.strength:.1%}")
        print(f"  Entry: {signal.entry_price:.2f}")
        print(f"  SL: {signal.sl_price:.2f}")
        print(f"  TP: {signal.tp_price:.2f}")
        print(f"  Reasons: {signal.reasons}")
    else:
        print("\nNo signal — model not confident enough or regime/trend filter blocked")

    print(f"\nStatus: {json.dumps(engine.get_status(), indent=2)}")
