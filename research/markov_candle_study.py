#!/usr/bin/env python3
"""
Markov Chain Deep Study — Candle Data Open vs Close Variations
==============================================================
Studies:
  1. First-order Markov transition matrix: P(next_state | current_state)
  2. Second-order: P(next | current, previous) — pattern memory
  3. Open vs Close relationship states (gap analysis)
  4. Hidden Markov Model — latent regime detection
  5. Time-of-day and day-of-week conditional transitions
  6. Transition stability over time (rolling windows)
  7. Statistical significance of non-random transitions

Usage:  python markov_candle_study.py --symbol BTCUSDT --interval 4h --days 1825
"""
import argparse
import json
import logging
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy import stats

import sys
sys.path.insert(0, str(Path(__file__).parent))
from gpu_backtest import fetch_binance_klines, BARS_PER_YEAR

log = logging.getLogger("markov_study")
log.setLevel(logging.INFO)
_sh = logging.StreamHandler()
_sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
log.addHandler(_sh)


# ─────────────────────────────────────────────────────────────
# CANDLE STATE CLASSIFICATION
# ─────────────────────────────────────────────────────────────

def classify_candle(open_p, high, low, close, prev_close=None, atr=None):
    """
    Classify a candle into a discrete state.
    Returns dict with multiple classification schemes.
    """
    body = close - open_p
    range_size = high - low
    body_pct = body / open_p * 100 if open_p > 0 else 0
    body_ratio = abs(body) / range_size if range_size > 0 else 0

    # Scheme 1: Direction (3 states)
    if body_pct > 0.1:
        direction = "GREEN"
    elif body_pct < -0.1:
        direction = "RED"
    else:
        direction = "DOJI"

    # Scheme 2: Direction + Magnitude (6 states)
    if atr and atr > 0:
        norm_body = abs(body) / atr
        if norm_body > 1.5:
            magnitude = "BIG"
        elif norm_body > 0.5:
            magnitude = "MED"
        else:
            magnitude = "SMALL"
    else:
        if abs(body_pct) > 1.5:
            magnitude = "BIG"
        elif abs(body_pct) > 0.5:
            magnitude = "MED"
        else:
            magnitude = "SMALL"

    dir_mag = f"{direction}_{magnitude}"

    # Scheme 3: Open vs previous close (gap analysis)
    gap = "NONE"
    if prev_close is not None and prev_close > 0:
        gap_pct = (open_p - prev_close) / prev_close * 100
        if gap_pct > 0.2:
            gap = "GAP_UP"
        elif gap_pct < -0.2:
            gap = "GAP_DOWN"
        else:
            gap = "NO_GAP"

    # Scheme 4: Body position within range (wick analysis)
    if range_size > 0:
        upper_wick = (high - max(open_p, close)) / range_size
        lower_wick = (min(open_p, close) - low) / range_size
        if upper_wick > 0.6:
            wick_type = "SHOOTING_STAR"
        elif lower_wick > 0.6:
            wick_type = "HAMMER"
        elif body_ratio > 0.7:
            wick_type = "MARUBOZU"
        else:
            wick_type = "SPINNING"
    else:
        wick_type = "DOJI"

    return {
        "direction": direction,
        "dir_mag": dir_mag,
        "gap": gap,
        "wick": wick_type,
        "body_pct": body_pct,
        "body_ratio": body_ratio,
    }


# ─────────────────────────────────────────────────────────────
# TRANSITION MATRIX
# ─────────────────────────────────────────────────────────────

def build_transition_matrix(states: list, order: int = 1) -> tuple[dict, dict]:
    """
    Build Nth-order transition matrix.
    Returns (transition_counts, transition_probs).
    """
    counts = defaultdict(Counter)
    n = len(states)

    for i in range(order, n):
        if order == 1:
            key = states[i - 1]
        else:
            key = tuple(states[i - order:i])
        counts[key][states[i]] += 1

    # Normalize to probabilities
    probs = {}
    for key, counter in counts.items():
        total = sum(counter.values())
        probs[key] = {s: c / total for s, c in counter.items()}

    return dict(counts), probs


def print_transition_matrix(probs: dict, title: str, all_states: list):
    """Pretty-print a transition matrix."""
    print(f"\n  {title}")
    print("  " + "=" * (15 + len(all_states) * 12))

    # Header
    header = f"  {'From':<15}" + "".join(f"{s:>12}" for s in all_states)
    print(header)
    print("  " + "-" * (15 + len(all_states) * 12))

    for from_state in all_states:
        row = probs.get(from_state, {})
        cells = []
        for to_state in all_states:
            p = row.get(to_state, 0)
            if p > 0:
                cells.append(f"{p:>11.1%}")
            else:
                cells.append(f"{'—':>12}")
        print(f"  {str(from_state):<15}" + "".join(cells))


# ─────────────────────────────────────────────────────────────
# STUDY 1: FIRST-ORDER TRANSITIONS
# ─────────────────────────────────────────────────────────────

def study_first_order(df: pd.DataFrame, states_direction: list, states_dir_mag: list, states_gap: list, states_wick: list):
    """Basic transition probabilities."""
    print("\n" + "=" * 80)
    print("  STUDY 1: FIRST-ORDER MARKOV TRANSITIONS")
    print("=" * 80)

    # Direction transitions
    _, probs = build_transition_matrix(states_direction, order=1)
    all_dir = sorted(set(states_direction))
    print_transition_matrix(probs, "Direction Transitions (GREEN/RED/DOJI)", all_dir)

    # Gap transitions
    _, probs_gap = build_transition_matrix(states_gap, order=1)
    all_gap = sorted(set(states_gap))
    print_transition_matrix(probs_gap, "Gap Transitions (open vs prev close)", all_gap)

    # Wick transitions
    _, probs_wick = build_transition_matrix(states_wick, order=1)
    all_wick = sorted(set(states_wick))
    print_transition_matrix(probs_wick, "Wick Pattern Transitions", all_wick)

    # Key insights
    print(f"\n  KEY FINDINGS:")
    if "GREEN" in probs:
        gg = probs["GREEN"].get("GREEN", 0)
        gr = probs["GREEN"].get("RED", 0)
        print(f"    After GREEN -> GREEN: {gg:.1%}, RED: {gr:.1%} (momentum: {gg-gr:+.1%})")
    if "RED" in probs:
        rr = probs["RED"].get("RED", 0)
        rg = probs["RED"].get("GREEN", 0)
        print(f"    After RED   -> RED: {rr:.1%}, GREEN: {rg:.1%} (momentum: {rr-rg:+.1%})")

    return probs


# ─────────────────────────────────────────────────────────────
# STUDY 2: SECOND-ORDER (PATTERN MEMORY)
# ─────────────────────────────────────────────────────────────

def study_second_order(states_direction: list):
    """Do sequences of 2 candles predict the 3rd?"""
    print("\n" + "=" * 80)
    print("  STUDY 2: SECOND-ORDER TRANSITIONS (2-candle patterns)")
    print("=" * 80)

    _, probs = build_transition_matrix(states_direction, order=2)
    all_dir = sorted(set(states_direction))

    # Show key patterns
    patterns = [
        (("GREEN", "GREEN"), "After 2 greens"),
        (("RED", "RED"), "After 2 reds"),
        (("GREEN", "RED"), "After green->red (reversal start?)"),
        (("RED", "GREEN"), "After red->green (bounce?)"),
    ]

    print(f"\n  {'Pattern':<30} -> {'GREEN':>8} {'RED':>8} {'DOJI':>8}  {'Bias':>10}")
    print("  " + "-" * 72)
    for pattern, desc in patterns:
        if pattern in probs:
            p = probs[pattern]
            g = p.get("GREEN", 0)
            r = p.get("RED", 0)
            d = p.get("DOJI", 0)
            bias = "BULLISH" if g > r + 0.03 else ("BEARISH" if r > g + 0.03 else "NEUTRAL")
            print(f"  {desc:<30} -> {g:>7.1%} {r:>7.1%} {d:>7.1%}  {bias:>10}")

    return probs


# ─────────────────────────────────────────────────────────────
# STUDY 3: OPEN VS CLOSE ANALYSIS
# ─────────────────────────────────────────────────────────────

def study_open_vs_close(df: pd.DataFrame):
    """Deep dive into open/close relationship and gap behavior."""
    print("\n" + "=" * 80)
    print("  STUDY 3: OPEN vs CLOSE RELATIONSHIP")
    print("=" * 80)

    opens = df["open"].values.astype(np.float64)
    closes = df["close"].values.astype(np.float64)
    highs = df["high"].values.astype(np.float64)
    lows = df["low"].values.astype(np.float64)

    # Gap analysis: how often does the current open differ from previous close?
    gaps = (opens[1:] - closes[:-1]) / closes[:-1] * 100
    gap_up = np.sum(gaps > 0.1)
    gap_down = np.sum(gaps < -0.1)
    no_gap = np.sum(np.abs(gaps) <= 0.1)
    n = len(gaps)

    print(f"\n  GAP ANALYSIS (open vs previous close)")
    print(f"    Gap Up (>0.1%):    {gap_up:>6} ({gap_up/n:.1%})")
    print(f"    No Gap (±0.1%):    {no_gap:>6} ({no_gap/n:.1%})")
    print(f"    Gap Down (<-0.1%): {gap_down:>6} ({gap_down/n:.1%})")
    print(f"    Mean gap:          {np.mean(gaps):+.4f}%")
    print(f"    Std gap:           {np.std(gaps):.4f}%")

    # Does a gap up predict a green candle? (gap fill vs continuation)
    body_pct = (closes[1:] - opens[1:]) / opens[1:] * 100
    gap_up_mask = gaps > 0.2
    gap_dn_mask = gaps < -0.2

    if gap_up_mask.sum() > 10:
        gap_up_green = np.mean(body_pct[gap_up_mask] > 0)
        gap_up_fill = np.mean((closes[1:][gap_up_mask] < opens[1:][gap_up_mask]))
        gap_up_mean_ret = np.mean(body_pct[gap_up_mask])
        print(f"\n  AFTER GAP UP (>{0.2}%):")
        print(f"    Continues green:   {gap_up_green:.1%}")
        print(f"    Gap fills (red):   {gap_up_fill:.1%}")
        print(f"    Mean candle body:  {gap_up_mean_ret:+.3f}%")

    if gap_dn_mask.sum() > 10:
        gap_dn_green = np.mean(body_pct[gap_dn_mask] > 0)
        gap_dn_fill = np.mean((closes[1:][gap_dn_mask] > opens[1:][gap_dn_mask]))
        gap_dn_mean_ret = np.mean(body_pct[gap_dn_mask])
        print(f"\n  AFTER GAP DOWN (<-{0.2}%):")
        print(f"    Bounces green:     {gap_dn_green:.1%}")
        print(f"    Continues red:     {1-gap_dn_green:.1%}")
        print(f"    Mean candle body:  {gap_dn_mean_ret:+.3f}%")

    # Open position within previous candle range
    prev_range = highs[:-1] - lows[:-1]
    open_in_prev = (opens[1:] - lows[:-1]) / np.maximum(prev_range, 1e-10)
    print(f"\n  OPEN POSITION IN PREVIOUS CANDLE RANGE:")
    print(f"    Mean position:     {np.nanmean(open_in_prev):.3f} (0=low, 1=high)")
    print(f"    Opens in upper 1/3: {np.mean(open_in_prev > 0.67):.1%}")
    print(f"    Opens in lower 1/3: {np.mean(open_in_prev < 0.33):.1%}")

    # Close vs Open: how often does close end higher than open?
    green_pct = np.mean(closes > opens)
    print(f"\n  CLOSE vs OPEN:")
    print(f"    Green candles:     {green_pct:.1%}")
    print(f"    Red candles:       {1-green_pct:.1%}")
    print(f"    Mean body:         {np.mean((closes-opens)/opens*100):+.4f}%")
    print(f"    Median body:       {np.median((closes-opens)/opens*100):+.4f}%")


# ─────────────────────────────────────────────────────────────
# STUDY 4: HIDDEN MARKOV MODEL — REGIME DETECTION
# ─────────────────────────────────────────────────────────────

def study_hmm(df: pd.DataFrame, n_states: int = 3):
    """Fit HMM to detect latent market regimes."""
    print("\n" + "=" * 80)
    print(f"  STUDY 4: HIDDEN MARKOV MODEL ({n_states} latent states)")
    print("=" * 80)

    closes = df["close"].values.astype(np.float64)
    opens = df["open"].values.astype(np.float64)
    highs = df["high"].values.astype(np.float64)
    lows = df["low"].values.astype(np.float64)
    volumes = df["volume"].values.astype(np.float64)

    # Feature matrix for HMM
    returns = np.diff(np.log(closes))
    body_pct = (closes[1:] - opens[1:]) / opens[1:] * 100
    range_pct = (highs[1:] - lows[1:]) / closes[1:] * 100
    vol_norm = volumes[1:] / pd.Series(volumes[1:]).rolling(20, min_periods=1).mean().values

    # Remove NaN/inf
    features = np.column_stack([returns, body_pct, range_pct, vol_norm])
    valid = np.isfinite(features).all(axis=1)
    features_clean = features[valid]

    # Fit HMM
    best_score = -np.inf
    best_model = None
    for _ in range(10):  # multiple restarts
        model = GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=200,
            random_state=np.random.randint(10000),
        )
        try:
            model.fit(features_clean)
            score = model.score(features_clean)
            if score > best_score:
                best_score = score
                best_model = model
        except Exception:
            continue

    if best_model is None:
        print("  HMM fitting failed")
        return None

    states = best_model.predict(features_clean)
    log.info(f"HMM fitted: {n_states} states, log-likelihood={best_score:.1f}")

    # Characterize each state
    regime_names = {}
    state_stats = []
    for s in range(n_states):
        mask = states == s
        s_returns = returns[valid][mask]
        s_body = body_pct[valid][mask]
        s_range = range_pct[valid][mask]
        s_vol = vol_norm[valid][mask]

        mean_ret = np.mean(s_returns) * 100
        std_ret = np.std(s_returns) * 100
        mean_body = np.mean(s_body)
        mean_range = np.mean(s_range)
        pct = mask.sum() / len(states) * 100

        # Name the regime
        if mean_ret > 0.05 and std_ret < np.median([np.std(returns[valid][states == i]) for i in range(n_states)]) * 100 * 1.2:
            name = "BULL_CALM"
        elif mean_ret > 0.05:
            name = "BULL_VOLATILE"
        elif mean_ret < -0.05 and std_ret < np.median([np.std(returns[valid][states == i]) for i in range(n_states)]) * 100 * 1.2:
            name = "BEAR_CALM"
        elif mean_ret < -0.05:
            name = "BEAR_VOLATILE"
        else:
            name = "RANGING"
        regime_names[s] = name

        state_stats.append({
            "state": s, "name": name, "pct": pct,
            "mean_ret": mean_ret, "std_ret": std_ret,
            "mean_body": mean_body, "mean_range": mean_range,
            "mean_vol": np.mean(s_vol),
        })

    print(f"\n  {'State':<5} {'Regime':<16} {'Freq':>6} {'Mean Ret%':>10} {'Std Ret%':>10} {'Mean Body%':>11} {'Range%':>8} {'Volume':>8}")
    print("  " + "-" * 80)
    for ss in state_stats:
        print(f"  {ss['state']:<5} {ss['name']:<16} {ss['pct']:>5.1f}% {ss['mean_ret']:>+9.3f} {ss['std_ret']:>9.3f} {ss['mean_body']:>+10.3f} {ss['mean_range']:>7.3f} {ss['mean_vol']:>7.2f}")

    # Transition matrix between HMM states
    trans_mat = best_model.transmat_
    print(f"\n  HMM TRANSITION MATRIX:")
    header = "  " + " " * 18 + "".join(f"{regime_names.get(i, f'S{i}'):>16}" for i in range(n_states))
    print(header)
    print("  " + "-" * (18 + n_states * 16))
    for i in range(n_states):
        row = "  " + f"{regime_names.get(i, f'S{i}'):<18}"
        for j in range(n_states):
            row += f"{trans_mat[i, j]:>15.1%}"
        print(row)

    # Persistence: how long does each regime last?
    print(f"\n  REGIME PERSISTENCE (expected duration):")
    for i in range(n_states):
        expected_duration = 1.0 / (1.0 - trans_mat[i, i]) if trans_mat[i, i] < 1 else float("inf")
        print(f"    {regime_names.get(i, f'S{i}'):<16}: {expected_duration:.1f} bars avg")

    return best_model, states, regime_names


# ─────────────────────────────────────────────────────────────
# STUDY 5: TIME-CONDITIONAL TRANSITIONS
# ─────────────────────────────────────────────────────────────

def study_time_conditional(df: pd.DataFrame, states_direction: list):
    """Do transitions vary by time of day and day of week?"""
    print("\n" + "=" * 80)
    print("  STUDY 5: TIME-CONDITIONAL TRANSITIONS")
    print("=" * 80)

    timestamps = pd.to_datetime(df["open_time"], unit="ms")
    hours = timestamps.dt.hour.values
    dows = timestamps.dt.dayofweek.values  # 0=Mon, 6=Sun
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    # Green probability by hour
    print(f"\n  GREEN CANDLE PROBABILITY BY HOUR:")
    print(f"  {'Hour':<6} {'P(Green)':>10} {'Samples':>10}")
    print("  " + "-" * 28)
    for h in sorted(set(hours)):
        mask = hours[1:] == h
        if mask.sum() < 10:
            continue
        dirs = np.array(states_direction)[1:]
        p_green = np.mean(dirs[mask] == "GREEN")
        print(f"  {h:>4}h  {p_green:>9.1%}  {mask.sum():>9}")

    # Green probability by day of week
    print(f"\n  GREEN CANDLE PROBABILITY BY DAY OF WEEK:")
    print(f"  {'Day':<6} {'P(Green)':>10} {'P(Red)':>10} {'Bias':>10} {'Samples':>10}")
    print("  " + "-" * 48)
    for d in range(7):
        mask = dows[1:] == d
        if mask.sum() < 10:
            continue
        dirs = np.array(states_direction)[1:]
        p_green = np.mean(dirs[mask] == "GREEN")
        p_red = np.mean(dirs[mask] == "RED")
        bias = "BULL" if p_green > p_red + 0.02 else ("BEAR" if p_red > p_green + 0.02 else "—")
        print(f"  {dow_names[d]:<6} {p_green:>9.1%}  {p_red:>9.1%}  {bias:>10}  {mask.sum():>9}")

    # Transition matrix: GREEN->GREEN by day of week
    print(f"\n  MOMENTUM PERSISTENCE (P(GREEN|GREEN)) BY DAY:")
    print(f"  {'Day':<6} {'P(GG)':>10} {'P(RR)':>10} {'Samples':>10}")
    print("  " + "-" * 38)
    dirs = np.array(states_direction)
    for d in range(7):
        mask = (dows[1:] == d)
        if mask.sum() < 10:
            continue
        prev_dirs = dirs[:-1][mask]
        curr_dirs = dirs[1:][mask]
        gg = np.mean((prev_dirs == "GREEN") & (curr_dirs == "GREEN")) / max(np.mean(prev_dirs == "GREEN"), 0.01)
        rr = np.mean((prev_dirs == "RED") & (curr_dirs == "RED")) / max(np.mean(prev_dirs == "RED"), 0.01)
        print(f"  {dow_names[d]:<6} {gg:>9.1%}  {rr:>9.1%}  {mask.sum():>9}")


# ─────────────────────────────────────────────────────────────
# STUDY 6: TRANSITION STABILITY OVER TIME
# ─────────────────────────────────────────────────────────────

def study_stability(states_direction: list, window: int = 500):
    """Are transition probabilities stable or do they drift?"""
    print("\n" + "=" * 80)
    print(f"  STUDY 6: TRANSITION STABILITY (rolling {window}-bar windows)")
    print("=" * 80)

    n = len(states_direction)
    p_gg_rolling = []
    p_rr_rolling = []
    p_green_rolling = []

    for start in range(0, n - window, window // 4):
        end = start + window
        chunk = states_direction[start:end]

        greens = sum(1 for s in chunk if s == "GREEN")
        p_green = greens / len(chunk)
        p_green_rolling.append((start, p_green))

        _, probs = build_transition_matrix(chunk, order=1)
        gg = probs.get("GREEN", {}).get("GREEN", 0)
        rr = probs.get("RED", {}).get("RED", 0)
        p_gg_rolling.append((start, gg))
        p_rr_rolling.append((start, rr))

    print(f"\n  {'Window Start':<14} {'P(Green)':>10} {'P(G->G)':>10} {'P(R->R)':>10} {'Momentum':>12}")
    print("  " + "-" * 58)
    for i in range(len(p_green_rolling)):
        start = p_green_rolling[i][0]
        pg = p_green_rolling[i][1]
        pgg = p_gg_rolling[i][1]
        prr = p_rr_rolling[i][1]
        mom = "TRENDING" if pgg > 0.55 and prr > 0.55 else ("REVERTING" if pgg < 0.45 and prr < 0.45 else "MIXED")
        print(f"  Bar {start:>7}  {pg:>9.1%}  {pgg:>9.1%}  {prr:>9.1%}  {mom:>12}")

    # Overall stability
    gg_vals = [x[1] for x in p_gg_rolling]
    rr_vals = [x[1] for x in p_rr_rolling]
    print(f"\n  STABILITY METRICS:")
    print(f"    P(G->G) range: {min(gg_vals):.1%} — {max(gg_vals):.1%} (std={np.std(gg_vals):.3f})")
    print(f"    P(R->R) range: {min(rr_vals):.1%} — {max(rr_vals):.1%} (std={np.std(rr_vals):.3f})")
    stable = np.std(gg_vals) < 0.05 and np.std(rr_vals) < 0.05
    print(f"    Transitions are {'STABLE' if stable else 'UNSTABLE (regime-dependent)'}")


# ─────────────────────────────────────────────────────────────
# STUDY 7: STATISTICAL SIGNIFICANCE
# ─────────────────────────────────────────────────────────────

def study_significance(states_direction: list):
    """Are the transition probabilities significantly different from random?"""
    print("\n" + "=" * 80)
    print("  STUDY 7: STATISTICAL SIGNIFICANCE")
    print("=" * 80)

    all_states = sorted(set(states_direction))
    n = len(states_direction)

    # Base rates
    base_rates = {s: states_direction.count(s) / n for s in all_states}
    print(f"\n  BASE RATES (unconditional):")
    for s in all_states:
        print(f"    P({s}) = {base_rates[s]:.4f}")

    # Chi-squared test: are transitions independent of current state?
    counts, probs = build_transition_matrix(states_direction, order=1)

    # Build contingency table
    observed = []
    for from_s in all_states:
        row = [counts.get(from_s, {}).get(to_s, 0) for to_s in all_states]
        observed.append(row)
    observed = np.array(observed)

    chi2, p_value, dof, expected = stats.chi2_contingency(observed)
    print(f"\n  CHI-SQUARED TEST (H0: transitions are independent of current state):")
    print(f"    chi2 = {chi2:.2f}, p-value = {p_value:.2e}, dof = {dof}")
    print(f"    Result: {'REJECT H0 — transitions are NOT random' if p_value < 0.05 else 'FAIL TO REJECT H0 — transitions appear random'}")

    # Per-transition significance
    print(f"\n  PER-TRANSITION SIGNIFICANCE (vs base rate):")
    print(f"  {'Transition':<20} {'Observed':>10} {'Expected':>10} {'Diff':>10} {'p-value':>10} {'Sig':>5}")
    print("  " + "-" * 67)
    for i, from_s in enumerate(all_states):
        total_from = sum(observed[i])
        for j, to_s in enumerate(all_states):
            obs = observed[i][j]
            exp = total_from * base_rates[to_s]
            if total_from > 20:
                # Binomial test
                p = stats.binom_test(obs, total_from, base_rates[to_s]) if hasattr(stats, 'binom_test') else stats.binomtest(obs, total_from, base_rates[to_s]).pvalue
                sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
                print(f"  {from_s}->{to_s:<13} {obs:>9} {exp:>9.1f} {obs-exp:>+9.1f} {p:>9.4f} {sig:>5}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Markov Chain Candle Study")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--interval", default="4h", choices=["1m","5m","15m","30m","1h","2h","4h","6h","8h","12h","1d"])
    ap.add_argument("--days", type=int, default=1825)
    ap.add_argument("--hmm-states", type=int, default=3)
    args = ap.parse_args()

    # Fetch data
    df = fetch_binance_klines(args.symbol, args.interval, args.days)
    n = len(df)
    log.info(f"Loaded {n} bars: {args.symbol} {args.interval} ({args.days} days)")

    # Compute ATR for magnitude classification
    closes = df["close"].values.astype(np.float64)
    highs = df["high"].values.astype(np.float64)
    lows = df["low"].values.astype(np.float64)
    opens = df["open"].values.astype(np.float64)

    tr = np.maximum(highs[1:] - lows[1:],
         np.maximum(np.abs(highs[1:] - closes[:-1]),
                    np.abs(lows[1:] - closes[:-1])))
    atr = pd.Series(tr).rolling(14, min_periods=1).mean().values
    atr = np.concatenate([[atr[0]], atr])  # pad

    # Classify all candles
    classifications = []
    for i in range(n):
        prev_c = closes[i-1] if i > 0 else None
        c = classify_candle(opens[i], highs[i], lows[i], closes[i], prev_close=prev_c, atr=atr[i])
        classifications.append(c)

    states_direction = [c["direction"] for c in classifications]
    states_dir_mag = [c["dir_mag"] for c in classifications]
    states_gap = [c["gap"] for c in classifications]
    states_wick = [c["wick"] for c in classifications]

    print("\n" + "=" * 80)
    print(f"  MARKOV CHAIN CANDLE STUDY — {args.symbol} {args.interval} ({args.days} days, {n:,} bars)")
    print("=" * 80)

    # Distribution summary
    print(f"\n  CANDLE DISTRIBUTION:")
    for scheme_name, scheme in [("Direction", states_direction), ("Dir+Mag", states_dir_mag), ("Gap", states_gap), ("Wick", states_wick)]:
        counts = Counter(scheme)
        print(f"\n    {scheme_name}:")
        for state, count in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"      {state:<20} {count:>7} ({count/n:.1%})")

    # Run all studies
    probs_1st = study_first_order(df, states_direction, states_dir_mag, states_gap, states_wick)
    probs_2nd = study_second_order(states_direction)
    study_open_vs_close(df)
    hmm_result = study_hmm(df, n_states=args.hmm_states)
    study_time_conditional(df, states_direction)
    study_stability(states_direction)
    study_significance(states_direction)

    # Save results
    out_dir = Path("./backtest_results")
    out_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = {
        "symbol": args.symbol,
        "interval": args.interval,
        "days": args.days,
        "bars": n,
        "first_order_probs": {str(k): v for k, v in probs_1st.items()} if probs_1st else {},
        "second_order_probs": {str(k): v for k, v in probs_2nd.items()} if probs_2nd else {},
    }
    json_path = out_dir / f"markov_{args.symbol}_{args.interval}_{ts}.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n  Results saved: {json_path}")


if __name__ == "__main__":
    main()
