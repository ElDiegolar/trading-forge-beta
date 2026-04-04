"""
Resonance Cycles -- GPU CUDA Backtest & Sweep Engine

Converted from TradingView Pine Script. Computes sine oscillator + SMA
trend filter entirely inside the CUDA kernel so all params are sweepable.

Strategy logic:
  - Resonance sine wave = sin(2 / period * bar_index)
  - Trend filter = SMA(close, sma_length)
  - LONG  when sine crosses above 0 AND close > SMA
  - SHORT when sine crosses below 0 AND close < SMA
  - Exit via fixed % SL/TP, with optional ATR trailing stop

Usage:
    python resonance_cuda.py --days 365                  # single run
    python resonance_cuda.py --days 365 --sweep          # full GPU sweep
    python resonance_cuda.py --days 365 --sweep --top 30
    python resonance_cuda.py --days 730 --sweep --tf 1h  # different timeframe
"""
import argparse
import itertools
import sys
import time

import numpy as np

try:
    import cupy as cp
except ImportError:
    print('ERROR: CuPy required. Install with: pip install cupy-cuda12x')
    sys.exit(1)

from backtest_engine import (
    fetch_candles,
    STARTING_BALANCE, COMMISSION_PCT, SLIPPAGE_PCT,
)

#  Data column layout (minimal OHLCV + ATR) 
COL_OPEN = 0
COL_HIGH = 1
COL_LOW = 2
COL_CLOSE = 3
COL_VOLUME = 4
COL_ATR = 5
N_COLS = 6

#  Param layout 
P_RESONANCE_PERIOD = 0
P_SMA_LENGTH = 1
P_SL_PCT = 2
P_TP_PCT = 3
P_RISK_PCT = 4
P_MAX_EXPOSURE = 5
P_TRAIL_ACTIVATION_RR = 6  # activate trailing at this R:R (0 = disabled)
P_TRAIL_ATR_MULT = 7       # trailing stop distance in ATR
P_USE_ATR_STOPS = 8        # 1.0 = use ATR-based SL/TP, 0.0 = use % based
P_SL_ATR_MULT = 9          # SL in ATR multiples (when USE_ATR_STOPS=1)
P_TP_ATR_MULT = 10         # TP in ATR multiples (when USE_ATR_STOPS=1)
P_PHASE_OFFSET = 11        # sine phase offset in radians (fine-tune cycle alignment)
N_PARAMS = 12

#  Result layout 
R_SHARPE = 0
R_NET_PNL = 1
R_TOTAL_TRADES = 2
R_WIN_RATE = 3
R_MAX_DD = 4
R_PROFIT_FACTOR = 5
R_NET_PNL_PCT = 6
N_RESULTS = 7


def pack_dataframe(df):
    """Pack OHLCV + precomputed ATR into contiguous float64 array."""
    import talib
    n = len(df)
    data = np.full((n, N_COLS), np.nan, dtype=np.float64)
    data[:, COL_OPEN] = df['open'].values
    data[:, COL_HIGH] = df['high'].values
    data[:, COL_LOW] = df['low'].values
    data[:, COL_CLOSE] = df['close'].values
    data[:, COL_VOLUME] = df['volume'].values
    # Precompute ATR-14 for trailing stops (period not swept)
    h, l, c = df['high'].values, df['low'].values, df['close'].values
    data[:, COL_ATR] = talib.ATR(h, l, c, timeperiod=14)
    return data


def pack_params(resonance_period=8, sma_length=20, sl_pct=2.0, tp_pct=4.0,
                risk_pct=1.5, max_exposure=30.0, trail_rr=0.0, trail_atr=1.5,
                use_atr_stops=0.0, sl_atr=2.0, tp_atr=3.0, phase_offset=0.0):
    """Pack strategy params into float64 array."""
    params = np.zeros(N_PARAMS, dtype=np.float64)
    params[P_RESONANCE_PERIOD] = float(resonance_period)
    params[P_SMA_LENGTH] = float(sma_length)
    params[P_SL_PCT] = sl_pct
    params[P_TP_PCT] = tp_pct
    params[P_RISK_PCT] = risk_pct
    params[P_MAX_EXPOSURE] = max_exposure
    params[P_TRAIL_ACTIVATION_RR] = trail_rr
    params[P_TRAIL_ATR_MULT] = trail_atr
    params[P_USE_ATR_STOPS] = use_atr_stops
    params[P_SL_ATR_MULT] = sl_atr
    params[P_TP_ATR_MULT] = tp_atr
    params[P_PHASE_OFFSET] = phase_offset
    return params


#  CUDA Kernel 
KERNEL_CODE = r'''
extern "C" __global__ void resonance_backtest(
    const double* __restrict__ data,    // (n_bars, 6) row-major
    int n_bars,
    const double* __restrict__ params,  // (n_configs, 12)
    double* __restrict__ results,       // (n_configs, 7)
    int n_configs,
    double starting_bal,
    double cost_pct
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_configs) return;

    // Load params
    const double* p = params + tid * 12;
    int    resonance_period = (int)p[0];
    int    sma_length       = (int)p[1];
    double sl_pct           = p[2];
    double tp_pct           = p[3];
    double risk_pct         = p[4];
    double max_exposure     = p[5];
    double trail_rr         = p[6];
    double trail_atr_mult   = p[7];
    double use_atr_stops    = p[8];
    double sl_atr_mult      = p[9];
    double tp_atr_mult      = p[10];
    double phase_offset     = p[11];

    if (resonance_period < 2) resonance_period = 2;
    if (sma_length < 2) sma_length = 2;

    double balance = starting_bal;
    double peak_balance = starting_bal;
    double max_dd = 0.0;
    int    total_trades = 0, winners = 0;
    double gross_profit = 0.0, gross_loss = 0.0;
    double ret_sum = 0.0, ret_sq_sum = 0.0;

    // Position state
    bool   in_pos = false;
    int    pos_side = 0;       // 1=LONG, -1=SHORT
    double pos_entry = 0, pos_qty = 0, pos_sl = 0, pos_tp = 0;
    double pos_orig_sl = 0;
    double pos_highest = 0, pos_lowest = 0;
    bool   pos_trail_active = false;
    double pos_trail_stop = 0;

    // Previous sine value for crossover detection
    double prev_sine = 0.0;

    double two_pi = 6.28318530717958647692;
    double omega = two_pi / (double)resonance_period;

    // Start after enough bars for SMA
    int start_bar = sma_length + 1;
    if (start_bar < 50) start_bar = 50;

    for (int i = start_bar; i < n_bars; i++) {
        const double* row = data + i * 6;
        double high_v  = row[1];
        double low_v   = row[2];
        double close_v = row[3];
        double atr_v   = row[5];

        if (isnan(close_v)) continue;

        //  Compute SMA(close, sma_length) 
        double sma_sum = 0.0;
        int sma_count = 0;
        for (int j = i - sma_length + 1; j <= i; j++) {
            double cv = data[j * 6 + 3];  // close
            if (!isnan(cv)) {
                sma_sum += cv;
                sma_count++;
            }
        }
        if (sma_count == 0) continue;
        double sma = sma_sum / (double)sma_count;

        //  Compute resonance sine 
        double sine = sin(omega * (double)i + phase_offset);

        // Trend filter
        bool uptrend = close_v > sma;
        bool downtrend = close_v < sma;

        // Crossover detection
        bool cross_above = (prev_sine <= 0.0) && (sine > 0.0);
        bool cross_below = (prev_sine >= 0.0) && (sine < 0.0);
        prev_sine = sine;

        double price = close_v;

        //  Check position exit 
        if (in_pos) {
            // Update trailing
            if (trail_rr > 0.0 && !isnan(atr_v) && atr_v > 0.0) {
                if (pos_side == 1) {
                    if (high_v > pos_highest) pos_highest = high_v;
                    double denom = pos_entry - pos_orig_sl;
                    double rr = (denom != 0.0) ? (price - pos_entry) / denom : 0.0;
                    if (rr >= trail_rr && !pos_trail_active) pos_trail_active = true;
                    if (pos_trail_active) {
                        double nt = pos_highest - atr_v * trail_atr_mult;
                        if (nt > pos_trail_stop) pos_trail_stop = nt;
                    }
                } else {
                    if (low_v < pos_lowest) pos_lowest = low_v;
                    double denom = pos_orig_sl - pos_entry;
                    double rr = (denom != 0.0) ? (pos_entry - price) / denom : 0.0;
                    if (rr >= trail_rr && !pos_trail_active) pos_trail_active = true;
                    if (pos_trail_active) {
                        double nt = pos_lowest + atr_v * trail_atr_mult;
                        if (nt < pos_trail_stop) pos_trail_stop = nt;
                    }
                }
            }

            double exit_price = 0.0;
            bool exited = false;

            if (pos_side == 1) {
                if (low_v <= pos_sl)                                        { exit_price = pos_sl;         exited = true; }
                else if (pos_trail_active && low_v <= pos_trail_stop)       { exit_price = pos_trail_stop; exited = true; }
                else if (high_v >= pos_tp)                                  { exit_price = pos_tp;         exited = true; }
            } else {
                if (high_v >= pos_sl)                                       { exit_price = pos_sl;         exited = true; }
                else if (pos_trail_active && high_v >= pos_trail_stop)      { exit_price = pos_trail_stop; exited = true; }
                else if (low_v <= pos_tp)                                   { exit_price = pos_tp;         exited = true; }
            }

            if (exited) {
                double pnl;
                if (pos_side == 1)
                    pnl = (exit_price - pos_entry) * pos_qty - (pos_entry + exit_price) * pos_qty * cost_pct;
                else
                    pnl = (pos_entry - exit_price) * pos_qty - (pos_entry + exit_price) * pos_qty * cost_pct;

                balance += pnl;
                double ret = pnl / starting_bal;
                ret_sum += ret;
                ret_sq_sum += ret * ret;
                total_trades++;
                if (pnl > 0) { winners++; gross_profit += pnl; }
                else          { gross_loss += (-pnl); }
                in_pos = false;
                if (balance > peak_balance) peak_balance = balance;
                double dd = (peak_balance - balance) / peak_balance * 100.0;
                if (dd > max_dd) max_dd = dd;
            }
            continue;
        }

        //  Entry signals 
        int signal = 0;
        if (cross_above && uptrend)   signal = 1;   // LONG
        if (cross_below && downtrend) signal = -1;   // SHORT

        if (signal == 0) continue;

        //  Compute SL / TP 
        double sl_v, tp_v;
        if (use_atr_stops > 0.5 && !isnan(atr_v) && atr_v > 0.0) {
            // ATR-based stops
            if (signal == 1) {
                sl_v = price - atr_v * sl_atr_mult;
                tp_v = price + atr_v * tp_atr_mult;
            } else {
                sl_v = price + atr_v * sl_atr_mult;
                tp_v = price - atr_v * tp_atr_mult;
            }
        } else {
            // Percentage-based stops (original Pine Script style)
            if (signal == 1) {
                sl_v = price * (1.0 - sl_pct / 100.0);
                tp_v = price * (1.0 + tp_pct / 100.0);
            } else {
                sl_v = price * (1.0 + sl_pct / 100.0);
                tp_v = price * (1.0 - tp_pct / 100.0);
            }
        }

        //  Position sizing 
        double risk_amount = balance * (risk_pct / 100.0);
        double sl_dist = fabs(price - sl_v);
        if (sl_dist == 0.0) continue;
        double qty = risk_amount / sl_dist;
        double max_qty = (balance * max_exposure / 100.0) / price;
        if (qty > max_qty) qty = max_qty;
        if (qty * price < 10.0) continue;

        in_pos = true;
        pos_side = signal;
        pos_entry = price;
        pos_qty = qty;
        pos_sl = sl_v;
        pos_tp = tp_v;
        pos_orig_sl = sl_v;
        pos_highest = price;
        pos_lowest = price;
        pos_trail_active = false;
        pos_trail_stop = (signal == 1) ? 0.0 : 1e18;
    }

    //  Metrics 
    double net_pnl = balance - starting_bal;
    double win_rate = (total_trades > 0) ? ((double)winners / total_trades * 100.0) : 0.0;
    double pf = (gross_loss > 0.0) ? (gross_profit / gross_loss) : ((gross_profit > 0) ? 1e6 : 0.0);

    double sharpe = 0.0;
    if (total_trades > 1) {
        double n = (double)total_trades;
        double mean_r = ret_sum / n;
        double var_r = ret_sq_sum / n - mean_r * mean_r;
        if (var_r > 0.0) {
            double std_r = sqrt(var_r);
            double tpd = n / fmax(1.0, (double)n_bars / 288.0);
            double ann = sqrt(365.0 * fmax(1.0, tpd));
            sharpe = (mean_r / std_r) * ann;
        }
    }

    double* r = results + tid * 7;
    r[0] = sharpe;
    r[1] = net_pnl;
    r[2] = (double)total_trades;
    r[3] = win_rate;
    r[4] = max_dd;
    r[5] = pf;
    r[6] = net_pnl / starting_bal * 100.0;
}
'''

KERNEL = cp.RawKernel(KERNEL_CODE, 'resonance_backtest')


#  Sweep Grid 
SWEEP_GRID = {
    'RESONANCE_PERIOD':     [4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 32],
    'SMA_LENGTH':           [10, 14, 20, 30, 50, 100, 200],
    'SL_PCT':               [1.0, 1.5, 2.0, 3.0, 4.0, 5.0],
    'TP_PCT':               [2.0, 3.0, 4.0, 6.0, 8.0, 10.0],
    'RISK_PCT':             [1.0, 1.5, 2.0],
    'TRAIL_ACTIVATION_RR':  [0.0, 1.0, 1.5],       # 0 = no trailing
    'TRAIL_ATR_MULT':       [1.0, 1.5, 2.0],
    'PHASE_OFFSET':         [0.0],                   # can add offsets for alignment tuning
}

SWEEP_KEY_TO_IDX = {
    'RESONANCE_PERIOD':     P_RESONANCE_PERIOD,
    'SMA_LENGTH':           P_SMA_LENGTH,
    'SL_PCT':               P_SL_PCT,
    'TP_PCT':               P_TP_PCT,
    'RISK_PCT':             P_RISK_PCT,
    'TRAIL_ACTIVATION_RR':  P_TRAIL_ACTIVATION_RR,
    'TRAIL_ATR_MULT':       P_TRAIL_ATR_MULT,
    'PHASE_OFFSET':         P_PHASE_OFFSET,
}

# ATR-based stops sweep (alternative grid)
SWEEP_GRID_ATR = {
    'RESONANCE_PERIOD':     [4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 32],
    'SMA_LENGTH':           [10, 14, 20, 30, 50, 100, 200],
    'SL_ATR_MULT':          [1.5, 2.0, 2.5, 3.0, 4.0],
    'TP_ATR_MULT':          [2.0, 3.0, 4.0, 5.0, 6.0],
    'RISK_PCT':             [1.0, 1.5, 2.0],
    'TRAIL_ACTIVATION_RR':  [0.0, 1.0, 1.5],
    'TRAIL_ATR_MULT':       [1.0, 1.5, 2.0],
}

SWEEP_KEY_TO_IDX_ATR = {
    'RESONANCE_PERIOD':     P_RESONANCE_PERIOD,
    'SMA_LENGTH':           P_SMA_LENGTH,
    'SL_ATR_MULT':          P_SL_ATR_MULT,
    'TP_ATR_MULT':          P_TP_ATR_MULT,
    'RISK_PCT':             P_RISK_PCT,
    'TRAIL_ACTIVATION_RR':  P_TRAIL_ACTIVATION_RR,
    'TRAIL_ATR_MULT':       P_TRAIL_ATR_MULT,
}


def build_param_grid(base_params, grid, key_to_idx):
    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    combos = list(itertools.product(*values))
    n = len(combos)
    all_params = np.tile(base_params, (n, 1))
    for i, combo in enumerate(combos):
        for j, key in enumerate(keys):
            all_params[i, key_to_idx[key]] = combo[j]
    return all_params, keys, combos


def run_gpu_sweep(symbol_data_list, base_params, grid, key_to_idx, top_n=10):
    all_params, keys, combos = build_param_grid(base_params, grid, key_to_idx)
    n_configs = len(combos)
    cost_pct = (COMMISSION_PCT + SLIPPAGE_PCT) / 100.0
    n_sym = len(symbol_data_list)

    print(f'\nGPU CUDA sweep: {n_configs:,} configs x {n_sym} symbols')
    print(f'Sweep dims: {" x ".join(f"{k}({len(grid[k])})" for k in keys)}')

    # Warm up kernel
    print('Compiling CUDA kernel...', end=' ', flush=True)
    tiny = cp.zeros((10, N_COLS), dtype=cp.float64)
    tp = cp.zeros((1, N_PARAMS), dtype=cp.float64)
    tr = cp.zeros((1, N_RESULTS), dtype=cp.float64)
    KERNEL((1,), (1,), (tiny, cp.int32(10), tp, tr, cp.int32(1),
                         cp.float64(10000), cp.float64(0.0006)))
    cp.cuda.Stream.null.synchronize()
    print('done.')

    d_params = cp.asarray(all_params)
    combined_results = np.zeros((n_configs, N_RESULTS), dtype=np.float64)

    threads = 256
    blocks = (n_configs + threads - 1) // threads

    t0 = time.perf_counter()

    for sym_name, data in symbol_data_list:
        n_bars = data.shape[0]
        d_data = cp.asarray(data)
        d_results = cp.zeros((n_configs, N_RESULTS), dtype=cp.float64)

        KERNEL(
            (blocks,), (threads,),
            (d_data, cp.int32(n_bars), d_params, d_results, cp.int32(n_configs),
             cp.float64(STARTING_BALANCE), cp.float64(cost_pct))
        )
        cp.cuda.Stream.null.synchronize()

        sym_results = d_results.get()
        combined_results[:, R_NET_PNL] += sym_results[:, R_NET_PNL]
        combined_results[:, R_TOTAL_TRADES] += sym_results[:, R_TOTAL_TRADES]
        combined_results[:, R_MAX_DD] = np.maximum(combined_results[:, R_MAX_DD], sym_results[:, R_MAX_DD])
        combined_results[:, R_SHARPE] = np.maximum(combined_results[:, R_SHARPE], sym_results[:, R_SHARPE])
        combined_results[:, R_WIN_RATE] += sym_results[:, R_WIN_RATE]
        combined_results[:, R_PROFIT_FACTOR] = np.maximum(combined_results[:, R_PROFIT_FACTOR], sym_results[:, R_PROFIT_FACTOR])
        print(f'  {sym_name} done')

    combined_results[:, R_WIN_RATE] /= n_sym
    combined_results[:, R_NET_PNL_PCT] = combined_results[:, R_NET_PNL] / STARTING_BALANCE * 100.0

    elapsed = time.perf_counter() - t0
    rate = n_configs * n_sym / elapsed
    print(f'Completed in {elapsed:.1f}s ({rate:,.0f} backtests/sec)')

    #  Composite scoring (prevents overfitting to single metric) 
    # Normalize each metric to 0-100 range, then weight
    sharpes = combined_results[:, R_SHARPE]
    pfs = combined_results[:, R_PROFIT_FACTOR]
    wrs = combined_results[:, R_WIN_RATE]
    dds = combined_results[:, R_MAX_DD]
    trades = combined_results[:, R_TOTAL_TRADES]

    def norm(arr):
        mn, mx = np.nanmin(arr), np.nanmax(arr)
        if mx == mn:
            return np.zeros_like(arr)
        return (arr - mn) / (mx - mn) * 100

    composite = (
        norm(sharpes) * 0.30 +
        norm(pfs) * 0.25 +
        norm(wrs) * 0.20 +
        norm(-dds) * 0.15 +   # lower DD is better
        norm(trades) * 0.10   # more trades = more statistical confidence
    )

    # Filter: minimum viable
    valid = (
        (combined_results[:, R_TOTAL_TRADES] > 10) &
        (combined_results[:, R_MAX_DD] < 25.0) &
        (combined_results[:, R_NET_PNL] > -STARTING_BALANCE * 0.5)  # not blown up
    )
    n_valid = np.sum(valid)
    print(f'\nViable configs: {n_valid:,} / {n_configs:,}')

    if n_valid == 0:
        print('No viable configurations found.')
        return None, combined_results, combos, keys

    valid_idx = np.where(valid)[0]
    scores = composite[valid_idx]
    top_idx = valid_idx[np.argsort(-scores)[:top_n]]

    print(f'\n{"Rank":<5} {"Score":>6} {"Sharpe":>8} {"PnL":>10} {"WR%":>6} {"DD%":>6} {"Trades":>7} {"PF":>6}  Params')
    print('-' * 120)

    for rank, idx in enumerate(top_idx, 1):
        r = combined_results[idx]
        combo = combos[idx]
        param_str = ', '.join(f'{keys[j]}={combo[j]}' for j in range(len(keys)))
        print(f'{rank:<5} {composite[idx]:>6.1f} {r[R_SHARPE]:>8.2f} {r[R_NET_PNL]:>10.2f} {r[R_WIN_RATE]:>6.1f} '
              f'{r[R_MAX_DD]:>6.2f} {r[R_TOTAL_TRADES]:>7.0f} {r[R_PROFIT_FACTOR]:>6.2f}  {param_str}')

    best_idx = top_idx[0]
    best_combo = combos[best_idx]
    best_result = combined_results[best_idx]

    print(f'\n{"="*70}')
    print(f'BEST CONFIG (Composite Score {composite[best_idx]:.1f})')
    print(f'{"="*70}')
    for j, key in enumerate(keys):
        print(f'  {key:<30} = {best_combo[j]}')

    print(f'\n  Sharpe:        {best_result[R_SHARPE]:.4f}')
    print(f'  Net PnL:       ${best_result[R_NET_PNL]:,.2f} ({best_result[R_NET_PNL_PCT]:+.2f}%)')
    print(f'  Total Trades:  {int(best_result[R_TOTAL_TRADES])}')
    print(f'  Win Rate:      {best_result[R_WIN_RATE]:.1f}%')
    print(f'  Max DD:        {best_result[R_MAX_DD]:.2f}%')
    print(f'  Profit Factor: {best_result[R_PROFIT_FACTOR]:.2f}')

    print('\n---')
    print(f'sharpe:          {best_result[R_SHARPE]:.6f}')
    print(f'net_pnl:         {best_result[R_NET_PNL]:.2f}')
    print(f'net_pnl_pct:     {best_result[R_NET_PNL_PCT]:.2f}')
    print(f'total_trades:    {int(best_result[R_TOTAL_TRADES])}')
    print(f'avg_win_rate:    {best_result[R_WIN_RATE]:.1f}')
    print(f'worst_dd_pct:    {best_result[R_MAX_DD]:.2f}')
    print(f'profit_factor:   {best_result[R_PROFIT_FACTOR]:.2f}')

    return best_combo, combined_results, combos, keys


def run_single(symbol_data_list, params):
    cost_pct = (COMMISSION_PCT + SLIPPAGE_PCT) / 100.0
    all_params = params.reshape(1, -1)
    d_params = cp.asarray(all_params)

    print('Running single Resonance Cycles backtest on GPU...')
    t0 = time.perf_counter()

    combined_pnl = 0.0
    combined_trades = 0
    best_sharpe = 0.0
    worst_dd = 0.0
    wr_sum = 0.0
    best_pf = 0.0

    for sym_name, data in symbol_data_list:
        n_bars = data.shape[0]
        d_data = cp.asarray(data)
        d_results = cp.zeros((1, N_RESULTS), dtype=cp.float64)

        KERNEL(
            (1,), (1,),
            (d_data, cp.int32(n_bars), d_params, d_results, cp.int32(1),
             cp.float64(STARTING_BALANCE), cp.float64(cost_pct))
        )
        cp.cuda.Stream.null.synchronize()
        r = d_results.get()[0]

        combined_pnl += r[R_NET_PNL]
        combined_trades += int(r[R_TOTAL_TRADES])
        if r[R_SHARPE] > best_sharpe: best_sharpe = r[R_SHARPE]
        if r[R_MAX_DD] > worst_dd: worst_dd = r[R_MAX_DD]
        wr_sum += r[R_WIN_RATE]
        if r[R_PROFIT_FACTOR] > best_pf: best_pf = r[R_PROFIT_FACTOR]

        print(f'\n{sym_name}:')
        print(f'  Trades: {int(r[R_TOTAL_TRADES])}')
        print(f'  Win Rate: {r[R_WIN_RATE]:.1f}%')
        print(f'  Net PnL: ${r[R_NET_PNL]:,.2f} ({r[R_NET_PNL_PCT]:+.2f}%)')
        print(f'  Sharpe: {r[R_SHARPE]:.2f}')
        print(f'  Profit Factor: {r[R_PROFIT_FACTOR]:.2f}')
        print(f'  Max DD: {r[R_MAX_DD]:.2f}%')

    elapsed = time.perf_counter() - t0
    n_sym = len(symbol_data_list)
    avg_wr = wr_sum / n_sym
    pnl_pct = combined_pnl / STARTING_BALANCE * 100.0

    print(f'\n{"="*70}')
    print(f'COMBINED RESULTS  (GPU: {elapsed:.2f}s)')
    print(f'{"="*70}')
    print(f'  Total Trades:    {combined_trades}')
    print(f'  Combined PnL:    ${combined_pnl:,.2f} ({pnl_pct:+.2f}%)')
    print(f'  Best Sharpe:     {best_sharpe:.2f}')
    print(f'  Worst DD:        {worst_dd:.2f}%')
    print(f'  Avg Win Rate:    {avg_wr:.1f}%')

    print('\n---')
    print(f'sharpe:          {best_sharpe:.6f}')
    print(f'net_pnl:         {combined_pnl:.2f}')
    print(f'net_pnl_pct:     {pnl_pct:.2f}')
    print(f'total_trades:    {combined_trades}')
    print(f'avg_win_rate:    {avg_wr:.1f}')
    print(f'worst_dd_pct:    {worst_dd:.2f}')
    print(f'profit_factor:   {best_pf:.2f}')


def main():
    parser = argparse.ArgumentParser(description='Resonance Cycles -- GPU CUDA Backtest')
    parser.add_argument('--days', type=int, default=365, help='Days of historical data')
    parser.add_argument('--tf', type=str, default='5m', help='Timeframe (5m, 15m, 1h, 4h, 6h)')
    parser.add_argument('--symbol', type=str, default=None, help='Single symbol override')
    parser.add_argument('--symbols', nargs='+', default=None, help='Multiple symbols')
    parser.add_argument('--sweep', action='store_true', help='Run full GPU parameter sweep')
    parser.add_argument('--atr-stops', action='store_true', help='Sweep ATR-based stops instead of %')
    parser.add_argument('--top', type=int, default=20, help='Show top N results')
    # Single-run param overrides
    parser.add_argument('--period', type=int, default=8, help='Resonance period')
    parser.add_argument('--sma', type=int, default=20, help='SMA length')
    parser.add_argument('--sl', type=float, default=2.0, help='Stop loss %%')
    parser.add_argument('--tp', type=float, default=4.0, help='Take profit %%')
    args = parser.parse_args()

    default_symbols = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT']
    if args.symbol:
        symbols = [args.symbol]
    elif args.symbols:
        symbols = args.symbols
    else:
        symbols = default_symbols

    vram_free = cp.cuda.runtime.memGetInfo()[0] // 1024**2
    print(f'Resonance Cycles Backtest | {args.tf} | {args.days}d | {len(symbols)} symbols')
    print(f'GPU CUDA | VRAM free: {vram_free} MB')
    print('-' * 70)

    # Fetch and pack data
    symbol_data_list = []
    for symbol in symbols:
        df = fetch_candles(symbol, args.tf, args.days)
        data = pack_dataframe(df)
        symbol_data_list.append((symbol, data))
        print(f'  {symbol}: {len(df)} bars')

    if args.sweep:
        if args.atr_stops:
            base = pack_params(use_atr_stops=1.0)
            grid = SWEEP_GRID_ATR
            key_to_idx = SWEEP_KEY_TO_IDX_ATR
            print('\nSweep mode: ATR-based stops')
        else:
            base = pack_params()
            grid = SWEEP_GRID
            key_to_idx = SWEEP_KEY_TO_IDX
            print('\nSweep mode: percentage-based stops')

        run_gpu_sweep(symbol_data_list, base, grid, key_to_idx, args.top)
    else:
        params = pack_params(
            resonance_period=args.period,
            sma_length=args.sma,
            sl_pct=args.sl,
            tp_pct=args.tp,
        )
        run_single(symbol_data_list, params)


if __name__ == '__main__':
    main()
