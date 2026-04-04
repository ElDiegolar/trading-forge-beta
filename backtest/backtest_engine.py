"""
Adaptive Scalper — Backtest Engine (DO NOT MODIFY)

This is the fixed evaluation harness. The autoresearch agent does NOT touch
this file. It downloads historical data, runs the strategy with parameters
from strategy_params.py, and outputs standardized metrics.

Usage:
    python backtest_engine.py              # run backtest with current params
    python backtest_engine.py --days 90    # backtest on 90 days
    python backtest_engine.py --days 30    # shorter test for quick iteration
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import ccxt
import numpy as np
import pandas as pd

try:
    import talib
except ImportError:
    print('ERROR: TA-Lib required. Install with: pip install TA-Lib')
    sys.exit(1)

# ── Fixed constants (do not change) ──────────────────────────────
CACHE_DIR = Path('.bt_cache')
CACHE_DIR.mkdir(exist_ok=True)
COMMISSION_PCT = 0.04  # 0.04% per side (Binance futures maker)
SLIPPAGE_PCT = 0.02    # 0.02% simulated slippage per side
STARTING_BALANCE = 10_000.0


# ── Data Models ──────────────────────────────────────────────────
@dataclass
class BacktestTrade:
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    quantity: float
    pnl: float
    entry_time: str
    exit_time: str
    exit_reason: str
    mode: str


@dataclass
class BacktestResult:
    sharpe: float = 0.0
    net_pnl: float = 0.0
    net_pnl_pct: float = 0.0
    total_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    max_drawdown_pct: float = 0.0
    avg_trade_pnl: float = 0.0
    avg_winner: float = 0.0
    avg_loser: float = 0.0
    long_trades: int = 0
    short_trades: int = 0
    long_win_rate: float = 0.0
    short_win_rate: float = 0.0
    calmar: float = 0.0
    trades: List[BacktestTrade] = field(default_factory=list)


# ── Data Download & Caching ──────────────────────────────────────
def fetch_candles(symbol: str, timeframe: str, days: int) -> pd.DataFrame:
    """Fetch historical candles from Binance, with local file cache."""
    cache_key = f'{symbol.replace("/", "_")}_{timeframe}_{days}d'
    cache_file = CACHE_DIR / f'{cache_key}.csv'

    # Use cache if fresh (less than 24 hours old)
    if cache_file.exists():
        age_hours = (time.time() - cache_file.stat().st_mtime) / 3600
        if age_hours < 24:
            df = pd.read_csv(cache_file, index_col='timestamp', parse_dates=True)
            return df

    print(f'  Downloading {symbol} {timeframe} x {days}d...', end=' ', flush=True)
    exchange = ccxt.binance({'options': {'defaultType': 'future'}, 'enableRateLimit': True})
    exchange.load_markets()

    all_candles = []
    since = exchange.milliseconds() - days * 24 * 60 * 60 * 1000
    limit = 1000

    while True:
        candles = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
        if not candles:
            break
        all_candles.extend(candles)
        since = candles[-1][0] + 1
        if len(candles) < limit:
            break

    df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df.set_index('timestamp', inplace=True)
    df = df.astype(float)
    df.to_csv(cache_file)
    print(f'{len(df)} candles')
    return df


# ── Indicator Computation ────────────────────────────────────────
def compute_indicators(df: pd.DataFrame, p) -> pd.DataFrame:
    """Compute all indicators using params from strategy_params module `p`."""
    high = df['high'].values
    low = df['low'].values
    close = df['close'].values
    volume = df['volume'].values

    # RSI
    df['rsi'] = talib.RSI(close, timeperiod=p.RSI_PERIOD)

    # MACD
    macd, signal, hist = talib.MACD(close, fastperiod=p.MACD_FAST, slowperiod=p.MACD_SLOW, signalperiod=p.MACD_SIGNAL)
    df['macd'] = macd
    df['macd_signal'] = signal
    df['macd_hist'] = hist

    # Bollinger Bands
    bb_upper, bb_mid, bb_lower = talib.BBANDS(close, timeperiod=p.BB_PERIOD, nbdevup=p.BB_STD, nbdevdn=p.BB_STD)
    df['bb_upper'] = bb_upper
    df['bb_mid'] = bb_mid
    df['bb_lower'] = bb_lower
    df['bb_bandwidth'] = (bb_upper - bb_lower) / bb_mid
    df['bb_bw_pctile'] = df['bb_bandwidth'].rolling(100, min_periods=20).rank(pct=True) * 100

    # Keltner Channels
    kc_mid = talib.EMA(close, timeperiod=p.KC_PERIOD)
    kc_atr = talib.ATR(high, low, close, timeperiod=p.KC_PERIOD)
    df['kc_upper'] = kc_mid + p.KC_ATR_MULT * kc_atr
    df['kc_lower'] = kc_mid - p.KC_ATR_MULT * kc_atr

    # Squeeze
    df['squeeze_on'] = (df['bb_upper'] < df['kc_upper']) & (df['bb_lower'] > df['kc_lower'])

    # ADX
    df['adx'] = talib.ADX(high, low, close, timeperiod=p.ADX_PERIOD)

    # ATR
    df['atr'] = talib.ATR(high, low, close, timeperiod=p.ATR_PERIOD)

    # EMAs
    df['ema_fast'] = talib.EMA(close, timeperiod=p.EMA_FAST)
    df['ema_slow'] = talib.EMA(close, timeperiod=p.EMA_SLOW)

    # Rolling VWAP with SD bands
    typical_price = (df['high'] + df['low'] + df['close']) / 3.0
    tp_vol = typical_price * df['volume']
    w = p.VWAP_ROLLING_WINDOW
    vol_sum = df['volume'].rolling(w, min_periods=1).sum()
    vwap = tp_vol.rolling(w, min_periods=1).sum() / vol_sum
    vwap_var = ((typical_price ** 2 * df['volume']).rolling(w, min_periods=1).sum() / vol_sum) - vwap ** 2
    vwap_std = np.sqrt(vwap_var.clip(lower=0))
    df['vwap'] = vwap
    df['vwap_upper'] = vwap + p.VWAP_SD_MULT * vwap_std
    df['vwap_lower'] = vwap - p.VWAP_SD_MULT * vwap_std

    # Volume SMA
    df['vol_sma'] = talib.SMA(volume, timeperiod=p.VOLUME_SMA_PERIOD)

    return df


# ── Signal Generation ────────────────────────────────────────────
def detect_regime(row, p):
    adx = row['adx']
    bb_pct = row['bb_bw_pctile']
    if adx > p.ADX_TREND_THRESHOLD and bb_pct > p.BB_BW_TREND_PERCENTILE:
        return 'TRENDING'
    elif adx < p.ADX_RANGE_THRESHOLD and bb_pct < p.BB_BW_TREND_PERCENTILE:
        return 'RANGING'
    return 'NEUTRAL'


def check_mean_reversion(row, prev_row, p):
    """Check for mean reversion signal. Returns 'LONG', 'SHORT', or None."""
    close = row['close']
    rsi = row['rsi']
    vol = row['volume']
    vol_sma = row['vol_sma']
    vol_ok = vol_sma > 0 and (vol / vol_sma) >= p.MR_VOLUME_SPIKE_MULT

    # Long: price at/below VWAP lower + RSI oversold + BB lower
    if close <= row['vwap_lower'] and rsi < p.RSI_OVERSOLD and close <= row['bb_lower'] and vol_ok:
        return 'LONG'

    # Short: price at/above VWAP upper + RSI overbought + BB upper
    if close >= row['vwap_upper'] and rsi > p.RSI_OVERBOUGHT and close >= row['bb_upper'] and vol_ok:
        return 'SHORT'

    return None


def check_momentum(row, prev_row, p):
    """Check for momentum signal. Returns 'LONG', 'SHORT', or None."""
    squeeze_released = (not row['squeeze_on']) and prev_row['squeeze_on']
    if not squeeze_released:
        return None

    vol = row['volume']
    vol_sma = row['vol_sma']
    vol_ok = vol_sma > 0 and (vol / vol_sma) >= p.MOM_VOLUME_SPIKE_MULT
    if not vol_ok:
        return None

    macd_h = row['macd_hist']
    macd_h_prev = prev_row['macd_hist']

    # Long: MACD histogram positive + rising + EMA alignment
    if macd_h > 0 and macd_h > macd_h_prev and row['ema_fast'] > row['ema_slow']:
        return 'LONG'

    # Short: MACD histogram negative + falling + EMA alignment
    if macd_h < 0 and macd_h < macd_h_prev and row['ema_fast'] < row['ema_slow']:
        return 'SHORT'

    return None


# ── Backtest Engine ──────────────────────────────────────────────
def run_backtest(symbol: str, df: pd.DataFrame, p) -> BacktestResult:
    """Run backtest for a single symbol."""
    result = BacktestResult()
    balance = STARTING_BALANCE
    peak_balance = STARTING_BALANCE
    max_dd = 0.0
    daily_returns = []
    position = None  # dict with entry info

    rows = df.to_dict('records')
    index = df.index.tolist()

    for i in range(max(p.LOOKBACK_BARS, 50), len(rows)):
        row = rows[i]
        prev = rows[i - 1]

        # Skip if indicators not ready
        if np.isnan(row.get('adx', np.nan)) or np.isnan(row.get('atr', np.nan)):
            continue
        if row['atr'] < p.MIN_ATR_FILTER:
            continue

        price = row['close']

        # ── Check existing position for exit ──
        if position is not None:
            side = position['side']
            entry = position['entry_price']
            qty = position['quantity']
            sl = position['sl']
            tp = position['tp']

            # Update trailing stop
            if side == 'LONG':
                position['highest'] = max(position['highest'], row['high'])
                rr = (price - entry) / (entry - position['original_sl']) if entry != position['original_sl'] else 0
                if rr >= p.TRAILING_ACTIVATION_RR and not position['trailing_active']:
                    position['trailing_active'] = True
                if position['trailing_active']:
                    new_trail = position['highest'] - row['atr'] * p.TRAILING_ATR_MULT
                    position['trailing_stop'] = max(position.get('trailing_stop', 0), new_trail)
            else:
                position['lowest'] = min(position['lowest'], row['low'])
                rr = (entry - price) / (position['original_sl'] - entry) if position['original_sl'] != entry else 0
                if rr >= p.TRAILING_ACTIVATION_RR and not position['trailing_active']:
                    position['trailing_active'] = True
                if position['trailing_active']:
                    new_trail = position['lowest'] + row['atr'] * p.TRAILING_ATR_MULT
                    position['trailing_stop'] = min(position.get('trailing_stop', float('inf')), new_trail)

            # Check exit conditions using high/low for intra-bar simulation
            exit_price = None
            exit_reason = None

            if side == 'LONG':
                if row['low'] <= sl:
                    exit_price = sl
                    exit_reason = 'SL_HIT'
                elif position['trailing_active'] and row['low'] <= position.get('trailing_stop', 0):
                    exit_price = position['trailing_stop']
                    exit_reason = 'TRAILING_STOP'
                elif row['high'] >= tp:
                    exit_price = tp
                    exit_reason = 'TP_HIT'
            else:
                if row['high'] >= sl:
                    exit_price = sl
                    exit_reason = 'SL_HIT'
                elif position['trailing_active'] and row['high'] >= position.get('trailing_stop', float('inf')):
                    exit_price = position['trailing_stop']
                    exit_reason = 'TRAILING_STOP'
                elif row['low'] <= tp:
                    exit_price = tp
                    exit_reason = 'TP_HIT'

            if exit_price is not None:
                # Apply commission + slippage
                cost_pct = (COMMISSION_PCT + SLIPPAGE_PCT) / 100
                if side == 'LONG':
                    pnl = (exit_price - entry) * qty - (entry + exit_price) * qty * cost_pct
                else:
                    pnl = (entry - exit_price) * qty - (entry + exit_price) * qty * cost_pct

                balance += pnl
                daily_returns.append(pnl / STARTING_BALANCE)

                result.trades.append(BacktestTrade(
                    symbol=symbol, side=side, entry_price=entry,
                    exit_price=exit_price, quantity=qty, pnl=pnl,
                    entry_time=str(position['entry_time']),
                    exit_time=str(index[i]),
                    exit_reason=exit_reason, mode=position['mode'],
                ))
                position = None

                # Track drawdown
                peak_balance = max(peak_balance, balance)
                dd = (peak_balance - balance) / peak_balance * 100
                max_dd = max(max_dd, dd)

            continue  # don't open new position same bar

        # ── Generate signals ──
        regime = detect_regime(row, p)
        if regime == 'NEUTRAL':
            continue

        signal_side = None
        mode = None
        tp_mult = p.TP_ATR_MULT_MR

        if regime == 'RANGING':
            signal_side = check_mean_reversion(row, prev, p)
            mode = 'MEAN_REV'
            tp_mult = p.TP_ATR_MULT_MR
        elif regime == 'TRENDING':
            signal_side = check_momentum(row, prev, p)
            mode = 'MOMENTUM'
            tp_mult = p.TP_ATR_MULT_MOM

        if signal_side is None:
            continue

        # Calculate stops
        atr = row['atr']
        if signal_side == 'LONG':
            sl = price - atr * p.SL_ATR_MULT
            tp = price + atr * tp_mult
        else:
            sl = price + atr * p.SL_ATR_MULT
            tp = price - atr * tp_mult

        # Position sizing
        risk_amount = balance * (p.RISK_PER_TRADE_PCT / 100)
        sl_dist = abs(price - sl)
        if sl_dist == 0:
            continue
        qty = risk_amount / sl_dist
        max_qty = (balance * p.MAX_EXPOSURE_PCT / 100) / price
        qty = min(qty, max_qty)

        if qty * price < 10:  # minimum notional
            continue

        # Open position
        position = {
            'side': signal_side,
            'entry_price': price,
            'quantity': qty,
            'sl': sl,
            'tp': tp,
            'original_sl': sl,
            'mode': mode,
            'entry_time': index[i],
            'highest': price,
            'lowest': price,
            'trailing_active': False,
            'trailing_stop': 0 if signal_side == 'LONG' else float('inf'),
        }

    # ── Compute final metrics ────────────────────────────────────
    trades = result.trades
    result.total_trades = len(trades)
    result.net_pnl = balance - STARTING_BALANCE
    result.net_pnl_pct = (result.net_pnl / STARTING_BALANCE) * 100
    result.max_drawdown_pct = max_dd

    if trades:
        pnls = [t.pnl for t in trades]
        winners = [p for p in pnls if p > 0]
        losers = [p for p in pnls if p <= 0]
        result.win_rate = (len(winners) / len(trades)) * 100 if trades else 0
        result.avg_trade_pnl = np.mean(pnls)
        result.avg_winner = np.mean(winners) if winners else 0
        result.avg_loser = np.mean(losers) if losers else 0
        gross_profit = sum(winners)
        gross_loss = abs(sum(losers))
        result.profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        longs = [t for t in trades if t.side == 'LONG']
        shorts = [t for t in trades if t.side == 'SHORT']
        result.long_trades = len(longs)
        result.short_trades = len(shorts)
        result.long_win_rate = (len([t for t in longs if t.pnl > 0]) / len(longs) * 100) if longs else 0
        result.short_win_rate = (len([t for t in shorts if t.pnl > 0]) / len(shorts) * 100) if shorts else 0

        # Sharpe (annualized from trade returns)
        if daily_returns and np.std(daily_returns) > 0:
            trades_per_day = result.total_trades / max(1, len(df) / 288)  # 288 = 5m bars per day
            annualization = np.sqrt(365 * max(1, trades_per_day))
            result.sharpe = (np.mean(daily_returns) / np.std(daily_returns)) * annualization
        else:
            result.sharpe = 0.0

        # Calmar
        if result.max_drawdown_pct > 0:
            result.calmar = result.net_pnl_pct / result.max_drawdown_pct
        else:
            result.calmar = float('inf') if result.net_pnl > 0 else 0.0

    return result


# ── Main ─────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Adaptive Scalper Backtest Engine')
    parser.add_argument('--days', type=int, default=90, help='Days of historical data')
    parser.add_argument('--symbol', type=str, default=None, help='Single symbol override')
    args = parser.parse_args()

    # Import strategy params (the agent-modifiable file)
    import strategy_params as p

    symbols = [args.symbol] if args.symbol else p.SYMBOLS
    days = args.days

    print(f'Backtest: {symbols} | {p.TIMEFRAME} | {days}d | Balance: ${STARTING_BALANCE:,.0f}')
    print(f'Params: RSI={p.RSI_PERIOD} MACD={p.MACD_FAST}/{p.MACD_SLOW}/{p.MACD_SIGNAL} '
          f'BB={p.BB_PERIOD}/{p.BB_STD} ADX_trend={p.ADX_TREND_THRESHOLD} ADX_range={p.ADX_RANGE_THRESHOLD}')
    print('-' * 70)

    all_results = []
    combined_pnl = 0
    combined_trades = 0

    for symbol in symbols:
        df = fetch_candles(symbol, p.TIMEFRAME, days)
        df = compute_indicators(df, p)
        result = run_backtest(symbol, df, p)
        all_results.append((symbol, result))
        combined_pnl += result.net_pnl
        combined_trades += result.total_trades

        print(f'\n{symbol}:')
        print(f'  Trades: {result.total_trades} (L:{result.long_trades} S:{result.short_trades})')
        print(f'  Win Rate: {result.win_rate:.1f}% (L:{result.long_win_rate:.1f}% S:{result.short_win_rate:.1f}%)')
        print(f'  Net PnL: ${result.net_pnl:,.2f} ({result.net_pnl_pct:+.2f}%)')
        print(f'  Sharpe: {result.sharpe:.2f}')
        print(f'  Profit Factor: {result.profit_factor:.2f}')
        print(f'  Max DD: {result.max_drawdown_pct:.2f}%')
        print(f'  Calmar: {result.calmar:.2f}')
        print(f'  Avg Trade: ${result.avg_trade_pnl:,.2f}')

    # ── Summary output (machine-readable) ────────────────────────
    combined_pnl_pct = (combined_pnl / STARTING_BALANCE) * 100
    best_sharpe = max(r.sharpe for _, r in all_results) if all_results else 0
    worst_dd = max(r.max_drawdown_pct for _, r in all_results) if all_results else 0
    avg_wr = np.mean([r.win_rate for _, r in all_results]) if all_results else 0

    print('\n' + '=' * 70)
    print('COMBINED RESULTS')
    print('=' * 70)
    print(f'  Total Trades:    {combined_trades}')
    print(f'  Combined PnL:    ${combined_pnl:,.2f} ({combined_pnl_pct:+.2f}%)')
    print(f'  Best Sharpe:     {best_sharpe:.2f}')
    print(f'  Worst DD:        {worst_dd:.2f}%')
    print(f'  Avg Win Rate:    {avg_wr:.1f}%')

    # Machine-readable output for the agent
    print('\n---')
    print(f'sharpe:          {best_sharpe:.6f}')
    print(f'net_pnl:         {combined_pnl:.2f}')
    print(f'net_pnl_pct:     {combined_pnl_pct:.2f}')
    print(f'total_trades:    {combined_trades}')
    print(f'avg_win_rate:    {avg_wr:.1f}')
    print(f'worst_dd_pct:    {worst_dd:.2f}')
    print(f'profit_factor:   {max(r.profit_factor for _, r in all_results) if all_results else 0:.2f}')


if __name__ == '__main__':
    main()
