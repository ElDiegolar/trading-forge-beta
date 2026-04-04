# Best Results — Trading System Discovery Log
## Last updated: 2026-04-04

---

## #1 — sqrt(5) Orchestration, 1h, ADA
- **Sharpe: 5.514** | Return: +5,002,221% | MaxDD: 10.7% | Trades: 1,410
- Constant: sqrt(5) = 2.236 | Periods: 1,2,4,9,20 bars
- Caveat: 1h may have resampling bias

## #2 — sqrt(5) Orchestration, 1h, SOL
- **Sharpe: 5.740** | Return: +46,979,060% | MaxDD: 22.3% | Trades: 1,567
- Highest absolute return of any test

## #3 — sqrt(5) Orchestration, 4h, ETH
- **Sharpe: 3.507** | Return: +5,005,817% | MaxDD: 17.8% | Trades: 680
- Best 4h result

## #4 — sqrt(pi) Orchestration, Daily, BTC (verified)
- **Sharpe: 2.102** | Return: +32,247% | MaxDD: 22.7% | Trades: 127
- **Verified**: 8 coins, out-of-sample (Sharpe 1.58), Monte Carlo 6.4 sigma
- Most trustworthy result — daily is most robust timeframe

## #5 — sqrt(5) Orchestration, Daily, SOL
- **Sharpe: 2.239** | Return: +89,073% | MaxDD: 23.1% | Trades: 68
- Highest daily Sharpe across all coins

## #6 — sqrt(5) Orchestration, Daily, BTC
- **Sharpe: 2.081** | Return: +31,609% | MaxDD: 27.3% | Trades: 98
- Consistent with sqrt(pi) result, different constant

## #7 — Pi Orchestration, Daily, BTC (highest raw return)
- **Sharpe: 1.852** | Return: +43,541% | MaxDD: 34.9% | Trades: 52
- Fewest trades, highest return per trade

## #8 — v10 ML Ensemble + Pullback Entries, 4h, BTC
- **Sharpe: 1.11** | Return: +5,360% | MaxDD: 59.2% | Trades: 128
- XGBoost ML with 69 features + SMA ensemble + 1% pullback limit orders

## #9 — v8 ML Standalone, 4h, BTC (8.6yr validated)
- **Sharpe: 0.97** | Return: +1,807% | MaxDD: 34.9% | Trades: 58
- 69 features: 57 tech + 10 geomagnetic + 2 electromagnetic
- 144 walk-forward folds

## #10 — Macro Sizing D, 4h, BTC
- **Sharpe: 1.05** | Return: +14,534% | MaxDD: 93.6% | Trades: 106
- 2x size when monthly + weekly macro aligned

---

## Key Constants Discovered

| Constant | Value | Best Use | Sharpe Range |
|----------|-------|----------|-------------|
| sqrt(pi) | 1.772 | Most verified, daily | 1.58-2.10 |
| sqrt(5) | 2.236 | Highest OOS estimate | 2.08 IS |
| ln(10) | 2.303 | Similar to sqrt(5) | 2.02 IS |
| pi | 3.142 | Highest raw return | 1.85 IS |
| sqrt(3) | 1.732 | Lowest drawdown (19.3%) | 1.89 IS |

## The Formula

```
Sharpe = 0.0985 × log(timeframe_hours) - 0.0464
R² = 0.9735
```

## Verification Status

| Test | Result |
|------|--------|
| Cross-asset (8 coins) | ALL positive, mean Sharpe 1.81 |
| Out-of-sample (BTC 2021-2026) | Sharpe 1.58, DD 16.5% |
| Monte Carlo (1000 trials) | 6.4 sigma, p < 0.001 |
| Full grid (10 coins × 3 TFs) | 30/30 positive |
