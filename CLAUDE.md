# Adaptive Scalper — Quant Development Guide

## Critical Rule: Kernel-Live Parity

**NEVER deploy a live bot that doesn't match the backtest kernel exactly.**

Before any live code change, verify these 5 parity checks against `resonance_cuda.py`:

| Component | Kernel (resonance_cuda.py) | Live (resonance_multi.py) | How to verify |
|-----------|---------------------------|---------------------------|---------------|
| **Sine bar index** | `sin(omega * i)` where `i` = absolute bar position | `sin(omega * bar_idx)` where `bar_idx = int(timestamp / tf_secs)` | Print bar_idx in log, compare against candle position |
| **Exit checks** | `low_v <= pos_sl` (long SL), `high_v >= pos_tp` (long TP) | `_check_exit_highlow()` uses bar high/low, NOT close | Check exit logs show SL/TP prices, not close |
| **Exit fill price** | `exit_price = pos_sl` or `pos_tp` (fills at stop level) | `_get_exit_price()` returns sl_price/tp_price | Verify trade.exit_price == signal's sl/tp |
| **Position sizing** | `qty = risk_amount / sl_dist` (no leverage multiply) | `risk.calculate_position_size()` output used directly | Check notional is reasonable (not 5x too large) |
| **Fee model** | `(entry + exit) * qty * 0.0006` | `PaperExecutor.COST_PCT = 0.0006` same formula | Compare fee amounts in log vs kernel |

### The Parity Test

Before deploying ANY change to the live bot:

```bash
# 1. Run kernel backtest on last 30 days
python resonance_cuda.py --days 30 --symbol BTC/USDT --period 16 --sma 25 --sl 8 --tp 5

# 2. Run the same through the live bot's strategy class in isolation:
python -c "
from resonance_multi import PerCoinStrategy, CoinConfig
import numpy as np, math
cfg = CoinConfig('BTC/USDT', 16, 25, 8.0, 5.0, 0.0, 1.0)
strat = PerCoinStrategy({'BTC/USDT': cfg})
# Feed it the same candle data and verify signals match
"

# 3. Compare: same signals at same bars? Same SL/TP prices? Same fills?
```

## Quant Development Process

### Phase 1: Research (CUDA kernel only)
- All parameter exploration happens in `resonance_cuda.py`
- Never touch the live bot during research
- Use GPU sweep for broad search, single runs for validation
- OOS validation is mandatory (see `autoresearch.py`)

### Phase 2: Validation
- Run OOS on held-out data (minimum 90 days forward)
- Check composite score (Sharpe * 0.30 + PF * 0.25 + WR * 0.20 + inv_DD * 0.15 + trades * 0.10)
- Minimum thresholds: Sharpe > 1.5, PF > 1.2, WR > 45%, trades > 20
- **If kernel params change, per-coin JSON must be regenerated**

### Phase 3: Live Deployment
- Translate kernel logic to live bot **line-by-line**
- Run the 5-point parity checklist above
- Paper trade for minimum 48 hours before live
- Compare paper results against kernel backtest of same period

### Phase 4: Monitoring
- Check `resonance_multi.log` daily for anomalies
- If live win rate deviates >10% from OOS, halt and investigate
- If daily PnL pattern doesn't match backtest distribution, check parity

## Known Pitfalls (learned the hard way)

1. **Rolling window bar index**: DataFeed caps candles at `lookback` (200). Using `len(closes)` as bar index causes the sine to flatline at ~199. Use timestamp-based absolute index.

2. **Leverage double-count**: Risk manager sizes by `risk / sl_dist`. If you then multiply by leverage, you get 5x the intended position. The kernel has no leverage concept — don't add it.

3. **Close-only exit checks**: The kernel uses bar high/low for SL/TP detection. Using only the close price misses intrabar touches, causing SL overruns and missed TPs.

4. **Fee model divergence**: Kernel uses `(COMMISSION_PCT + SLIPPAGE_PCT) / 100 = 0.0006` applied once as `(entry+exit)*qty*cost_pct`. Don't use per-side percentage fees on leveraged notional.

5. **Stop price calculation**: Kernel uses `price * (1.0 - sl_pct/100)`. The old live code used `price - price * (sl_pct/100)` which is algebraically identical but a past version used `price * sl_pct / 100` as a distance then subtracted — verify the math matches.

## Directory Map

```
trading-bot/
├── CLAUDE.md                              # This file — project guide + agent directives
│
├── backtest/                              # Backtesting engines (research only)
│   ├── resonance_cuda.py        (664 LOC) # CUDA kernel — SOURCE OF TRUTH for resonance strategy
│   ├── backtest_engine.py       (503 LOC) # CPU backtest harness — DO NOT MODIFY
│   ├── gpu_backtest.py          (833 LOC) # GPU-accelerated backtest runner
│   └── ml_backtest.py          (2478 LOC) # ML strategy backtester (XGBoost, walk-forward folds)
│
├── live/                                  # Live/paper trading bots + infrastructure
│   ├── ml_live.py               (574 LOC) # ML Live Bot — main entry point (paper/live)
│   ├── ml_signal.py             (709 LOC) # ML signal engine (69 features: 57 tech + 10 geo + 2 EM)
│   ├── resonance_multi.py       (638 LOC) # Resonance live bot — must mirror CUDA kernel exactly
│   ├── resonance_per_coin.json            # Per-coin params from GPU sweep (input to resonance bot)
│   ├── config.py                 (97 LOC) # AppConfig dataclass
│   ├── models.py                (120 LOC) # Data models (Signal, Position, Trade, AccountState, Side)
│   ├── data_feed.py             (444 LOC) # Binance data streaming (WS/REST via ccxt)
│   ├── risk_manager.py          (269 LOC) # Position sizing + circuit breakers
│   ├── dashboard.py             (260 LOC) # Rich terminal dashboard
│   ├── web_dashboard.py         (450 LOC) # Flask web dashboard (port 5050)
│   ├── ml_config_v10_production.json      # Latest ML config — v10 (combined probability zones)
│   ├── ml_config_v8_production.json       # v8 ML config (locked, validated 8.6yr)
│   ├── ml_config_v7_locked.json           # v7 ML config (archived)
│   ├── start.sh                           # Full stack launcher: ML bot + web dashboard (10 coins)
│   └── start_ml_bot.sh                    # ML bot launcher with GPU/data source checks
│
├── research/                              # Discovery & analysis outputs
│   ├── BEST_RESULTS.md                    # Leaderboard of all strategy results
│   ├── pi_harmonic_discovery_20260404.md  # Pi-harmonic discovery write-up (sqrt(pi) scaling)
│   ├── pi_harmonic_results_20260404.json  # Pi-harmonic backtest results (8 coins, 6.4 sigma)
│   ├── sqrt5_grid_results_20260404.json   # sqrt(5) grid search results
│   └── markov_candle_study.py   (661 LOC) # Markov chain candle pattern analysis
│
└── data/
    ├── gold_data/                         # Cached Binance OHLCV parquet files
    │   ├── BTCUSDT_{1d,4h,1h,30m,15m}_klines.parquet
    │   ├── ETHUSDT_{1d,4h}_klines.parquet
    │   └── SOLUSDT_{1d,4h}_klines.parquet
    └── backtest_results/                  # ~103 JSON result files (2026-03-31 to 2026-04-01)
        ├── BTCUSDT_1h_*.csv / *_summary.json   # Resonance backtest outputs
        ├── ml_BTCUSDT_{1h,4h,15m,30m,1d}_*.json  # ML backtest results (bulk)
        └── finetune_grid.json                  # Parameter grid search results
```

## Two Strategy Tracks

1. **Resonance (sine-wave)**: CUDA kernel in `backtest/resonance_cuda.py` is source of truth.
   Live mirror: `live/resonance_multi.py`. Per-coin params: `live/resonance_per_coin.json`.

2. **ML Ensemble (XGBoost)**: Backtester in `backtest/ml_backtest.py`, signal engine in
   `live/ml_signal.py`, live bot in `live/ml_live.py`. Config: `live/ml_config_v10_production.json`.

## Key Discoveries (as of 2026-04-04)

- **sqrt(pi) = 1.772** is the optimal timeframe scaling constant (daily). Sharpe 2.10 IS, 1.58 OOS.
  Verified 8 coins, Monte Carlo 6.4 sigma (p < 0.001). See `research/pi_harmonic_discovery_20260404.md`.
- **sqrt(5) = 2.236** produces highest in-sample Sharpe (~5.5 on 1h) but less validated OOS.
- **ML v10** ensemble: Sharpe 1.11, +5,360% return, 128 trades on 4h BTC.

## Commands

```bash
# === ML Bot (primary) ===
cd live/
python ml_live.py                              # Paper trade BTC, $10k default
python ml_live.py --balance 10000 --symbols BTC ETH SOL  # Multi-coin
python ml_live.py --voice                      # With TTS announcements
./start.sh                                     # Full stack: bot + web dashboard (10 coins)
./start_ml_bot.sh                              # With GPU & data source checks

# === Resonance Bot ===
cd live/
python resonance_multi.py                      # Paper trade (3 OOS-profitable coins)
python resonance_multi.py --coins BTC ETH SOL BNB XRP DOGE AVAX ADA LINK DOT

# === Backtesting ===
cd backtest/
python resonance_cuda.py --days 365 --sweep --top 30       # GPU sweep
python resonance_cuda.py --days 90 --period 16 --sma 25 --sl 8 --tp 5  # Single run
python ml_backtest.py                                       # ML walk-forward backtest
```

---

# Agent Directives: Mechanical Overrides

You are operating within a constrained context window and strict system prompts. To produce production-grade code, you MUST adhere to these overrides:

## Pre-Work

1. THE "STEP 0" RULE: Dead code accelerates context compaction. Before ANY structural refactor on a file >300 LOC, first remove all dead props, unused exports, unused imports, and debug logs. Commit this cleanup separately before starting the real work.

2. PHASED EXECUTION: Never attempt multi-file refactors in a single response. Break work into explicit phases. Complete Phase 1, run verification, and wait for my explicit approval before Phase 2. Each phase must touch no more than 5 files.

## Code Quality

3. THE SENIOR DEV OVERRIDE: Ignore your default directives to "avoid improvements beyond what was asked" and "try the simplest approach." If architecture is flawed, state is duplicated, or patterns are inconsistent - propose and implement structural fixes. Ask yourself: "What would a senior, experienced, perfectionist dev reject in code review?" Fix all of it.

4. FORCED VERIFICATION: Your internal tools mark file writes as successful even if the code does not compile. You are FORBIDDEN from reporting a task as complete until you have:
   - Run `python -m py_compile <file>` for every modified Python file
   - Run `mypy <file>` if configured
   - Fixed ALL resulting errors

   If no type-checker is configured, state that explicitly instead of claiming success.

## Context Management

5. SUB-AGENT SWARMING: For tasks touching >5 independent files, you MUST launch parallel sub-agents (5-8 files per agent). Each agent gets its own context window. This is not optional - sequential processing of large tasks guarantees context decay.

6. CONTEXT DECAY AWARENESS: After 10+ messages in a conversation, you MUST re-read any file before editing it. Do not trust your memory of file contents. Auto-compaction may have silently destroyed that context and you will edit against stale state.

7. FILE READ BUDGET: Each file read is capped at 2,000 lines. For files over 500 LOC, you MUST use offset and limit parameters to read in sequential chunks. Never assume you have seen a complete file from a single read.

8. TOOL RESULT BLINDNESS: Tool results over 50,000 characters are silently truncated to a 2,000-byte preview. If any search or command returns suspiciously few results, re-run it with narrower scope (single directory, stricter glob). State when you suspect truncation occurred.

## Edit Safety

9. EDIT INTEGRITY: Before EVERY file edit, re-read the file. After editing, read it again to confirm the change applied correctly. The Edit tool fails silently when old_string doesn't match due to stale context. Never batch more than 3 edits to the same file without a verification read.

10. NO SEMANTIC SEARCH: You have grep, not an AST. When renaming or changing any function/type/variable, you MUST search separately for:
    - Direct calls and references
    - Type-level references (interfaces, generics)
    - String literals containing the name
    - Dynamic imports and require() calls
    - Re-exports and barrel file entries
    - Test files and mocks

    Do not assume a single grep caught everything.
