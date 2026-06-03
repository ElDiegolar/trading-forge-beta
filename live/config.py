"""
Adaptive Scalper — Configuration
"""
from dataclasses import dataclass, field
from typing import List
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass
class ExchangeConfig:
    api_key: str = os.getenv('BINANCE_API_KEY', '')
    api_secret: str = os.getenv('BINANCE_API_SECRET', '')
    testnet: bool = os.getenv('BINANCE_TESTNET', 'false').lower() == 'true'


@dataclass
class StrategyConfig:
    # Symbols to trade
    symbols: List[str] = field(default_factory=lambda: ['BTC/USDT', 'ETH/USDT', 'SOL/USDT'])
    timeframe: str = '5m'
    htf_timeframe: str = '15m'  # higher timeframe confirmation

    # Indicator params (synced with baseline strategy_params.py)
    rsi_period: int = 14
    rsi_oversold: int = 35
    rsi_overbought: int = 62
    macd_fast: int = 10
    macd_slow: int = 21
    macd_signal: int = 7
    bb_period: int = 20
    bb_std: float = 2.2
    kc_period: int = 20
    kc_atr_mult: float = 1.5
    adx_period: int = 14
    atr_period: int = 14
    ema_fast: int = 12
    ema_slow: int = 26
    vwap_rolling_window: int = 144  # 144 x 5m = 12 hours
    vwap_sd_mult: float = 1.5

    # Regime thresholds
    adx_trend_thresh: float = 25.0
    adx_range_thresh: float = 20.0
    bb_squeeze_pctile: float = 20.0
    bb_bw_trend_pctile: float = 20.0  # BB bandwidth above this = expanding

    # Volume filter
    vol_spike_mult: float = 1.2  # MR volume filter
    mom_vol_spike_mult: float = 1.8  # momentum volume filter

    # Candle history
    lookback: int = 200


@dataclass
class RiskConfig:
    # Position sizing
    risk_per_trade_pct: float = 1.5
    # max_positions lifted 3→5 (2026-06-03) per team finding #53. Backtest:
    # +36% APR, Calmar flat (3.05→3.52 improves slightly), WF 5/6 years positive.
    # Can step to 8 (+90% APR) but WF drops to 4/6 (2022 fails). Step gently.
    max_positions: int = 5
    max_exposure_pct: float = 30.0

    # Stops (synced with baseline strategy_params.py)
    sl_atr_mult: float = 3.0
    tp_atr_mult_mr: float = 1.5   # mean reversion TP
    tp_atr_mult_mom: float = 2.5  # momentum TP
    trailing_activation_rr: float = 1.5
    trailing_atr_mult: float = 1.5

    # Circuit breakers
    daily_max_loss_pct: float = 3.0
    weekly_max_loss_pct: float = 7.0
    max_trades_per_day: int = 20

    # Execution
    order_timeout_sec: int = 30  # limit order fill timeout before market fallback
    slippage_tolerance_pct: float = 0.1

    # Moonshot conviction sizing. ACTIVE since 2026-06-02 — derived from
    # godview_moonshot_fingerprint backtest; held-out test (2024-2026) showed
    # +24pp APR / +0.12 Sharpe / Calmar 1.21->1.56 vs flat sizing. When True,
    # RiskManager multiplies position size by signal.conviction (clamped to
    # [1.0, conviction_max_multiplier]). Set False to revert to flat sizing.
    conviction_sizing: bool = True
    conviction_max_multiplier: float = 2.0


@dataclass
class AppConfig:
    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    paper_mode: bool = True
    starting_balance: float = 10000.0
    refresh_rate: float = 1.0  # dashboard refresh in seconds

    @property
    def strategy_version(self) -> str:
        try:
            import strategy_params as sp
            return f'{sp.STRATEGY_NAME} {sp.STRATEGY_VERSION} [{sp.STRATEGY_TAG}]'
        except Exception:
            return 'unknown'
