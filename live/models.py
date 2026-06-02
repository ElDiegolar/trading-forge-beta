"""
Adaptive Scalper — Data Models
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import time


class Regime(Enum):
    TRENDING = 'TRENDING'
    RANGING = 'RANGING'
    NEUTRAL = 'NEUTRAL'


class Side(Enum):
    LONG = 'LONG'
    SHORT = 'SHORT'


class SignalMode(Enum):
    MEAN_REVERSION = 'MEAN_REV'
    MOMENTUM = 'MOMENTUM'


@dataclass
class Signal:
    symbol: str
    side: Side
    mode: SignalMode
    strength: float  # 0.0 - 1.0
    entry_price: float
    sl_price: float
    tp_price: float
    atr: float
    regime: Regime
    reasons: list = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    # Moonshot conviction multiplier (1.0 = baseline; up to 2.0 with high
    # conviction). Applied to position size in RiskManager when
    # RiskConfig.conviction_sizing is True. See cascade_signal._compute_conviction.
    conviction: float = 1.0


@dataclass
class Position:
    symbol: str
    side: Side
    entry_price: float
    quantity: float
    sl_price: float
    tp_price: float
    trailing_stop: Optional[float] = None
    trailing_active: bool = False
    entry_time: float = field(default_factory=time.time)
    highest_price: float = 0.0  # for trailing (long)
    lowest_price: float = float('inf')  # for trailing (short)
    unrealized_pnl: float = 0.0
    current_price: float = 0.0
    order_id: Optional[str] = None

    @property
    def is_long(self):
        return self.side == Side.LONG

    def update_pnl(self, current_price):
        self.current_price = current_price
        if self.is_long:
            self.unrealized_pnl = (current_price - self.entry_price) * self.quantity
            self.highest_price = max(self.highest_price, current_price)
        else:
            self.unrealized_pnl = (self.entry_price - current_price) * self.quantity
            self.lowest_price = min(self.lowest_price, current_price)


@dataclass
class Trade:
    symbol: str
    side: Side
    entry_price: float
    exit_price: float
    quantity: float
    pnl: float
    pnl_pct: float
    entry_time: float
    exit_time: float
    exit_reason: str
    mode: SignalMode
    regime: Regime


@dataclass
class AccountState:
    balance: float = 10000.0
    equity: float = 10000.0
    daily_pnl: float = 0.0
    weekly_pnl: float = 0.0
    total_pnl: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    trades_today: int = 0
    daily_high_water: float = 10000.0
    weekly_high_water: float = 10000.0
    halted: bool = False
    halt_reason: str = ''

    @property
    def win_rate(self):
        if self.total_trades == 0:
            return 0.0
        return (self.winning_trades / self.total_trades) * 100

    @property
    def daily_drawdown_pct(self):
        if self.daily_high_water == 0:
            return 0.0
        return ((self.daily_high_water - self.equity) / self.daily_high_water) * 100

    @property
    def pnl_pct(self):
        starting = self.balance - self.total_pnl
        if starting == 0:
            return 0.0
        return (self.total_pnl / starting) * 100
