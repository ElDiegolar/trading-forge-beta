"""
Adaptive Scalper — Risk Manager

Position sizing, stop management, trailing stops, and circuit breakers.
"""
import logging
from typing import Optional

from config import AppConfig
from models import AccountState, Position, Side, Signal, Trade

logger = logging.getLogger(__name__)


class RiskManager:

    def __init__(self, config: AppConfig):
        self.cfg = config.risk
        self.config = config

    # ------------------------------------------------------------------
    # Circuit breakers
    # ------------------------------------------------------------------

    def can_trade(self, account: AccountState) -> tuple[bool, str]:
        """Check whether a new trade is allowed under current risk limits."""

        if account.halted:
            logger.warning('Trading halted: %s', account.halt_reason)
            return False, account.halt_reason

        if account.trades_today >= self.cfg.max_trades_per_day:
            reason = (
                f'Max daily trades reached ({self.cfg.max_trades_per_day})'
            )
            logger.info(reason)
            return False, reason

        daily_dd = account.daily_drawdown_pct
        if daily_dd >= self.cfg.daily_max_loss_pct:
            reason = (
                f'Daily drawdown limit hit: {daily_dd:.2f}% '
                f'>= {self.cfg.daily_max_loss_pct}%'
            )
            account.halted = True
            account.halt_reason = reason
            logger.warning(reason)
            return False, reason

        weekly_dd = self._weekly_drawdown_pct(account)
        if weekly_dd >= self.cfg.weekly_max_loss_pct:
            reason = (
                f'Weekly drawdown limit hit: {weekly_dd:.2f}% '
                f'>= {self.cfg.weekly_max_loss_pct}%'
            )
            account.halted = True
            account.halt_reason = reason
            logger.warning(reason)
            return False, reason

        open_count = getattr(account, '_open_positions', 0)
        if open_count >= self.cfg.max_positions:
            reason = f'Max open positions reached ({self.cfg.max_positions})'
            logger.info(reason)
            return False, reason

        return True, ''

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    def calculate_position_size(
        self, signal: Signal, account: AccountState
    ) -> float:
        """Risk-based position sizing capped by max exposure."""

        risk_amount = account.equity * (self.cfg.risk_per_trade_pct / 100)
        sl_distance = abs(signal.entry_price - signal.sl_price)

        if sl_distance == 0:
            logger.warning(
                'SL distance is zero for %s — skipping', signal.symbol
            )
            return 0.0

        position_size = risk_amount / sl_distance

        # Cap at max exposure
        max_qty = (
            (account.equity * self.cfg.max_exposure_pct / 100)
            / signal.entry_price
        )
        final_size = min(position_size, max_qty)

        # Moonshot conviction multiplier (opt-in via RiskConfig.conviction_sizing).
        # signal.conviction is in [1.0, ~2.0]; clamp to configured ceiling.
        if getattr(self.cfg, 'conviction_sizing', False) and signal.conviction > 1.0:
            cap = getattr(self.cfg, 'conviction_max_multiplier', 2.0)
            mult = min(float(signal.conviction), float(cap))
            scaled = final_size * mult
            # Respect exposure cap even after scaling
            final_size = min(scaled, max_qty)
            logger.info(
                '%s conviction=%.3f mult=%.3f size %.6f -> %.6f (exposure-capped)',
                signal.symbol, signal.conviction, mult,
                position_size if position_size < max_qty else max_qty,
                final_size,
            )

        logger.debug(
            '%s size=%.6f (risk=%.2f, sl_dist=%.4f, max_qty=%.6f, conviction=%.3f)',
            signal.symbol,
            final_size,
            risk_amount,
            sl_distance,
            max_qty,
            signal.conviction,
        )
        return final_size

    # ------------------------------------------------------------------
    # Trailing stops
    # ------------------------------------------------------------------

    def update_trailing_stops(
        self, position: Position, current_price: float
    ) -> Position:
        """Activate and adjust trailing stop based on ATR and R-multiple."""

        position.update_pnl(current_price)

        risk_amount = abs(position.entry_price - position.sl_price) * position.quantity
        if risk_amount == 0:
            return position

        r_multiple = position.unrealized_pnl / risk_amount

        # Activation check
        if (
            r_multiple >= self.cfg.trailing_activation_rr
            and not position.trailing_active
        ):
            position.trailing_active = True
            logger.info(
                '%s trailing stop activated at R=%.2f',
                position.symbol,
                r_multiple,
            )

        if not position.trailing_active:
            return position

        # We need ATR — store it on the position or fall back to SL distance
        atr = getattr(position, 'atr', None)
        if atr is None:
            atr = abs(position.entry_price - position.sl_price)

        trail_offset = atr * self.cfg.trailing_atr_mult

        if position.is_long:
            new_trail = position.highest_price - trail_offset
            if position.trailing_stop is None or new_trail > position.trailing_stop:
                position.trailing_stop = new_trail
                logger.debug(
                    '%s LONG trailing stop moved to %.4f',
                    position.symbol,
                    new_trail,
                )
        else:
            new_trail = position.lowest_price + trail_offset
            if position.trailing_stop is None or new_trail < position.trailing_stop:
                position.trailing_stop = new_trail
                logger.debug(
                    '%s SHORT trailing stop moved to %.4f',
                    position.symbol,
                    new_trail,
                )

        return position

    # ------------------------------------------------------------------
    # Exit checks
    # ------------------------------------------------------------------

    def check_exit(
        self, position: Position, current_price: float
    ) -> Optional[str]:
        """Return exit reason string or None if no exit triggered."""

        if position.is_long:
            if current_price <= position.sl_price:
                return 'SL_HIT'
            if current_price >= position.tp_price:
                return 'TP_HIT'
            if (
                position.trailing_active
                and position.trailing_stop is not None
                and current_price <= position.trailing_stop
            ):
                return 'TRAILING_STOP'
        else:
            if current_price >= position.sl_price:
                return 'SL_HIT'
            if current_price <= position.tp_price:
                return 'TP_HIT'
            if (
                position.trailing_active
                and position.trailing_stop is not None
                and current_price >= position.trailing_stop
            ):
                return 'TRAILING_STOP'

        return None

    # ------------------------------------------------------------------
    # Trade recording
    # ------------------------------------------------------------------

    def record_trade(self, trade: Trade, account: AccountState):
        """Update account state after a closed trade."""

        account.balance += trade.pnl
        # Don't reset equity to balance here — main loop recalculates
        # equity = balance + unrealized_pnl on every tick
        account.daily_pnl += trade.pnl
        account.weekly_pnl += trade.pnl
        account.total_pnl += trade.pnl
        account.total_trades += 1
        account.trades_today += 1

        if trade.pnl > 0:
            account.winning_trades += 1

        # Update high-water marks when equity rises
        if account.equity > account.daily_high_water:
            account.daily_high_water = account.equity
        if account.equity > account.weekly_high_water:
            account.weekly_high_water = account.equity

        logger.info(
            'TRADE %s %s pnl=%.2f (%.2f%%) | balance=%.2f | win_rate=%.1f%%',
            trade.symbol,
            trade.exit_reason,
            trade.pnl,
            trade.pnl_pct,
            account.balance,
            account.win_rate,
        )

    # ------------------------------------------------------------------
    # Resets
    # ------------------------------------------------------------------

    def reset_daily(self, account: AccountState):
        """Reset daily counters — call at the start of each trading day."""
        account.daily_pnl = 0.0
        account.trades_today = 0
        account.daily_high_water = account.equity
        if account.halted and 'Daily' in account.halt_reason:
            account.halted = False
            account.halt_reason = ''
        logger.info('Daily risk counters reset. Equity: %.2f', account.equity)

    def reset_weekly(self, account: AccountState):
        """Reset weekly counters — call at the start of each trading week."""
        account.weekly_pnl = 0.0
        account.weekly_high_water = account.equity
        if account.halted and 'Weekly' in account.halt_reason:
            account.halted = False
            account.halt_reason = ''
        logger.info('Weekly risk counters reset. Equity: %.2f', account.equity)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _weekly_drawdown_pct(account: AccountState) -> float:
        if account.weekly_high_water == 0:
            return 0.0
        return (
            (account.weekly_high_water - account.equity)
            / account.weekly_high_water
        ) * 100
