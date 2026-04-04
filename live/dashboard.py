"""
Adaptive Scalper — Rich Console Dashboard
"""
import time
from typing import Dict, List, Optional

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from models import AccountState, Position, Regime, Side, Signal, Trade


console = Console()


def _color_pnl(value: float) -> str:
    if value > 0:
        return f'[green]+${value:,.2f}[/green]'
    elif value < 0:
        return f'[red]-${abs(value):,.2f}[/red]'
    return f'[dim]$0.00[/dim]'


def _color_pct(value: float) -> str:
    if value > 0:
        return f'[green]+{value:.2f}%[/green]'
    elif value < 0:
        return f'[red]{value:.2f}%[/red]'
    return f'[dim]0.00%[/dim]'


def _regime_badge(regime: Regime) -> str:
    if regime == Regime.TRENDING:
        return '[bold cyan]▲ TRENDING[/bold cyan]'
    elif regime == Regime.RANGING:
        return '[bold yellow]◆ RANGING[/bold yellow]'
    return '[dim]● NEUTRAL[/dim]'


def _side_badge(side: Side) -> str:
    if side == Side.LONG:
        return '[bold green]LONG[/bold green]'
    return '[bold red]SHORT[/bold red]'


def build_header(account: AccountState, mode: str, strategy_version: str = '') -> Panel:
    grid = Table.grid(expand=True)
    grid.add_column(ratio=1)
    grid.add_column(ratio=1)
    grid.add_column(ratio=1)
    grid.add_column(ratio=1)

    status = '[bold green]● LIVE[/bold green]' if mode == 'live' else '[bold yellow]● PAPER[/bold yellow]'
    if account.halted:
        status = f'[bold red]■ HALTED: {account.halt_reason}[/bold red]'

    grid.add_row(
        f'{status}',
        f'[bold]Equity:[/bold] ${account.equity:,.2f}',
        f'[bold]P&L:[/bold] {_color_pnl(account.total_pnl)} ({_color_pct(account.pnl_pct)})',
        f'[bold]W/R:[/bold] {account.win_rate:.1f}% ({account.winning_trades}/{account.total_trades})',
    )

    version_tag = f'  [dim]{strategy_version}[/dim]' if strategy_version else ''
    return Panel(grid, title=f'[bold white]ADAPTIVE SCALPER[/bold white]{version_tag}', border_style='bright_blue')


def build_regime_panel(regimes: Dict[str, Regime], indicators: Dict[str, dict]) -> Panel:
    table = Table(show_header=True, header_style='bold', expand=True, show_edge=False, pad_edge=False)
    table.add_column('Symbol', style='bold white', width=10)
    table.add_column('Regime', width=14)
    table.add_column('ADX', justify='right', width=6)
    table.add_column('RSI', justify='right', width=6)
    table.add_column('BB%', justify='right', width=6)
    table.add_column('MACD-H', justify='right', width=8)
    table.add_column('Squeeze', justify='center', width=8)
    table.add_column('Price', justify='right', width=12)

    for symbol in sorted(regimes.keys()):
        regime = regimes[symbol]
        ind = indicators.get(symbol, {})

        adx = ind.get('adx', 0)
        rsi = ind.get('rsi', 0)
        bb_pct = ind.get('bb_bw_pctile', 0)
        macd_h = ind.get('macd_hist', 0)
        squeeze = '🔴' if ind.get('squeeze_on', False) else '[dim]—[/dim]'
        price = ind.get('close', 0)

        rsi_color = 'green' if rsi < 30 else ('red' if rsi > 70 else 'white')
        macd_color = 'green' if macd_h > 0 else 'red'

        table.add_row(
            symbol.replace('/USDT', ''),
            _regime_badge(regime),
            f'{adx:.1f}',
            f'[{rsi_color}]{rsi:.1f}[/{rsi_color}]',
            f'{bb_pct:.0f}',
            f'[{macd_color}]{macd_h:.2f}[/{macd_color}]',
            squeeze,
            f'${price:,.2f}',
        )

    return Panel(table, title='[bold]Market Regime[/bold]', border_style='blue')


def build_positions_panel(positions: List[Position]) -> Panel:
    table = Table(show_header=True, header_style='bold', expand=True, show_edge=False, pad_edge=False)
    table.add_column('Symbol', style='bold', width=10)
    table.add_column('Side', width=6)
    table.add_column('Entry', justify='right', width=10)
    table.add_column('Current', justify='right', width=10)
    table.add_column('Size', justify='right', width=8)
    table.add_column('PnL', justify='right', width=10)
    table.add_column('SL', justify='right', width=10)
    table.add_column('TP', justify='right', width=10)
    table.add_column('Trail', justify='center', width=6)

    if not positions:
        table.add_row('[dim]No open positions[/dim]', '', '', '', '', '', '', '', '')
    else:
        for p in positions:
            current = p.current_price if p.current_price > 0 else p.entry_price
            trail = '✓' if p.trailing_active else '[dim]—[/dim]'
            table.add_row(
                p.symbol.replace('/USDT', ''),
                _side_badge(p.side),
                f'${p.entry_price:,.2f}',
                f'${current:,.2f}',
                f'{p.quantity:.4f}',
                _color_pnl(p.unrealized_pnl),
                f'${p.sl_price:,.2f}',
                f'${p.tp_price:,.2f}',
                trail,
            )

    return Panel(table, title='[bold]Open Positions[/bold]', border_style='green')


def build_signals_panel(signals: List[Signal], max_rows: int = 5) -> Panel:
    table = Table(show_header=True, header_style='bold', expand=True, show_edge=False, pad_edge=False)
    table.add_column('Time', width=8)
    table.add_column('Symbol', width=8)
    table.add_column('Side', width=6)
    table.add_column('Mode', width=10)
    table.add_column('Str', justify='right', width=5)
    table.add_column('Entry', justify='right', width=10)
    table.add_column('Reasons', ratio=1)

    recent = sorted(signals, key=lambda s: s.timestamp, reverse=True)[:max_rows]

    if not recent:
        table.add_row('[dim]Waiting for signals...[/dim]', '', '', '', '', '', '')
    else:
        for s in recent:
            t = time.strftime('%H:%M:%S', time.localtime(s.timestamp))
            mode_str = '[yellow]MR[/yellow]' if s.mode.value == 'MEAN_REV' else '[cyan]MOM[/cyan]'
            reasons_str = ' | '.join(s.reasons[:3])
            table.add_row(
                t,
                s.symbol.replace('/USDT', ''),
                _side_badge(s.side),
                mode_str,
                f'{s.strength:.2f}',
                f'${s.entry_price:,.2f}',
                f'[dim]{reasons_str}[/dim]',
            )

    return Panel(table, title='[bold]Recent Signals[/bold]', border_style='yellow')


def build_trades_panel(trades: List[Trade], max_rows: int = 8) -> Panel:
    table = Table(show_header=True, header_style='bold', expand=True, show_edge=False, pad_edge=False)
    table.add_column('Time', width=8)
    table.add_column('Symbol', width=8)
    table.add_column('Side', width=6)
    table.add_column('Entry', justify='right', width=10)
    table.add_column('Exit', justify='right', width=10)
    table.add_column('PnL', justify='right', width=10)
    table.add_column('Reason', width=12)

    recent = sorted(trades, key=lambda t: t.exit_time, reverse=True)[:max_rows]

    if not recent:
        table.add_row('[dim]No trades yet[/dim]', '', '', '', '', '', '')
    else:
        for t in recent:
            exit_t = time.strftime('%H:%M:%S', time.localtime(t.exit_time))
            table.add_row(
                exit_t,
                t.symbol.replace('/USDT', ''),
                _side_badge(t.side),
                f'${t.entry_price:,.2f}',
                f'${t.exit_price:,.2f}',
                _color_pnl(t.pnl),
                t.exit_reason,
            )

    return Panel(table, title='[bold]Trade Log[/bold]', border_style='magenta')


def build_stats_panel(account: AccountState) -> Panel:
    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(ratio=1)
    grid.add_column(ratio=1)

    grid.add_row(f'[bold]Daily P&L:[/bold]', _color_pnl(account.daily_pnl))
    grid.add_row(f'[bold]Weekly P&L:[/bold]', _color_pnl(account.weekly_pnl))
    grid.add_row(f'[bold]Daily DD:[/bold]', _color_pct(-account.daily_drawdown_pct))
    grid.add_row(f'[bold]Trades Today:[/bold]', f'{account.trades_today}')

    return Panel(grid, title='[bold]Stats[/bold]', border_style='white')


def build_layout(
    account: AccountState,
    regimes: Dict[str, Regime],
    indicators: Dict[str, dict],
    positions: List[Position],
    signals: List[Signal],
    trades: List[Trade],
    mode: str = 'paper',
    strategy_version: str = '',
) -> Layout:
    layout = Layout()

    layout.split_column(
        Layout(name='header', size=3),
        Layout(name='body'),
        Layout(name='footer', size=12),
    )

    layout['body'].split_row(
        Layout(name='left', ratio=1),
        Layout(name='right', ratio=1),
    )

    layout['footer'].split_column(
        Layout(name='signals_row', size=8),
        Layout(name='bottom_row', size=4),
    )

    layout['footer']['signals_row'].split_row(
        Layout(name='signals', ratio=2),
        Layout(name='trades_log', ratio=2),
    )

    layout['footer']['bottom_row'].update(build_stats_panel(account))

    layout['header'].update(build_header(account, mode, strategy_version))
    layout['left'].update(build_regime_panel(regimes, indicators))
    layout['right'].update(build_positions_panel(positions))
    layout['footer']['signals_row']['signals'].update(build_signals_panel(signals))
    layout['footer']['signals_row']['trades_log'].update(build_trades_panel(trades))

    return layout
