"""
kraken_mirror.py — shadow-mirror cascade bot fills into Kraken paper account.

Tails cascade_live.log for OPEN/CLOSE events and replays them as
`kraken paper buy/sell` commands inside WSL. The cascade bot itself is not
modified; if this sidecar crashes the bot keeps trading.

Start side-by-side with cascade:
    python kraken_mirror.py

State (open positions) persists to kraken_mirror_state.json so restarts
resume cleanly. Mirror activity logs to kraken_mirror.log.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

LIVE_DIR = Path(__file__).resolve().parent
CASCADE_LOG = LIVE_DIR / "cascade_live.log"
MIRROR_LOG = LIVE_DIR / "kraken_mirror.log"
STATE_FILE = LIVE_DIR / "kraken_mirror_state.json"
STATUS_FILE = LIVE_DIR / "kraken_mirror_status.json"

STATUS_INTERVAL_SEC = 15
EVENT_RING_MAX = 50

OPEN_RE = re.compile(
    r"cascade_live: OPEN LONG (?P<sym>\w+USDT) qty=(?P<qty>[\d.]+) @ (?P<price>[\d.]+) \| notional=\$(?P<notional>[\d.]+)"
)
CLOSE_RE = re.compile(
    r"cascade_live: CLOSE (?P<sym>\w+USDT) @ (?P<price>[\d.]+) \| PnL: \$?(?P<pnl>-?[\d.]+)"
)

# Cascade uses Binance USDT pairs; Kraken uses USD pairs. Strip 'T'.
# All 8 cascade coins verified on Kraken 2026-04-15.
SYMBOL_MAP = {
    "BTCUSDT": "BTCUSD",
    "ETHUSDT": "ETHUSD",
    "SOLUSDT": "SOLUSD",
    "BNBUSDT": "BNBUSD",
    "XRPUSDT": "XRPUSD",
    "DOGEUSDT": "DOGEUSD",
    "AVAXUSDT": "AVAXUSD",
    "ADAUSDT": "ADAUSD",
}

WSL_CMD_PREFIX = [
    "wsl.exe", "-d", "Ubuntu-24.04", "--user", "root", "--",
    "bash", "-lc",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] kraken_mirror: %(message)s",
    handlers=[logging.FileHandler(MIRROR_LOG, encoding="utf-8"), logging.StreamHandler()],
)
log = logging.getLogger(__name__)


@dataclass
class OpenPosition:
    kraken_sym: str
    qty: float
    entry_price: float


def load_state() -> dict[str, OpenPosition]:
    if not STATE_FILE.exists():
        return {}
    raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {k: OpenPosition(**v) for k, v in raw.items()}


def save_state(state: dict[str, OpenPosition]) -> None:
    serial = {k: v.__dict__ for k, v in state.items()}
    STATE_FILE.write_text(json.dumps(serial, indent=2), encoding="utf-8")


_recent_events: deque = deque(maxlen=EVENT_RING_MAX)
_state_lock = threading.Lock()
_current_state: dict[str, "OpenPosition"] = {}


def record_event(kind: str, sym: str, qty: float, price: float, **extra) -> None:
    _recent_events.appendleft({
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kind": kind,
        "sym": sym,
        "qty": qty,
        "price": price,
        **extra,
    })


def write_status_snapshot(status: dict) -> None:
    with _state_lock:
        positions = [
            {"sym_usdt": k, "kraken_sym": v.kraken_sym, "qty": v.qty, "entry_price": v.entry_price}
            for k, v in _current_state.items()
        ]
    snap = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "balance": status.get("current_value"),
        "starting_balance": status.get("starting_balance"),
        "unrealized_pnl": status.get("unrealized_pnl"),
        "unrealized_pnl_pct": status.get("unrealized_pnl_pct"),
        "total_trades": status.get("total_trades"),
        "open_orders": status.get("open_orders"),
        "fee_rate": status.get("fee_rate"),
        "open_positions": positions,
        "recent_events": list(_recent_events),
    }
    STATUS_FILE.write_text(json.dumps(snap, indent=2), encoding="utf-8")


def status_loop() -> None:
    while True:
        try:
            status = kraken_call("kraken paper status")
            write_status_snapshot(status)
        except Exception as exc:
            log.warning(f"status snapshot failed: {exc}")
        time.sleep(STATUS_INTERVAL_SEC)


def kraken_call(inner_cmd: str) -> dict:
    """Invoke kraken-cli inside WSL. Returns parsed JSON or raises."""
    full = WSL_CMD_PREFIX + [f"source ~/.cargo/env && {inner_cmd} -o json"]
    result = subprocess.run(full, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise RuntimeError(f"kraken cli failed (rc={result.returncode}): {result.stderr.strip() or result.stdout.strip()}")
    return json.loads(result.stdout.strip())


def mirror_open(sym_usdt: str, qty: float, entry_price: float, state: dict[str, OpenPosition]) -> None:
    kraken_sym = SYMBOL_MAP.get(sym_usdt)
    if kraken_sym is None:
        log.warning(f"no kraken mapping for {sym_usdt}, skipping OPEN")
        return
    if sym_usdt in state:
        log.warning(f"{sym_usdt} already open in mirror state — replacing with new fill")
    try:
        resp = kraken_call(f"kraken paper buy {kraken_sym} {qty}")
    except Exception as exc:
        log.error(f"OPEN {kraken_sym} qty={qty} failed: {exc}")
        return
    fill_price = resp.get("price", "?")
    fill_cost = resp.get("cost", "?")
    log.info(f"MIRROR OPEN {kraken_sym} qty={qty} @ {fill_price} cost=${fill_cost} (cascade entry={entry_price})")
    with _state_lock:
        state[sym_usdt] = OpenPosition(kraken_sym=kraken_sym, qty=qty, entry_price=entry_price)
    save_state(state)
    record_event("OPEN", kraken_sym, qty, float(fill_price) if fill_price != "?" else 0.0,
                 cost=fill_cost, cascade_entry=entry_price)


def mirror_close(sym_usdt: str, exit_price: float, state: dict[str, OpenPosition]) -> None:
    pos = state.get(sym_usdt)
    if pos is None:
        log.warning(f"CLOSE {sym_usdt} with no open mirror position — skipping")
        return
    try:
        resp = kraken_call(f"kraken paper sell {pos.kraken_sym} {pos.qty}")
    except Exception as exc:
        log.error(f"CLOSE {pos.kraken_sym} qty={pos.qty} failed: {exc}")
        return
    fill_price = resp.get("price", "?")
    proceeds = resp.get("cost", "?")
    pnl_est = (float(fill_price) - pos.entry_price) * pos.qty if fill_price != "?" else "?"
    log.info(
        f"MIRROR CLOSE {pos.kraken_sym} qty={pos.qty} @ {fill_price} proceeds=${proceeds} "
        f"est_pnl=${pnl_est} (cascade exit={exit_price})"
    )
    with _state_lock:
        del state[sym_usdt]
    save_state(state)
    record_event("CLOSE", pos.kraken_sym, pos.qty, float(fill_price) if fill_price != "?" else 0.0,
                 proceeds=proceeds, est_pnl=pnl_est, cascade_exit=exit_price)


def process_line(line: str, state: dict[str, OpenPosition]) -> None:
    if m := OPEN_RE.search(line):
        mirror_open(m["sym"], float(m["qty"]), float(m["price"]), state)
    elif m := CLOSE_RE.search(line):
        mirror_close(m["sym"], float(m["price"]), state)


def tail_follow(path: Path, state: dict[str, OpenPosition]) -> None:
    """Seek to end, then poll for new lines. Handles log rotation gracefully."""
    log.info(f"tailing {path}")
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        fh.seek(0, 2)
        while True:
            line = fh.readline()
            if not line:
                if not path.exists():
                    log.warning("cascade log vanished — waiting for recreation")
                    time.sleep(5)
                    return
                time.sleep(1)
                continue
            try:
                process_line(line, state)
            except Exception as exc:
                log.exception(f"error processing line: {exc}")


def main() -> int:
    if not CASCADE_LOG.exists():
        log.error(f"cascade log not found at {CASCADE_LOG} — is the bot running?")
        return 1
    try:
        acct = kraken_call("kraken paper status")
    except Exception as exc:
        log.error(f"kraken paper status failed: {exc}")
        return 2
    log.info(f"kraken paper account: balance=${acct.get('current_value')} trades={acct.get('total_trades')}")
    global _current_state
    state = load_state()
    _current_state = state
    if state:
        log.info(f"resumed with {len(state)} open mirror position(s): {list(state)}")
    write_status_snapshot(acct)
    threading.Thread(target=status_loop, name="kraken-status", daemon=True).start()
    while True:
        try:
            tail_follow(CASCADE_LOG, state)
        except KeyboardInterrupt:
            log.info("interrupted — exiting")
            return 0
        except Exception as exc:
            log.exception(f"tail loop crashed: {exc}")
            time.sleep(5)


if __name__ == "__main__":
    sys.exit(main())
