"""Phase 8b: bank heartbeat and health.

While a bank client runs, a background thread reports every few seconds:
status (idle / training / finished), current round, CPU, RAM and GPU use.
It writes ONLY this bank's own row of the ``bank_heartbeats`` table; the admin's
dashboard shows a bank as offline when its last heartbeat is older than ~15 s.
No transaction data is ever part of a heartbeat.

If the database is off or unreachable the thread does nothing (training is unaffected).
"""

from __future__ import annotations

import os
import socket
import threading
import time

_STATE: dict[int, dict] = {}
_EVENTS: dict[int, list] = {}   # Phase 8c: log lines waiting to be sent with the next heartbeat
_LOCK = threading.Lock()


def log_event(bank_id: int, message: str, level: str = "info") -> None:
    """A line for the bank portal's live console. Printed now, stored with the next heartbeat."""
    from datetime import datetime, timezone

    if os.environ.get("FG_BANK_ID"):  # own container: also in `docker compose logs bank-N`
        print(f"[bank {bank_id}] {message}", flush=True)
    with _LOCK:
        q = _EVENTS.setdefault(bank_id, [])
        q.append({"bank_id": bank_id, "level": level, "message": message[:500],
                  "created_at": datetime.now(timezone.utc)})
        del q[:-200]  # never keep more than 200 unsent lines


def set_status(bank_id: int, status: str, rnd: int | None = None) -> None:
    with _LOCK:
        s = _STATE.setdefault(bank_id, {"status": "idle", "round": None})
        s["status"] = status
        if rnd is not None:
            s["round"] = rnd


def system_stats() -> dict:
    """CPU %, RAM and GPU memory of this process / machine (container)."""
    out = {"cpu_percent": None, "ram_mb": None, "ram_percent": None, "gpu_name": None, "gpu_mem_mb": None}
    try:
        import psutil

        proc = psutil.Process()
        out["cpu_percent"] = psutil.cpu_percent(interval=None)
        out["ram_mb"] = proc.memory_info().rss / 2**20
        out["ram_percent"] = psutil.virtual_memory().percent
    except Exception:  # noqa: BLE001  (psutil missing: read /proc on Linux)
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        out["ram_mb"] = int(line.split()[1]) / 1024
            with open("/proc/meminfo") as f:
                mem = {l.split(":")[0]: int(l.split()[1]) for l in f if ":" in l}
            out["ram_percent"] = 100 * (1 - mem["MemAvailable"] / mem["MemTotal"])
            out["cpu_percent"] = 100 * os.getloadavg()[0] / (os.cpu_count() or 1)
        except Exception:  # noqa: BLE001
            pass
    try:
        import torch

        if torch.cuda.is_available():
            out["gpu_name"] = torch.cuda.get_device_name(0)
            out["gpu_mem_mb"] = torch.cuda.memory_allocated(0) / 2**20
    except Exception:  # noqa: BLE001
        pass
    return out


class Heartbeat(threading.Thread):
    """Reports the given banks every ``interval`` seconds until stop()."""

    def __init__(self, bank_ids: list[int], cfg=None, interval: float = 5.0):
        super().__init__(daemon=True, name="fedguard-heartbeat")
        from fedguard.config import CONFIG

        self.cfg = cfg or CONFIG
        self.bank_ids = list(bank_ids)
        self.interval = interval
        self._stop = threading.Event()
        self._beats_since_prune = 0
        self.engine = None
        self.host = os.environ.get("HOSTNAME") or socket.gethostname()
        for b in self.bank_ids:
            set_status(b, "idle")

    def _connect(self):
        if not self.cfg.db.logging_enabled:
            return None
        try:
            from sqlalchemy import create_engine

            return create_engine(self.cfg.db.url, pool_pre_ping=True)
        except Exception:  # noqa: BLE001
            return None

    def beat(self) -> bool:
        if self.engine is None:
            return False
        from sqlalchemy import text

        stats = system_stats()
        sql = text("""
            INSERT INTO bank_heartbeats (bank_id, status, round, cpu_percent, ram_mb, ram_percent,
                                         gpu_name, gpu_mem_mb, host, last_seen)
            VALUES (:bank_id, :status, :round, :cpu_percent, :ram_mb, :ram_percent,
                    :gpu_name, :gpu_mem_mb, :host, :last_seen)
            ON CONFLICT (bank_id) DO UPDATE SET status = excluded.status, round = excluded.round,
                cpu_percent = excluded.cpu_percent, ram_mb = excluded.ram_mb,
                ram_percent = excluded.ram_percent, gpu_name = excluded.gpu_name,
                gpu_mem_mb = excluded.gpu_mem_mb, host = excluded.host, last_seen = excluded.last_seen""")
        from datetime import datetime, timezone

        ins = text("INSERT INTO bank_events (bank_id, level, message, created_at) "
                   "VALUES (:bank_id, :level, :message, :created_at)")
        prune = text("DELETE FROM bank_events WHERE bank_id = :b AND id NOT IN "
                     "(SELECT id FROM bank_events WHERE bank_id = :b ORDER BY id DESC LIMIT 500)")
        with _LOCK:
            events = {b: _EVENTS.pop(b, []) for b in self.bank_ids}
        try:
            with self.engine.begin() as c:
                for b in self.bank_ids:
                    with _LOCK:
                        st = dict(_STATE.get(b, {"status": "idle", "round": None}))
                    c.execute(sql, {"bank_id": b, **st, **stats, "host": self.host,
                                    "last_seen": datetime.now(timezone.utc)})
                    if events[b]:
                        c.execute(ins, events[b])
                        self._beats_since_prune += 1
                if self._beats_since_prune > 50:
                    for b in self.bank_ids:
                        c.execute(prune, {"b": b})
                    self._beats_since_prune = 0
            return True
        except Exception:  # noqa: BLE001  (table not created yet, database down, ...)
            with _LOCK:  # keep the lines for the next try
                for b, ev in events.items():
                    _EVENTS[b] = (ev + _EVENTS.get(b, []))[-200:]
            return False

    def run(self) -> None:
        self.engine = self._connect()
        self._stop.wait(0.5)  # let the first log lines arrive
        while not self._stop.is_set():
            self.beat()
            self._stop.wait(self.interval)

    def stop(self, final_status: str = "finished") -> None:
        for b in self.bank_ids:
            set_status(b, final_status)
        self._stop.set()
        self.beat()
