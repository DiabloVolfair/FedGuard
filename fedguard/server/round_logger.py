"""Records what happens in each federated round.

Always writes CSV/JSON files (used for the report's charts). If database
logging is on (FG_DB_LOGGING=true), every round is also written to PostgreSQL so
the dashboard shows training live. A database problem never stops training:
the run continues with CSV logging only.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path


class RoundLogger:
    def __init__(self, run_dir: Path, run_info: dict, use_db: bool | None = None):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_info = {**run_info, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.rounds: list[dict] = []
        self.clients: list[dict] = []
        self.round_extra: dict = {}  # set by the strategy, merged into the next round row
        self._t0 = time.time()
        (self.run_dir / "run.json").write_text(json.dumps(self.run_info, indent=2, default=str))

        self.db = None
        if use_db is None:
            from fedguard.config import CONFIG

            use_db = CONFIG.db.logging_enabled
        if use_db:
            self._db_call("start_run", self.run_info, connect=True)

    def _db_call(self, method: str, *args, connect: bool = False) -> None:
        try:
            if connect:
                from api.recorder import DBRecorder

                self.db = DBRecorder()
            if self.db is not None:
                getattr(self.db, method)(*args)
        except Exception as exc:  # noqa: BLE001
            print(f"   [db] database logging turned off for this run ({exc.__class__.__name__}: "
                  f"{str(exc).splitlines()[0][:150]}). Is PostgreSQL running? CSV logs continue.", flush=True)
            self.db = None

    def log_round(self, row: dict) -> None:
        row = {"elapsed_s": round(time.time() - self._t0, 1), **row,
               **self.round_extra}
        self.rounds.append(row)
        self._write_csv("rounds.csv", self.rounds)
        self._db_call("add_round", row)

    def log_clients(self, rows: list[dict]) -> None:
        self.clients.extend(rows)
        self._write_csv("clients.csv", self.clients)
        self._db_call("add_clients", rows)

    def set_status(self, status: str) -> None:
        """Phase 8c: running / paused, shown live on the dashboard."""
        self._db_call("set_status", status)

    def finish(self, extra: dict | None = None, status: str = "finished") -> dict:
        summary = {**self.run_info, "status": status, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "duration_s": round(time.time() - self._t0, 1),
                   "final": self.rounds[-1] if self.rounds else {}, **(extra or {})}
        (self.run_dir / "run.json").write_text(json.dumps(summary, indent=2, default=str))
        self._db_call("finish", summary, status)
        return summary

    def _write_csv(self, name: str, rows: list[dict]) -> None:
        keys: list[str] = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(self.run_dir / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
