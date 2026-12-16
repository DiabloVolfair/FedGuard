"""Load finished runs from experiments/results/runs/*/ (CSV logs) into the database,
so every experiment from Phases 3-5 shows up in the dashboard.

Usage:  python -m api.import_runs            (skips runs already in the database)
        python -m api.import_runs --replace  (re-imports everything)
"""

from __future__ import annotations

import argparse
import csv
import json

from api.db import init_db, session
from api.models import Run
from api.recorder import DBRecorder
from fedguard.config import CONFIG


def _rows(path):
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def import_runs(replace: bool = False) -> int:
    init_db()
    runs_dir = CONFIG.paths.results / "runs"
    count = 0
    for run_dir in sorted(p for p in runs_dir.glob("*") if (p / "run.json").exists()):
        info = json.loads((run_dir / "run.json").read_text())
        info.setdefault("run", run_dir.name)
        with session() as s:
            exists = s.query(Run).filter_by(name=info["run"]).one_or_none() is not None
        if exists and not replace:
            continue
        rounds, clients = _rows(run_dir / "rounds.csv"), _rows(run_dir / "clients.csv")
        if not rounds:
            continue
        rec = DBRecorder()
        rec.start_run(info)
        for r in rounds:
            rec.add_round(r)
        by_round: dict[str, list] = {}
        for c in clients:
            by_round.setdefault(c["round"], []).append(c)
        for rows in by_round.values():
            rec.add_clients(rows)
        status = info.get("status") or ("finished" if "final" in info else "failed")
        rec.finish({"final": info.get("final") or rounds[-1], "duration_s": info.get("duration_s"),
                    "finished_at": info.get("finished_at")}, status)
        count += 1
        print(f"   imported {info['run']} ({len(rounds)} rounds)")
    return count


def main(argv=None):
    p = argparse.ArgumentParser(description="Import experiment runs into the dashboard database")
    p.add_argument("--replace", action="store_true")
    a = p.parse_args(argv)
    n = import_runs(a.replace)
    print(f">> Imported {n} run(s) into {CONFIG.db.url.split('@')[-1]}")


if __name__ == "__main__":
    main()
