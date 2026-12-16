"""Writes federated-training progress into the database.

Used by RoundLogger while a run is training (live dashboard) and by
api/import_runs.py to load finished runs from their CSV logs.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

from api.db import init_db, session
from api.models import Alert, ClientMetric, RoundMetric, Run

RUN_FIELDS = ("strategy", "dataset", "partition", "num_banks", "rounds", "secure_agg", "defense")


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _time(v):
    """run.json timestamps are local 'YYYY-mm-dd HH:MM:SS' strings."""
    try:
        return datetime.strptime(str(v), "%Y-%m-%d %H:%M:%S").astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _flag(v):
    v = _num(v)
    return None if v is None else bool(v)


class DBRecorder:
    def __init__(self, url: str | None = None):
        init_db(url)
        self.run_id: int | None = None
        self.run_name = ""
        self._emailed_banks: set[int] = set()  # Phase 8c: one attack email per bank per run

    def start_run(self, info: dict) -> int:
        with session() as s:
            old = s.query(Run).filter_by(name=info["run"]).one_or_none()
            if old:  # re-running with the same name replaces the old record
                s.delete(old)
                s.flush()
            malicious = info.get("malicious_banks") or []
            run = Run(
                name=info["run"], status="running",
                **{k: info.get(k) for k in RUN_FIELDS},
                dp_enabled=bool(info.get("dp_enabled")),
                target_epsilon=_num(info.get("dp_target_epsilon")),
                attack=info.get("attack") or "none",
                malicious_banks=",".join(map(str, malicious)) if isinstance(malicious, list) else str(malicious),
                config={k: v for k, v in info.items() if isinstance(v, (str, int, float, bool, list, type(None)))},
            )
            run.defense = run.defense or "none"
            run.started_at = _time(info.get("started_at")) or datetime.now(timezone.utc)
            s.add(run)
            s.commit()
            self.run_id = run.id
            self.run_name = run.name
            return run.id

    def add_round(self, row: dict) -> None:
        with session() as s:
            s.add(RoundMetric(
                run_id=self.run_id, round=int(row["round"]),
                **{k: _num(row.get(k)) for k in ("loss", "f1", "precision", "recall", "pr_auc",
                                                 "roc_auc", "epsilon_max", "elapsed_s",
                                                 "bytes_up", "bytes_down", "round_seconds")},
                flagged=str(row.get("flagged") or ""), excluded=str(row.get("excluded") or ""),
                model_sha256=(str(row["model_sha256"]) if row.get("model_sha256") else None),
                model_path=(str(row["model_path"]) if row.get("model_path") else None),
            ))
            s.commit()

    def add_clients(self, rows: list[dict]) -> None:
        with session() as s:
            for r in rows:
                s.add(ClientMetric(
                    run_id=self.run_id, round=int(r["round"]), bank_id=int(r["bank_id"]),
                    num_examples=int(r["num_examples"]),
                    **{k: _num(r.get(k)) for k in ("train_loss", "update_norm", "epsilon",
                                                   "norm_ratio", "cosine", "trust",
                                                   "update_bytes", "train_seconds")},
                    flagged=_flag(r.get("flagged")), included=_flag(r.get("included")),
                    model_verified=_flag(r.get("model_verified")),
                ))
                if _flag(r.get("model_verified")) is False:
                    s.add(Alert(run_id=self.run_id, round=int(r["round"]), bank_id=int(r["bank_id"]),
                                kind="model_check_failed",
                                message=f"bank_{r['bank_id']} received a global model whose checksum did not "
                                        "match: it was changed on the way"))
                    self._email(f"bank_{r['bank_id']}: model checksum mismatch",
                                f"In run {self.run_name}, round {r['round']}, bank_{r['bank_id']} reported that the "
                                "global model it received did not match the published checksum.")
                if _flag(r.get("flagged")) and int(r["bank_id"]) not in self._emailed_banks:
                    self._emailed_banks.add(int(r["bank_id"]))
                    self._email(f"possible attack from bank_{r['bank_id']}",
                                f"In run {self.run_name}, round {r['round']}, the defence flagged bank_{r['bank_id']}'s "
                                f"update as suspicious (size {(_num(r.get('norm_ratio')) or 0):.1f}x the median, cosine "
                                f"{(_num(r.get('cosine')) or 0):+.2f}). It was "
                                f"{'excluded' if _flag(r.get('included')) is False else 'down-weighted'}. "
                                "You get one email per bank per run.")
                if _flag(r.get("flagged")):
                    s.add(Alert(run_id=self.run_id, round=int(r["round"]), bank_id=int(r["bank_id"]),
                                kind="flagged",
                                message=f"bank_{r['bank_id']} update flagged as suspicious "
                                        f"(size {(_num(r.get('norm_ratio')) or 0):.1f}x median, "
                                        f"cosine {(_num(r.get('cosine')) or 0):+.2f}); excluded from round"))
                elif _flag(r.get("included")) is False:
                    s.add(Alert(run_id=self.run_id, round=int(r["round"]), bank_id=int(r["bank_id"]),
                                kind="excluded_low_trust",
                                message=f"bank_{r['bank_id']} excluded: trust score "
                                        f"{(_num(r.get('trust')) or 0):.2f} below threshold"))
            s.commit()

    def set_status(self, status: str) -> None:
        with session() as s:
            run = s.get(Run, self.run_id)
            run.status = status
            s.commit()

    def _email(self, subject: str, body: str) -> None:
        from api import notify

        notify.send(subject, body)

    def finish(self, summary: dict, status: str = "finished") -> None:
        if status == "failed":
            with session() as s:
                s.add(Alert(run_id=self.run_id, round=len(summary.get("rounds", []) or []) or 0, bank_id=0,
                            kind="run_failed", message=f"run {self.run_name} failed; see its log"))
                s.commit()
            self._email(f"run {self.run_name} failed", f"Training run {self.run_name} stopped with an error. "
                                                         "Check the server log on the Training page.")
        with session() as s:
            run = s.get(Run, self.run_id)
            final = summary.get("final") or {}
            run.status = status
            run.final_f1 = _num(final.get("f1"))
            run.final_pr_auc = _num(final.get("pr_auc"))
            run.duration_s = _num(summary.get("duration_s"))
            run.finished_at = _time(summary.get("finished_at")) or datetime.now(timezone.utc)
            s.commit()
