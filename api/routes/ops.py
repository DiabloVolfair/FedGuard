"""Phase 8b: operations & reporting (federation admin only).

    GET    /api/runs/{id}/versions            global model versions of a run (checksum, F1)
    GET    /api/models/active                 which model is active (used by Predict and bank scans)
    POST   /api/models/active                 roll back / switch to a saved version {run_id, round}
    DELETE /api/models/active                 back to "latest finished run"
    GET    /api/banks/status                  live heartbeat board (online, CPU, RAM, GPU)
    GET    /api/runs/{id}/cost                communication cost per bank and per round
    GET    /api/runs/{id}/export/{table}.csv  rounds | clients | alerts
    GET    /api/runs/{id}/report.pdf          PDF report of the run
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from api import predictor, reports
from api.auth import CurrentUser, require_admin
from api.db import get_db
from api.models import BankHeartbeat, ClientMetric, RoundMetric, Run
from fedguard.config import CONFIG
from fedguard.server import versions

router = APIRouter(prefix="/api", tags=["operations"])

ONLINE_SECONDS = 15  # a bank is "online" if its last heartbeat is newer than this


def _run(db: Session, run_id: int) -> Run:
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, f"Run {run_id} not found")
    return run


# ----------------------------------------------------------------------------- model versions

@router.get("/runs/{run_id}/versions")
def run_versions(run_id: int, db: Session = Depends(get_db)):
    run = _run(db, run_id)
    active = versions.get_active(CONFIG.paths.results) or {}
    rows = db.scalars(select(RoundMetric).where(RoundMetric.run_id == run.id,
                                                RoundMetric.model_sha256.is_not(None))
                      .order_by(RoundMetric.round)).all()
    out = []
    for r in rows:
        exists = bool(r.model_path) and (CONFIG.paths.results / r.model_path).exists()
        out.append({"round": r.round, "sha256": r.model_sha256, "path": r.model_path,
                    "f1": r.f1, "pr_auc": r.pr_auc, "precision": r.precision, "recall": r.recall,
                    "file_exists": exists,
                    "active": active.get("run") == run.name and active.get("round") == r.round})
    return out


class SetActive(BaseModel):
    run_id: int
    round: int


@router.get("/models/active")
def get_active_model():
    info = versions.get_active(CONFIG.paths.results)
    if info:
        return {"mode": "pinned", **info}
    return {"mode": "latest", "run": predictor.latest_model_run()}


@router.post("/models/active")
def set_active_model(req: SetActive, db: Session = Depends(get_db),
                     user: CurrentUser = Depends(require_admin)):
    run = _run(db, req.run_id)
    if run.dataset != "paysim":
        raise HTTPException(400, "Only PaySim models can be made active: Predict and the bank-portal scans "
                                 f"use PaySim transactions, and this run was trained on {run.dataset}.")
    r = db.scalar(select(RoundMetric).where(RoundMetric.run_id == run.id, RoundMetric.round == req.round))
    if not r or not r.model_path:
        raise HTTPException(404, f"No saved model for round {req.round} of {run.name}")
    try:
        info = versions.set_active(CONFIG.paths.results, run.name, req.round, r.model_path,
                                   r.model_sha256 or "", by=user.username)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:  # checksum mismatch: refuse to use a tampered file
        raise HTTPException(409, str(e)) from e
    return {"mode": "pinned", **info}


@router.delete("/models/active")
def clear_active_model():
    versions.clear_active(CONFIG.paths.results)
    return get_active_model()


# ----------------------------------------------------------------------------- bank heartbeat

def _age_seconds(ts: datetime | None) -> float | None:
    if ts is None:
        return None
    if ts.tzinfo is None:  # sqlite drops the timezone
        ts = ts.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - ts).total_seconds()


def heartbeat_row(hb: BankHeartbeat | None, bank_id: int) -> dict:
    if hb is None:
        return {"bank_id": bank_id, "online": False, "status": "never seen", "last_seen": None,
                "seconds_ago": None}
    age = _age_seconds(hb.last_seen)
    online = age is not None and age < ONLINE_SECONDS and hb.status != "finished"
    return {"bank_id": bank_id, "online": online, "status": hb.status if online else "offline",
            "last_status": hb.status, "round": hb.round, "cpu_percent": hb.cpu_percent,
            "ram_mb": hb.ram_mb, "ram_percent": hb.ram_percent, "gpu_name": hb.gpu_name,
            "gpu_mem_mb": hb.gpu_mem_mb, "host": hb.host,
            "last_seen": hb.last_seen.isoformat() if hb.last_seen else None,
            "seconds_ago": None if age is None else round(age, 1)}


@router.get("/banks/status")
def banks_status(db: Session = Depends(get_db)):
    beats = {h.bank_id: h for h in db.scalars(select(BankHeartbeat)).all()}
    ids = sorted(set(range(1, CONFIG.fl.num_banks + 1)) | set(beats))
    return [heartbeat_row(beats.get(i), i) for i in ids]


# ----------------------------------------------------------------------------- communication cost

@router.get("/runs/{run_id}/cost")
def run_cost(run_id: int, db: Session = Depends(get_db)):
    run = _run(db, run_id)
    clients = db.scalars(select(ClientMetric).where(ClientMetric.run_id == run.id)).all()
    rounds = db.scalars(select(RoundMetric).where(RoundMetric.run_id == run.id)
                        .order_by(RoundMetric.round)).all()
    banks: dict[int, dict] = {}
    for c in clients:
        b = banks.setdefault(c.bank_id, {"bank_id": c.bank_id, "bytes_up": 0, "train_seconds": 0.0,
                                         "rounds": 0, "verified": 0})
        b["bytes_up"] += c.update_bytes or 0
        b["train_seconds"] += c.train_seconds or 0.0
        b["rounds"] += 1
        b["verified"] += 1 if c.model_verified else 0
    per_round = [{"round": r.round, "bytes_up": r.bytes_up, "bytes_down": r.bytes_down,
                  "round_seconds": r.round_seconds} for r in rounds if r.round > 0]
    return {"total_bytes_up": sum(b["bytes_up"] for b in banks.values()),
            "total_bytes_down": sum(r["bytes_down"] or 0 for r in per_round),
            "raw_rows_sent": 0,
            "banks": sorted(banks.values(), key=lambda b: b["bank_id"]),
            "rounds": per_round}


# ----------------------------------------------------------------------------- fairness (Phase 8c)

class FairnessCompute(BaseModel):
    epochs: int = 5


@router.get("/runs/{run_id}/fairness")
def run_fairness(run_id: int, db: Session = Depends(get_db)):
    from api import fairness

    return fairness.view(_run(db, run_id))


@router.post("/runs/{run_id}/fairness")
def compute_fairness(run_id: int, body: FairnessCompute, db: Session = Depends(get_db)):
    """Train the bank-alone (and pooled) baselines for this run's dataset/split in the background."""
    from api import fairness

    run = _run(db, run_id)
    return fairness.compute(run.dataset, run.partition, max(1, min(body.epochs, 30)))


# ----------------------------------------------------------------------------- exports

@router.get("/runs/{run_id}/export/{table}.csv")
def export_csv(run_id: int, table: str, db: Session = Depends(get_db)):
    if table not in reports.TABLES:
        raise HTTPException(404, f"Unknown table {table}; use one of {', '.join(reports.TABLES)}")
    run = _run(db, run_id)
    return Response(reports.csv_bytes(db, run, table), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{run.name}_{table}.csv"'})


@router.get("/runs/{run_id}/report.pdf")
def export_pdf(run_id: int, db: Session = Depends(get_db)):
    run = _run(db, run_id)
    return Response(reports.pdf_bytes(db, run), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{run.name}_report.pdf"'})
