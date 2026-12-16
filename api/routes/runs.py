"""Runs, rounds, clients, alerts, and starting a new run."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from api import launcher
from api.auth import CurrentUser, current_user
from api.db import get_db
from api.models import Alert, ClientMetric, RoundMetric, Run
from api.schemas import AlertOut, ClientOut, RoundOut, RunOut, StartRun

router = APIRouter(prefix="/api", tags=["runs"])


def _run(db: Session, run_id: int) -> Run:
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, f"Run {run_id} not found")
    return run


@router.get("/runs", response_model=list[RunOut])
def list_runs(limit: int = 200, db: Session = Depends(get_db)):
    return db.scalars(select(Run).order_by(Run.started_at.desc()).limit(limit)).all()


@router.get("/runs/active")
def active_run():
    return launcher.active()


@router.post("/runs")
def start_run(req: StartRun):
    if req.secure_agg and (req.defense != "none" or req.attack != "none"):
        raise HTTPException(400, "Secure aggregation hides individual updates, so it cannot be combined "
                                 "with attack detection. Turn one of them off.")
    try:
        return launcher.start(req)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/runs/{run_id}", response_model=RunOut)
def get_run(run_id: int, db: Session = Depends(get_db)):
    return _run(db, run_id)


class RunControl(BaseModel):
    action: Literal["pause", "resume", "stop"]


@router.post("/runs/{run_id}/control")
def control_run(run_id: int, body: RunControl, db: Session = Depends(get_db),
                user: CurrentUser = Depends(current_user)):
    """Phase 8c: pause / resume / stop a running run (takes effect before the next round)."""
    from fedguard.config import CONFIG
    from fedguard.server import control

    run = _run(db, run_id)
    if run.status not in ("running", "paused"):
        raise HTTPException(409, f"Run {run.name} is {run.status}; only a running run can be controlled.")
    state = {"pause": "paused", "resume": "running", "stop": "stop"}[body.action]
    info = control.set_state(CONFIG.paths.results / "runs" / run.name, state, by=user.username)
    return {"run": run.name, **info}


@router.delete("/runs/{run_id}")
def delete_run(run_id: int, db: Session = Depends(get_db)):
    db.delete(_run(db, run_id))
    db.commit()
    return {"deleted": run_id}


@router.get("/runs/{run_id}/rounds", response_model=list[RoundOut])
def run_rounds(run_id: int, after: int = -1, db: Session = Depends(get_db)):
    _run(db, run_id)
    q = select(RoundMetric).where(RoundMetric.run_id == run_id, RoundMetric.round > after)
    return db.scalars(q.order_by(RoundMetric.round)).all()


@router.get("/runs/{run_id}/clients", response_model=list[ClientOut])
def run_clients(run_id: int, db: Session = Depends(get_db)):
    _run(db, run_id)
    q = select(ClientMetric).where(ClientMetric.run_id == run_id)
    return db.scalars(q.order_by(ClientMetric.round, ClientMetric.bank_id)).all()


@router.get("/runs/{run_id}/alerts", response_model=list[AlertOut])
def run_alerts(run_id: int, db: Session = Depends(get_db)):
    _run(db, run_id)
    return db.scalars(select(Alert).where(Alert.run_id == run_id).order_by(Alert.round, Alert.bank_id)).all()


@router.get("/alerts", response_model=list[AlertOut])
def recent_alerts(limit: int = 100, db: Session = Depends(get_db)):
    return db.scalars(select(Alert).order_by(Alert.id.desc()).limit(limit)).all()
