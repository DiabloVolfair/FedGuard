"""Overview numbers, bank statistics, live updates and prediction."""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api import launcher, predictor
from api.auth import CurrentUser, current_user, require_admin, ws_user
from api.db import get_db, session
from api.models import Alert, ClientMetric, Prediction, RoundMetric, Run
from api.schemas import ClientOut, PredictionOut, RoundOut, Transaction
from fedguard.config import CONFIG

router = APIRouter(prefix="/api", tags=["overview"])


@router.get("/health")
def health():
    try:
        with session() as s:
            s.execute(select(1))
        db = "ok"
    except Exception as exc:  # noqa: BLE001
        db = f"error: {exc.__class__.__name__}"
    return {"status": "ok", "database": db}


@router.get("/overview", dependencies=[Depends(require_admin)])
def overview(db: Session = Depends(get_db)):
    latest = db.scalars(select(Run).where(Run.status == "finished").order_by(Run.finished_at.desc())).first()
    return {
        "runs_total": db.scalar(select(func.count(Run.id))) or 0,
        "runs_running": db.scalar(select(func.count(Run.id)).where(Run.status == "running")) or 0,
        "alerts_total": db.scalar(select(func.count(Alert.id))) or 0,
        "best_f1": db.scalar(select(func.max(Run.final_f1))),
        "latest": None if latest is None else {
            "id": latest.id, "name": latest.name, "final_f1": latest.final_f1,
            "final_pr_auc": latest.final_pr_auc, "num_banks": latest.num_banks, "rounds": latest.rounds,
            "strategy": latest.strategy, "dp_enabled": latest.dp_enabled, "defense": latest.defense},
        "active": launcher.active(),
    }


@router.get("/notifications")
def notifications(after_id: int = 0, limit: int = 30, user: CurrentUser = Depends(current_user),
                  db: Session = Depends(get_db)):
    """Phase 8c: alerts for the bell in the dashboard. The admin sees all; a bank only its own."""
    q = select(Alert, Run.name).join(Run, Run.id == Alert.run_id)
    if not user.is_admin:
        q = q.where(Alert.bank_id == user.bank_id)
    if after_id:
        q = q.where(Alert.id > after_id)
    rows = db.execute(q.order_by(Alert.id.desc()).limit(min(limit, 100))).all()
    from api import notify

    return {"email_on": notify.configured(),
            "items": [{"id": a.id, "kind": a.kind, "bank_id": a.bank_id, "round": a.round, "run": name,
                       "run_id": a.run_id, "message": a.message,
                       "time": a.created_at.isoformat() if a.created_at else None} for a, name in rows]}


@router.get("/datasets", dependencies=[Depends(require_admin)])
def datasets():
    """Phase 8d: which datasets are prepared on this machine, and with which bank splits."""
    from fedguard.data.loader import DATASETS

    out = []
    for name, desc in DATASETS.items():
        parts_dir = CONFIG.paths.data_partitions / name
        parts = sorted(p.name for p in parts_dir.glob("*") if (p / "stats.csv").exists()) if parts_dir.exists() else []
        meta_path = CONFIG.paths.data_processed / name / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        out.append({"name": name, "description": desc, "ready": bool(parts) and meta_path.exists(),
                    "partitions": parts, "features": meta.get("num_features"),
                    "train": meta.get("train"), "test": meta.get("test")})
    return out


@router.get("/banks", dependencies=[Depends(require_admin)])
def banks(dataset: str = "paysim", partition: str = "non_iid"):
    """Data held by each bank (from the Phase 1 partition statistics)."""
    meta_path = CONFIG.paths.data_processed / dataset / "meta.json"
    stats_path = CONFIG.paths.data_partitions / dataset / partition / "stats.csv"
    if not stats_path.exists():
        raise HTTPException(404, f"No partition for {dataset}/{partition}. Run: python -m fedguard.data.prepare --both")
    import pandas as pd

    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return {"dataset": dataset, "partition": partition,
            "banks": pd.read_csv(stats_path).to_dict(orient="records"),
            "test": meta.get("test"), "features": meta.get("features", []),
            "bank_groups": (meta.get("bank_groups_by_partition") or {}).get(partition)}


@router.post("/predict", response_model=PredictionOut, dependencies=[Depends(current_user)])
def predict(t: Transaction, db: Session = Depends(get_db)):
    data = t.model_dump()
    try:
        out = predictor.predict(data, data.pop("run_name"))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    db.add(Prediction(run_name=out["run_name"], probability=out["probability"], is_fraud=out["is_fraud"],
                      transaction=data))
    db.commit()
    return out


@router.websocket("/ws/runs/{run_id}")
async def live(ws: WebSocket, run_id: int, token: str | None = None):
    """Pushes new rounds / bank metrics of a run every second until it finishes.
    Server admin only; the login token comes as ?token=... (browsers cannot set WebSocket headers)."""
    await ws.accept()
    try:
        with session() as s:
            user = ws_user(token, s)
    except HTTPException as exc:
        await ws.send_json({"error": exc.detail})
        await ws.close(code=4401)
        return
    if not user.is_admin:
        await ws.send_json({"error": "Only the federation admin can watch live runs."})
        await ws.close(code=4403)
        return
    last_round, last_client, sent_status = -1, 0, None
    try:
        while True:
            with session() as s:
                run = s.get(Run, run_id)
                if run is None:
                    await ws.send_json({"error": "run not found"})
                    break
                rounds = s.scalars(select(RoundMetric).where(RoundMetric.run_id == run_id,
                                                            RoundMetric.round > last_round)
                                   .order_by(RoundMetric.round)).all()
                clients = s.scalars(select(ClientMetric).where(ClientMetric.run_id == run_id,
                                                              ClientMetric.id > last_client)
                                    .order_by(ClientMetric.id)).all()
                status = run.status
            if rounds or clients or status != sent_status:
                sent_status = status
                last_round = rounds[-1].round if rounds else last_round
                last_client = clients[-1].id if clients else last_client
                await ws.send_json({
                    "status": status,
                    "rounds": [RoundOut.model_validate(r).model_dump() for r in rounds],
                    "clients": [ClientOut.model_validate(c).model_dump() for c in clients],
                })
            if status not in ("running", "paused"):
                await ws.send_json({"status": status, "rounds": [], "clients": []})
                break
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return
    await ws.close()
