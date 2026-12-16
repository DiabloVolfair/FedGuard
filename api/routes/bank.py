"""Phase 8: the bank portal API. Every endpoint is about ONE bank: a bank admin's own bank
(taken from the login token), or any bank for the server admin (?bank_id=...)."""

from __future__ import annotations

import re
import time

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from api import bank_data, predictor, scanner
from api.auth import CurrentUser, bank_scope, current_user
from api.db import get_db
from api.models import BankHeartbeat, BankSetting, ClientMetric, Upload

router = APIRouter(prefix="/api/bank", tags=["bank portal"])

MAX_UPLOAD_MB = 60


@router.get("/status")
def status(bank_id: int = Depends(bank_scope), db: Session = Depends(get_db)):
    """Phase 8b: this bank's own heartbeat (is my training node online, CPU/RAM/GPU)."""
    from api.routes.ops import heartbeat_row

    return heartbeat_row(db.get(BankHeartbeat, bank_id), bank_id)


@router.get("/summary")
def summary(bank_id: int = Depends(bank_scope), db: Session = Depends(get_db)):
    q = bank_data.data_quality(bank_id)
    sec = bank_data.security(db, bank_id)
    tr = bank_data.training(db, bank_id)
    uploads = db.scalars(select(Upload).where(Upload.bank_id == bank_id)).all()
    return {"bank_id": bank_id,
            "rows": q.get("rows"), "fraud": q.get("fraud"), "fraud_rate": q.get("fraud_rate"),
            "share_of_federation": q.get("share_of_federation"),
            "issues": sum(1 for c in q.get("checks", []) if not c["ok"]),
            "status": sec["status"], "current_trust": sec["current_trust"], "times_flagged": sec["times_flagged"],
            "latest_run": tr["run"], "runs_joined": len(bank_data.runs_with_bank(db, bank_id)),
            "uploads": len(uploads), "uploads_flagged": sum(u.flagged for u in uploads),
            "privacy": _privacy(db, bank_id)}


@router.get("/data")
def data(bank_id: int = Depends(bank_scope), dataset: str = "paysim", partition: str = "non_iid"):
    return bank_data.data_quality(bank_id, dataset, partition)


@router.get("/runs")
def runs(bank_id: int = Depends(bank_scope), db: Session = Depends(get_db)):
    return bank_data.runs_with_bank(db, bank_id)


@router.get("/training")
def training(bank_id: int = Depends(bank_scope), run_id: int | None = None, db: Session = Depends(get_db)):
    if run_id is not None and not db.scalars(select(ClientMetric.id).where(
            ClientMetric.run_id == run_id, ClientMetric.bank_id == bank_id)).first():
        raise HTTPException(404, "Your bank did not take part in that run.")
    return bank_data.training(db, bank_id, run_id)


@router.get("/security")
def security(bank_id: int = Depends(bank_scope), db: Session = Depends(get_db)):
    return bank_data.security(db, bank_id)


@router.get("/logs")
def logs(bank_id: int = Depends(bank_scope), limit: int = 200, db: Session = Depends(get_db)):
    return bank_data.logs(db, bank_id, min(limit, 1000))


@router.get("/fairness")
def bank_fairness(bank_id: int = Depends(bank_scope), db: Session = Depends(get_db)):
    """Phase 8c: this bank's own line of the fairness view (alone vs federated), latest run."""
    from api import fairness

    t = bank_data.training(db, bank_id)
    if not t["run"]:
        return {"available": False}
    from api.models import Run

    v = fairness.view(db.get(Run, t["run"]["id"]))
    mine = next((b for b in v["banks"] if b["bank_id"] == bank_id), None)
    return {"available": mine is not None, "run": v["run"], "federated": v["federated"], "mine": mine}


@router.get("/console")
def console(bank_id: int = Depends(bank_scope), after_id: int = 0, db: Session = Depends(get_db)):
    """Phase 8c: live console. Lines written by THIS bank's training node, newest last."""
    from api.models import BankEvent
    from api.routes.ops import heartbeat_row

    q = select(BankEvent).where(BankEvent.bank_id == bank_id)
    if after_id:
        q = q.where(BankEvent.id > after_id).order_by(BankEvent.id).limit(500)
        rows = db.scalars(q).all()
    else:
        rows = list(reversed(db.scalars(q.order_by(BankEvent.id.desc()).limit(150)).all()))
    return {"status": heartbeat_row(db.get(BankHeartbeat, bank_id), bank_id),
            "lines": [{"id": e.id, "level": e.level, "message": e.message,
                       "time": e.created_at.isoformat() if e.created_at else None} for e in rows]}


# ----------------------------------------------------------------------------- privacy

class PrivacyIn(BaseModel):
    dp_mode: str = Field(pattern="^(default|on|off)$")
    target_epsilon: float = Field(5.0, ge=0.5, le=50)


def _privacy(db: Session, bank_id: int) -> dict:
    s = db.get(BankSetting, bank_id)
    spent = db.execute(select(ClientMetric.run_id, ClientMetric.round, ClientMetric.epsilon)
                       .where(ClientMetric.bank_id == bank_id, ClientMetric.epsilon.is_not(None))
                       .order_by(ClientMetric.run_id.desc(), ClientMetric.round)).all()
    last = spent[0].run_id if spent else None
    return {"dp_mode": s.dp_mode if s else "default", "target_epsilon": s.target_epsilon if s else 5.0,
            "updated_at": s.updated_at.isoformat() if s and s.updated_at else None,
            "updated_by": s.updated_by if s else None,
            "last_dp_run": last,
            "epsilon_spent": [{"round": r.round, "epsilon": r.epsilon} for r in spent if r.run_id == last]}


@router.get("/privacy")
def get_privacy(bank_id: int = Depends(bank_scope), db: Session = Depends(get_db)):
    return _privacy(db, bank_id)


@router.put("/privacy")
def set_privacy(body: PrivacyIn, bank_id: int = Depends(bank_scope), user: CurrentUser = Depends(current_user),
                db: Session = Depends(get_db)):
    s = db.get(BankSetting, bank_id) or BankSetting(bank_id=bank_id)
    s.dp_mode, s.target_epsilon, s.updated_by = body.dp_mode, body.target_epsilon, user.username
    db.add(s)
    db.commit()
    return _privacy(db, bank_id)


# ----------------------------------------------------------------------------- uploads

def _upload_out(u: Upload, full: bool = False) -> dict:
    out = {"id": u.id, "bank_id": u.bank_id, "filename": u.filename, "rows": u.rows, "has_labels": u.has_labels,
           "status": u.status, "flagged": u.flagged, "model_run": u.model_run, "uploaded_by": u.uploaded_by,
           "created_at": u.created_at.isoformat(), "training": u.training or None}
    s = u.summary or {}
    out["validation"] = s.get("validation")
    out["flagged_rate"] = s.get("flagged_rate")
    if full:
        out["summary"] = s
    return out


def _get_upload(db: Session, upload_id: int, bank_id: int) -> Upload:
    u = db.get(Upload, upload_id)
    if u is None or u.bank_id != bank_id:  # never reveal another bank's uploads
        raise HTTPException(404, "Upload not found.")
    return u


def _model():
    try:
        return predictor.current_model()
    except FileNotFoundError as exc:
        raise HTTPException(409, "No trained global model yet. Run federated training first.") from exc


@router.get("/uploads")
def list_uploads(bank_id: int = Depends(bank_scope), db: Session = Depends(get_db)):
    return [_upload_out(u) for u in db.scalars(select(Upload).where(Upload.bank_id == bank_id)
                                                 .order_by(Upload.created_at.desc())).all()]


@router.post("/uploads")
async def upload(request: Request, filename: str = "upload.csv", bank_id: int = Depends(bank_scope),
                 user: CurrentUser = Depends(current_user), db: Session = Depends(get_db)):
    """Upload a CSV (request body = the file, Content-Type text/csv), validate it, scan it."""
    raw = await request.body()
    if not raw:
        raise HTTPException(400, "The file is empty.")
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_MB} MB. Split it into smaller files.")
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", filename)[-80:] or "upload.csv"
    df, report = scanner.validate(raw)
    u = Upload(bank_id=bank_id, filename=safe, stored_as="", rows=report["rows_valid"],
               has_labels=bool(report.get("has_labels")), status="invalid" if df is None else "uploaded",
               summary={"validation": report}, uploaded_by=user.username)
    db.add(u)
    db.commit()
    if df is None:
        return _upload_out(u, full=True)

    # the file stays in this bank's own folder
    path = scanner.bank_dir(bank_id) / f"upload_{u.id}_{int(time.time())}_{safe}"
    path.write_bytes(raw)
    run, model, scaler = _model()
    summary, flagged_rows = scanner.scan(df, model, scaler)
    from api import drift  # Phase 8c: does this file look like the bank's usual data?

    X_new, _ = scanner.features(df, scaler)
    summary["drift"] = drift.check(X_new, scaler.features, drift.reference_for(bank_id))
    flagged_rows.to_csv(path.with_name(f"flagged_upload_{u.id}.csv"), index=False)
    u.stored_as, u.model_run, u.status, u.flagged = str(path.name), run, "scanned", summary["flagged"]
    u.summary = {"validation": report, **summary}
    db.commit()
    return _upload_out(u, full=True)


@router.get("/uploads/{upload_id}")
def get_upload(upload_id: int, bank_id: int = Depends(bank_scope), db: Session = Depends(get_db)):
    return _upload_out(_get_upload(db, upload_id, bank_id), full=True)


@router.get("/uploads/{upload_id}/explain")
def explain_upload_row(upload_id: int, row: int, bank_id: int = Depends(bank_scope), db: Session = Depends(get_db)):
    """Phase 8c: SHAP explanation of one transaction of an upload ("why was this flagged?")."""
    from api import drift, shapley

    u = _get_upload(db, upload_id, bank_id)
    p = scanner.bank_dir(bank_id) / (u.stored_as or "")
    if not u.stored_as or not p.exists():
        raise HTTPException(404, "The uploaded file is no longer in the bank's folder.")
    df, _ = scanner.validate(p.read_bytes())
    if df is None or not 1 <= row <= len(df):
        raise HTTPException(404, f"No row {row} in this file.")
    run, model, scaler = _model()
    X, _ = scanner.features(df.iloc[[row - 1]].reset_index(drop=True), scaler)
    ref = drift.reference_for(bank_id)
    background = ref[scaler.features].to_numpy("float32") if ref is not None else X
    raw = df.iloc[row - 1][scanner.REQUIRED].to_dict()
    return {"row": row, "model": run, **shapley.explain_row(model, X[0], raw, background, scaler.features)}


@router.get("/uploads/{upload_id}/flagged.csv")
def flagged_csv(upload_id: int, bank_id: int = Depends(bank_scope), db: Session = Depends(get_db)):
    u = _get_upload(db, upload_id, bank_id)
    p = scanner.bank_dir(bank_id) / f"flagged_upload_{u.id}.csv"
    if not p.exists():
        raise HTTPException(404, "No flagged transactions file for this upload.")
    return FileResponse(p, media_type="text/csv", filename=f"flagged_{u.filename}")


@router.post("/uploads/{upload_id}/train")
def train_upload(upload_id: int, bank_id: int = Depends(bank_scope), db: Session = Depends(get_db)):
    """Fine-tune a copy of the global model on this labelled upload, locally, and add the data
    to this bank's training set for the next federated round."""
    import pandas as pd

    u = _get_upload(db, upload_id, bank_id)
    if u.status == "invalid":
        raise HTTPException(400, "This upload did not pass validation.")
    if not u.has_labels:
        raise HTTPException(400, "This file has no isFraud column, so the model cannot learn from it.")
    p = scanner.bank_dir(bank_id) / u.stored_as
    if not u.stored_as or not p.exists():
        raise HTTPException(404, "The uploaded file is no longer in the bank's folder.")
    df, _ = scanner.validate(p.read_bytes())
    run, model, scaler = _model()
    try:
        result = scanner.fine_tune(df if df is not None else pd.DataFrame(), model, scaler, bank_id, u.id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    u.training, u.status = {**result, "base_model": run}, "trained"
    db.commit()
    return _upload_out(u, full=True)


@router.delete("/uploads/{upload_id}")
def delete_upload(upload_id: int, bank_id: int = Depends(bank_scope), db: Session = Depends(get_db)):
    u = _get_upload(db, upload_id, bank_id)
    d = scanner.bank_dir(bank_id)
    for p in [d / u.stored_as if u.stored_as else None, d / f"flagged_upload_{u.id}.csv",
              d / f"finetuned_upload_{u.id}.pt", d / "contrib" / f"upload_{u.id}.csv"]:
        if p is not None and p.is_file():
            p.unlink()
    db.delete(u)
    db.commit()
    return {"deleted": upload_id}
