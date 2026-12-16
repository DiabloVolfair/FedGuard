"""Phase 8: what a bank sees about itself in its portal.

data_quality   checks on the bank's own training file and how its data differs from the
               federation (using only aggregate statistics: per-feature means and counts)
training       this bank's loss, update size, epsilon and trust in each round of a run
security       how often this bank was flagged, why, and what usually causes it
logs           one timeline of this bank's events (rounds, alerts, uploads)
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.models import Alert, ClientMetric, RoundMetric, Run, Upload
from fedguard.config import CONFIG
from fedguard.data.loader import LABEL
from fedguard.data.preprocess import PAYSIM_TYPES

FEATURE_TEXT = None  # filled lazily from api.scanner (avoids a torch import at startup)


def _feature_text() -> dict:
    global FEATURE_TEXT
    if FEATURE_TEXT is None:
        from api.scanner import FEATURE_TEXT as ft

        FEATURE_TEXT = ft
    return FEATURE_TEXT


def _bank_file(bank_id: int, dataset: str, partition: str):
    return CONFIG.paths.data_partitions / dataset / partition / f"bank_{bank_id}.csv"


@lru_cache(maxsize=32)
def _stats(path: str, mtime: float) -> dict:
    """Aggregate statistics of one bank file (the same kind a bank shares for the federated scaler)."""
    df = pd.read_csv(path, dtype=np.float32)
    y = df.pop(LABEL)
    return {"n": len(df), "fraud": int(y.sum()), "mean": df.mean().to_dict(), "std": df.std().to_dict(),
            "nan": int(df.isna().sum().sum()), "dups": int(df.duplicated().sum()),
            "extreme": int((df.abs() > 10).any(axis=1).sum()), "columns": list(df.columns)}


def bank_stats(bank_id: int, dataset: str = "paysim", partition: str = "non_iid") -> dict | None:
    p = _bank_file(bank_id, dataset, partition)
    if not p.exists():
        return None
    return _stats(str(p), p.stat().st_mtime)


def federation_stats(dataset: str, partition: str) -> dict | None:
    """Federation-wide means from each bank's aggregate (n, mean) only: no rows are combined."""
    files = sorted((CONFIG.paths.data_partitions / dataset / partition).glob("bank_*.csv"))
    stats = [_stats(str(p), p.stat().st_mtime) for p in files]
    if not stats:
        return None
    n = sum(s["n"] for s in stats)
    cols = stats[0]["columns"]
    mean = {c: sum(s["mean"][c] * s["n"] for s in stats) / n for c in cols}
    return {"n": n, "fraud": sum(s["fraud"] for s in stats), "mean": mean, "banks": len(stats)}


def data_quality(bank_id: int, dataset: str = "paysim", partition: str = "non_iid") -> dict:
    s = bank_stats(bank_id, dataset, partition)
    if s is None:
        return {"available": False, "message": f"No training file for bank {bank_id} ({dataset}/{partition})."}
    fed = federation_stats(dataset, partition)
    ft = _feature_text()
    rate = s["fraud"] / max(s["n"], 1)
    fed_rate = fed["fraud"] / max(fed["n"], 1)

    checks = [
        {"check": "Missing values", "ok": s["nan"] == 0, "value": s["nan"],
         "tip": "Fill or drop empty fields before training; the model cannot use them."},
        {"check": "Duplicate rows", "ok": s["dups"] <= 0.01 * s["n"], "value": s["dups"],
         "tip": "Many duplicates usually mean a double export; they over-weight those transactions."},
        {"check": "Extreme values (more than 10 std from the federation average)", "ok": s["extreme"] <= 0.01 * s["n"],
         "value": s["extreme"],
         "tip": "Check units and scaling (e.g. amounts in paise instead of rupees). Wrongly scaled "
                "columns make your model updates look like an attack to the server."},
        {"check": "Enough fraud examples to learn from", "ok": s["fraud"] >= 20, "value": s["fraud"],
         "tip": "With very few fraud cases your bank learns little locally; it relies more on the federation."},
    ]
    # drift: how far this bank's average is from the federation's, per feature
    drift = []
    for c in s["columns"]:
        if c.startswith("type_") or c in ("orig_zero_after", "dest_zero_before"):
            diff = s["mean"][c] - fed["mean"][c]  # difference in share (0..1)
            drift.append({"feature": ft.get(c, c), "kind": "share", "bank": s["mean"][c],
                          "federation": fed["mean"][c], "difference": diff, "large": abs(diff) > 0.15})
        else:
            # the training files are standardised with the federated scaler (federation std = 1),
            # so the difference of means is already in "standard deviations"
            diff = s["mean"][c] - fed["mean"][c]
            drift.append({"feature": ft.get(c, c), "kind": "std", "bank": s["mean"][c],
                          "federation": fed["mean"][c], "difference": diff, "large": abs(diff) > 0.5})
    types = [{"type": t, "bank": s["mean"].get(f"type_{t}", 0.0), "federation": fed["mean"].get(f"type_{t}", 0.0)}
             for t in PAYSIM_TYPES]
    return {"available": True, "bank_id": bank_id, "dataset": dataset, "partition": partition,
            "rows": s["n"], "fraud": s["fraud"], "fraud_rate": rate,
            "federation": {"rows": fed["n"], "fraud": fed["fraud"], "fraud_rate": fed_rate, "banks": fed["banks"]},
            "share_of_federation": s["n"] / max(fed["n"], 1),
            "checks": checks, "drift": drift, "types": types}


def _run_for(db: Session, bank_id: int, run_id: int | None) -> Run | None:
    if run_id is not None:
        return db.get(Run, run_id)
    sub = select(ClientMetric.run_id).where(ClientMetric.bank_id == bank_id)
    return db.scalars(select(Run).where(Run.id.in_(sub)).order_by(Run.started_at.desc())).first()


def runs_with_bank(db: Session, bank_id: int, limit: int = 100) -> list[dict]:
    sub = select(ClientMetric.run_id).where(ClientMetric.bank_id == bank_id)
    runs = db.scalars(select(Run).where(Run.id.in_(sub)).order_by(Run.started_at.desc()).limit(limit)).all()
    return [{"id": r.id, "name": r.name, "status": r.status, "rounds": r.rounds, "final_f1": r.final_f1,
             "dp_enabled": r.dp_enabled, "defense": r.defense, "attack": r.attack,
             "attacker": str(bank_id) in (r.malicious_banks or "").split(","),
             "started_at": r.started_at.isoformat() if r.started_at else None} for r in runs]


def training(db: Session, bank_id: int, run_id: int | None = None) -> dict:
    run = _run_for(db, bank_id, run_id)
    if run is None:
        return {"run": None, "rounds": []}
    mine = {c.round: c for c in db.scalars(select(ClientMetric).where(
        ClientMetric.run_id == run.id, ClientMetric.bank_id == bank_id)).all()}
    glob = {r.round: r for r in db.scalars(select(RoundMetric).where(RoundMetric.run_id == run.id)).all()}
    others = db.execute(select(ClientMetric.round, func.avg(ClientMetric.train_loss), func.avg(ClientMetric.update_norm))
                        .where(ClientMetric.run_id == run.id, ClientMetric.bank_id != bank_id)
                        .group_by(ClientMetric.round)).all()
    others = {r: (loss, norm) for r, loss, norm in others}
    rows = []
    for rnd in sorted(set(mine) | {r for r in glob if r > 0}):
        c, g = mine.get(rnd), glob.get(rnd)
        rows.append({"round": rnd,
                     "train_loss": c.train_loss if c else None, "update_norm": c.update_norm if c else None,
                     "epsilon": c.epsilon if c else None, "trust": c.trust if c else None,
                     "flagged": c.flagged if c else None, "included": c.included if c else None,
                     "num_examples": c.num_examples if c else None,
                     "others_loss": others.get(rnd, (None, None))[0], "others_norm": others.get(rnd, (None, None))[1],
                     "global_f1": g.f1 if g else None, "global_pr_auc": g.pr_auc if g else None,
                     # Phase 8b: what this bank sent, how long it took, and whether the model it got was intact
                     "update_bytes": c.update_bytes if c else None, "train_seconds": c.train_seconds if c else None,
                     "model_verified": c.model_verified if c else None,
                     "model_sha256": glob[rnd - 1].model_sha256 if (rnd - 1) in glob else None})
    return {"run": {"id": run.id, "name": run.name, "status": run.status, "strategy": run.strategy,
                    "rounds": run.rounds, "final_f1": run.final_f1, "dp_enabled": run.dp_enabled,
                    "defense": run.defense, "secure_agg": run.secure_agg},
            "rounds": rows}


CAUSES = [
    {"cause": "Wrongly scaled or corrupted data",
     "check": "Data quality page: extreme values, units, a column filled with zeros."},
    {"cause": "A bug in the local training setup",
     "check": "Learning rate or number of local epochs much higher than the other banks; an old model version."},
    {"cause": "Very different customers (honest but unusual data)",
     "check": "Data quality page: large drift in transaction types. Trust recovers by itself over clean rounds."},
    {"cause": "A compromised or misused training node",
     "check": "If none of the above explain it, check who has access to the training server and its logs."},
]


def security(db: Session, bank_id: int) -> dict:
    rows = db.execute(select(ClientMetric.run_id, ClientMetric.round, ClientMetric.flagged, ClientMetric.included,
                             ClientMetric.trust, ClientMetric.norm_ratio, ClientMetric.cosine)
                      .where(ClientMetric.bank_id == bank_id, ClientMetric.flagged.is_not(None))
                      .order_by(ClientMetric.run_id, ClientMetric.round)).all()
    checked = len(rows)
    flagged = sum(1 for r in rows if r.flagged)
    excluded = sum(1 for r in rows if r.included is False)
    last_run = rows[-1].run_id if rows else None
    trust_series = [{"round": r.round, "trust": r.trust, "flagged": bool(r.flagged)}
                    for r in rows if r.run_id == last_run]
    alerts = db.scalars(select(Alert).where(Alert.bank_id == bank_id).order_by(Alert.created_at.desc()).limit(50)).all()
    current_trust = trust_series[-1]["trust"] if trust_series else None
    status = ("no defence data yet" if not checked else
              "trusted" if (current_trust or 1) >= CONFIG.defense.trust_threshold and not
              (trust_series and trust_series[-1]["flagged"]) else "under review")
    last_run_obj = db.get(Run, last_run) if last_run else None
    return {"bank_id": bank_id, "status": status, "rounds_checked": checked, "times_flagged": flagged,
            "times_excluded": excluded, "current_trust": current_trust,
            "trust_threshold": CONFIG.defense.trust_threshold,
            "last_run": None if last_run_obj is None else {"id": last_run_obj.id, "name": last_run_obj.name,
                                                           "defense": last_run_obj.defense},
            "trust_series": trust_series,
            "alerts": [{"id": a.id, "run_id": a.run_id, "round": a.round, "kind": a.kind, "message": a.message,
                        "created_at": a.created_at.isoformat()} for a in alerts],
            "how_detection_works": "Each round the server compares every bank's update with the others: "
                                   "an update more than 3x larger than the median, or pointing the opposite "
                                   "way (negative cosine), is flagged and left out of that round. Each flag "
                                   "halves your trust score; clean rounds raise it again by 0.1. Below "
                                   f"{CONFIG.defense.trust_threshold} the bank is left out until it recovers.",
            "possible_causes": CAUSES}


def logs(db: Session, bank_id: int, limit: int = 200) -> list[dict]:
    events = []
    runs = {r.id: r for r in db.scalars(select(Run).where(Run.id.in_(
        select(ClientMetric.run_id).where(ClientMetric.bank_id == bank_id)))).all()}
    for r in runs.values():
        events.append({"time": r.started_at.isoformat() if r.started_at else None, "level": "info", "source": "training",
                       "message": f"Joined run '{r.name}' ({r.strategy}, {r.rounds} rounds, "
                                  f"DP {'on' if r.dp_enabled else 'off'}, defence {r.defense}) - {r.status}"
                                  + (f", final global F1 {r.final_f1:.3f}" if r.final_f1 is not None else "")})
    cms = db.scalars(select(ClientMetric).where(ClientMetric.bank_id == bank_id)
                     .order_by(ClientMetric.id.desc()).limit(limit)).all()
    for c in cms:
        r = runs.get(c.run_id)
        t = r.started_at.isoformat() if r and r.started_at else None
        parts = [f"round {c.round}: trained on {c.num_examples:,} rows"]
        if c.train_loss is not None:
            parts.append(f"loss {c.train_loss:.4f}")
        if c.update_norm is not None and not np.isnan(c.update_norm):
            parts.append(f"update size {c.update_norm:.3f}")
        if c.epsilon is not None:
            parts.append(f"epsilon {c.epsilon:.2f}")
        if c.trust is not None:
            parts.append(f"trust {c.trust:.2f}")
        level = "warning" if c.flagged else "info"
        events.append({"time": t, "level": level, "source": f"run {c.run_id}", "round": c.round,
                       "message": ", ".join(parts) + (" - FLAGGED" if c.flagged else "")})
    for a in db.scalars(select(Alert).where(Alert.bank_id == bank_id)).all():
        events.append({"time": a.created_at.isoformat(), "level": "alert", "source": f"run {a.run_id}",
                       "round": a.round, "message": a.message})
    for u in db.scalars(select(Upload).where(Upload.bank_id == bank_id)).all():
        msg = f"Uploaded '{u.filename}' ({u.rows:,} rows) - {u.status}"
        if u.status in ("scanned", "trained"):
            msg += f", {u.flagged:,} flagged by the global model"
        if u.status == "trained":
            msg += ", used for local training"
        events.append({"time": u.created_at.isoformat(), "level": "info", "source": "upload", "message": msg})
    events.sort(key=lambda e: (e["time"] or "", e.get("round") or 0), reverse=True)
    return events[:limit]
