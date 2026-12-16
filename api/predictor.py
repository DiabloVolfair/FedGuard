"""Scores a single transaction with a trained global model (dashboard Predict page)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from fedguard.config import CONFIG
from fedguard.data.preprocess import Scaler, build_features
from fedguard.models import FraudNet, set_weights


def latest_model_run() -> str | None:
    runs = CONFIG.paths.results / "runs"
    found = sorted(runs.glob("*/global_model.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in found:
        if '"dataset": "paysim"' in (p.parent / "run.json").read_text():
            return p.parent.name
    return None


def current_model():
    """(label, model, scaler) used for Predict and bank-portal scans.

    Phase 8b: if the admin chose an active model version (rollback), that one is used;
    otherwise the final model of the most recent PaySim run."""
    from fedguard.server.versions import get_active

    active = get_active(CONFIG.paths.results)
    if active and (CONFIG.paths.results / active["path"]).exists():
        label = f"{active['run']} (round {active['round']}, active version)"
        model, scaler = _load_path(str(CONFIG.paths.results / active["path"]))
        return label, model, scaler
    run = latest_model_run()
    if not run:
        raise FileNotFoundError("No trained PaySim model yet. Start a run first.")
    model, scaler = _load(run)
    return run, model, scaler


@lru_cache(maxsize=8)
def _load(run_name: str):
    path = CONFIG.paths.results / "runs" / run_name / "global_model.pt"
    if not path.exists():
        raise FileNotFoundError(f"No saved model for run '{run_name}'")
    return _load_path(str(path))


@lru_cache(maxsize=8)
def _load_path(path: str):
    weights = [w.numpy() for w in torch.load(path, weights_only=True)]
    hidden = tuple(w.shape[0] for w in weights[0:-2:2])  # infer layer sizes from the weights
    model = FraudNet(weights[0].shape[1], hidden)
    set_weights(model, weights)
    model.eval()
    scaler = Scaler.load(CONFIG.paths.data_processed / "paysim" / "scaler.json")
    return model, scaler


def explain(t: dict) -> list[str]:
    """Plain-language red flags (the same patterns the engineered features capture)."""
    notes = []
    if t["type"] in ("TRANSFER", "CASH_OUT"):
        notes.append(f"{t['type']}: in PaySim, fraud only happens in TRANSFER and CASH_OUT transactions")
    if t["oldbalanceOrg"] > 0 and t["newbalanceOrig"] == 0:
        notes.append("the sender's account was emptied")
    if abs(t["oldbalanceOrg"] - t["amount"] - t["newbalanceOrig"]) > 0.01:
        notes.append("sender balance does not add up (old - amount != new)")
    if t["oldbalanceDest"] == 0 and t["newbalanceDest"] == 0 and t["amount"] > 0:
        notes.append("receiver balance did not change although money was sent")
    return notes or ["no obvious red flags in the balances"]


def predict(t: dict, run_name: str | None = None) -> dict:
    if run_name:
        model, scaler = _load(run_name)
    else:
        run_name, model, scaler = current_model()
    df = pd.DataFrame([{**{k: t[k] for k in ("step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
                                              "oldbalanceDest", "newbalanceDest")}, "is_fraud": 0}])
    feats = build_features("paysim", df)[scaler.features].to_numpy(np.float32)
    x = torch.as_tensor(scaler.transform(feats))
    prob = float(model.predict_proba(x)[0])
    return {"probability": prob, "is_fraud": prob >= 0.5, "threshold": 0.5, "run_name": run_name,
            "explanation": explain(t)}
