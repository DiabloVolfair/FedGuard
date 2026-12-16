"""Phase 8: a bank uploads its own transactions; the global FedGuard model scans them.

Steps (each a function below, used by api/routes/bank.py):
    1. validate()   check the CSV: required columns, numbers, known transaction types, missing values
    2. scan()       score every transaction with the latest global model and explain the flagged ones
                    (top contributing features + plain-language red flags), summarise where fraud
                    concentrates, and turn that into prevention tips
    3. fine_tune()  (only if the file has an isFraud column) train a copy of the global model on
                    the upload, report before/after on a held-out part, and add the data to this
                    bank's training set so it is used in the next federated round

Privacy: the uploaded file and everything derived from it row-by-row are written only under
data/uploads/bank_<id>/ (this bank's own storage, mounted only into this bank's container).
The shared database stores the summary numbers, not the transactions.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fedguard.config import CONFIG
from fedguard.data.loader import LABEL
from fedguard.data.preprocess import PAYSIM_TYPES, build_features

REQUIRED = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
NUMERIC = [c for c in REQUIRED if c != "type"]
MAX_ROWS = 500_000
THRESHOLD = 0.5

# readable names for the model's input features (used in the explanations)
FEATURE_TEXT = {
    "hour_of_day": "time of day",
    "day_of_month": "day of the month",
    "log_amount": "transaction amount",
    "log_oldbalanceOrg": "sender's balance before",
    "log_newbalanceOrig": "sender's balance after",
    "log_oldbalanceDest": "receiver's balance before",
    "log_newbalanceDest": "receiver's balance after",
    "err_balance_orig": "sender balance does not add up",
    "err_balance_dest": "receiver balance does not add up",
    "orig_zero_after": "sender account emptied",
    "dest_zero_before": "receiver account was empty",
    "type_CASH_IN": "CASH_IN type",
    "type_CASH_OUT": "CASH_OUT type",
    "type_DEBIT": "DEBIT type",
    "type_PAYMENT": "PAYMENT type",
    "type_TRANSFER": "TRANSFER type",
}
AMOUNT_BINS = [0, 1_000, 10_000, 100_000, 1_000_000, np.inf]
AMOUNT_LABELS = ["< 1K", "1K - 10K", "10K - 100K", "100K - 1M", "> 1M"]


def bank_dir(bank_id: int) -> Path:
    d = CONFIG.paths.data_uploads / f"bank_{bank_id}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------- 1. validate

def validate(raw: bytes) -> tuple[pd.DataFrame | None, dict]:
    """Parse and clean an uploaded CSV. Returns (clean rows or None, report)."""
    errors, warnings = [], []
    try:
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    except Exception as exc:  # noqa: BLE001
        return None, {"errors": [f"Could not read the file as CSV ({exc.__class__.__name__})."],
                      "warnings": [], "rows_in": 0, "rows_valid": 0}
    rows_in = len(df)
    if "is_fraud" in df.columns and "isFraud" not in df.columns:
        df = df.rename(columns={"is_fraud": "isFraud"})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        errors.append("Missing required column(s): " + ", ".join(missing)
                      + ". Expected the PaySim format: " + ", ".join(REQUIRED) + " (+ optional isFraud).")
    if rows_in == 0:
        errors.append("The file has no rows.")
    if rows_in > MAX_ROWS:
        errors.append(f"Too many rows ({rows_in:,}). Upload at most {MAX_ROWS:,} rows at a time.")
    if errors:
        return None, {"errors": errors, "warnings": warnings, "rows_in": rows_in, "rows_valid": 0}

    keep = REQUIRED + [c for c in ("isFraud", "nameOrig", "nameDest") if c in df.columns]
    df = df[keep].copy()
    for c in NUMERIC + (["isFraud"] if "isFraud" in df.columns else []):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["type"] = df["type"].astype(str).str.strip().str.upper()

    checks = {
        "missing or non-numeric values": df[NUMERIC].isna().any(axis=1),
        "unknown transaction type": ~df["type"].isin(PAYSIM_TYPES),
        "negative amount or balance": (df[NUMERIC[1:]] < 0).any(axis=1),
    }
    if "isFraud" in df.columns:
        checks["isFraud not 0 or 1"] = ~df["isFraud"].isin([0, 1])
    bad = pd.Series(False, index=df.index)
    for label, mask in checks.items():
        if mask.sum():
            warnings.append(f"{int(mask.sum()):,} row(s) skipped: {label}.")
        bad |= mask
    dups = int(df.duplicated().sum())
    if dups:
        warnings.append(f"{dups:,} duplicate row(s) found (kept; check your export for double entries).")
    df = df[~bad].reset_index(drop=True)
    if df.empty:
        errors.append("No valid rows left after cleaning.")
        return None, {"errors": errors, "warnings": warnings, "rows_in": rows_in, "rows_valid": 0}
    has_labels = "isFraud" in df.columns
    if has_labels:
        df["isFraud"] = df["isFraud"].astype(int)
    else:
        warnings.append("No isFraud column: the file can be scanned, but not used for training.")
    return df, {"errors": [], "warnings": warnings, "rows_in": rows_in, "rows_valid": len(df),
                "has_labels": has_labels}


# ----------------------------------------------------------------------------- 2. scan

def features(df: pd.DataFrame, scaler) -> tuple[np.ndarray, np.ndarray | None]:
    tmp = df[REQUIRED].copy()
    tmp[LABEL] = df["isFraud"] if "isFraud" in df.columns else 0
    f = build_features("paysim", tmp)
    X = scaler.transform(f[scaler.features].to_numpy(np.float32))
    y = f[LABEL].to_numpy(np.int64) if "isFraud" in df.columns else None
    return X, y


def probabilities(model, X: np.ndarray) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 65_536):
            out.append(model.predict_proba(torch.as_tensor(X[i:i + 65_536])).numpy())
    return np.concatenate(out)


def contributions(model, X: np.ndarray) -> np.ndarray:
    """Gradient x input: how much each feature pushed this transaction's fraud score up."""
    x = torch.as_tensor(X).clone().requires_grad_(True)
    model.eval()
    model(x).sum().backward()
    return (x.grad * x).detach().numpy()


def red_flags(row: pd.Series) -> list[str]:
    from api.predictor import explain

    return [n for n in explain(row.to_dict()) if not n.startswith("no obvious")]


def scan(df: pd.DataFrame, model, scaler, top_n: int = 100) -> tuple[dict, pd.DataFrame]:
    """Score all rows. Returns (summary for the database, flagged rows for the bank's folder)."""
    X, y = features(df, scaler)
    prob = probabilities(model, X)
    flagged = prob >= THRESHOLD
    df = df.copy()
    df["fraud_probability"] = prob.round(4)
    df["flagged"] = flagged

    # why: top 3 features per flagged transaction + plain-language red flags
    idx = np.where(flagged)[0]
    reasons = {}
    if len(idx):
        contrib = contributions(model, X[idx])
        names = scaler.features
        for k, i in enumerate(idx):
            top = np.argsort(-contrib[k])[:3]
            feats = [FEATURE_TEXT.get(names[j], names[j]) for j in top if contrib[k][j] > 0]
            reasons[i] = {"features": feats, "flags": red_flags(df.loc[i, REQUIRED])}
    df["reasons"] = ["; ".join(reasons[i]["features"] + reasons[i]["flags"]) if i in reasons else ""
                     for i in range(len(df))]

    amount_bucket = pd.cut(df["amount"], AMOUNT_BINS, labels=AMOUNT_LABELS, right=False)
    by_type = (df.groupby("type").agg(transactions=("flagged", "size"), flagged=("flagged", "sum"),
                                      amount_flagged=("amount", lambda a: float(a[df.loc[a.index, "flagged"]].sum())))
               .reset_index())
    by_amount = (df.groupby(amount_bucket, observed=False).agg(transactions=("flagged", "size"),
                                                              flagged=("flagged", "sum"))
                 .reset_index().rename(columns={"amount": "bucket"}))
    hours = (df["step"] % 24).astype(int)
    by_hour = [int(flagged[hours.to_numpy() == h].sum()) for h in range(24)]

    fl = df[flagged]
    patterns = {
        "transfer_or_cashout": float(fl["type"].isin(["TRANSFER", "CASH_OUT"]).mean()) if len(fl) else 0.0,
        "account_emptied": float(((fl["oldbalanceOrg"] > 0) & (fl["newbalanceOrig"] == 0)).mean()) if len(fl) else 0.0,
        "sender_mismatch": float((np.abs(fl["oldbalanceOrg"] - fl["amount"] - fl["newbalanceOrig"]) > 0.01).mean())
        if len(fl) else 0.0,
        "receiver_unchanged": float(((fl["oldbalanceDest"] == 0) & (fl["newbalanceDest"] == 0)).mean())
        if len(fl) else 0.0,
        "night_share": float(fl["step"].mod(24).between(0, 5).mean()) if len(fl) else 0.0,
        "median_flagged_amount": float(fl["amount"].median()) if len(fl) else 0.0,
    }

    summary = {
        "rows": int(len(df)),
        "flagged": int(flagged.sum()),
        "flagged_rate": float(flagged.mean()),
        "flagged_amount": float(df.loc[flagged, "amount"].sum()),
        "mean_probability": float(prob.mean()),
        "by_type": json.loads(by_type.to_json(orient="records")),
        "by_amount": json.loads(by_amount.astype({"bucket": str}).to_json(orient="records")),
        "by_hour": by_hour,
        "patterns": patterns,
    }
    if y is not None:
        tp = int(((prob >= THRESHOLD) & (y == 1)).sum())
        fp = int(((prob >= THRESHOLD) & (y == 0)).sum())
        fn = int(((prob < THRESHOLD) & (y == 1)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        summary["labels"] = {"actual_fraud": int(y.sum()), "caught": tp, "false_alarms": fp, "missed": fn,
                             "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}
    summary["tips"] = prevention_tips(summary)

    top = df[flagged].sort_values("fraud_probability", ascending=False).head(top_n)
    summary["top_flagged"] = [
        {"row": int(i) + 1, **{c: (r[c] if c == "type" else float(r[c])) for c in REQUIRED},
         **({"isFraud": int(r["isFraud"])} if "isFraud" in df.columns else {}),
         "probability": float(r["fraud_probability"]),
         "features": reasons.get(i, {}).get("features", []), "flags": reasons.get(i, {}).get("flags", [])}
        for i, r in top.iterrows()
    ]
    return summary, df[flagged]


def prevention_tips(s: dict) -> list[dict]:
    """Turn where the flagged fraud concentrates into concrete actions for the bank."""
    p, tips = s["patterns"], []
    if s["flagged"] == 0:
        tips.append({"title": "No suspicious transactions found",
                     "detail": "The global model did not flag anything in this file. Keep scanning new "
                               "batches: patterns change, and the federated model keeps learning."})
        return tips
    if p["transfer_or_cashout"] >= 0.5:
        tips.append({"title": "Watch TRANSFER followed by CASH_OUT",
                     "detail": f"{p['transfer_or_cashout']:.0%} of flagged transactions are TRANSFER or CASH_OUT, "
                               "the typical account-takeover pattern (move money out, then withdraw). Add a "
                               "short hold or a second-factor confirmation on transfers to new payees, and "
                               "on cash-outs from accounts that just received a transfer."})
    if p["account_emptied"] >= 0.4:
        tips.append({"title": "Confirm transactions that empty an account",
                     "detail": f"{p['account_emptied']:.0%} of flagged transactions move the sender's whole "
                               "balance. Require step-up authentication (OTP or call-back) when a single "
                               "transaction takes an account to zero."})
    if p["sender_mismatch"] >= 0.4:
        tips.append({"title": "Reconcile balances",
                     "detail": f"In {p['sender_mismatch']:.0%} of flagged transactions the sender's balance does "
                               "not add up (old - amount != new). Check the ledger for these accounts; if it is "
                               "a data-feed bug, fix the export too, because it also makes your model updates "
                               "look unusual to the federation."})
    if p["receiver_unchanged"] >= 0.4:
        tips.append({"title": "Check receiving (mule) accounts",
                     "detail": f"{p['receiver_unchanged']:.0%} of flagged transactions go to accounts whose balance "
                               "did not change. Review receiving accounts that get large transfers and pass the "
                               "money on immediately; consider limits for newly opened accounts."})
    if p["median_flagged_amount"] > 0:
        tips.append({"title": "Set a review threshold",
                     "detail": f"Half of the flagged transactions are above {p['median_flagged_amount']:,.0f}. Route "
                               "transfers above this amount for manual review, or lower the daily transfer "
                               "limit for accounts without a recent history of such amounts."})
    if p["night_share"] >= 0.3:
        tips.append({"title": "Extra checks at night",
                     "detail": f"{p['night_share']:.0%} of flagged transactions happen between midnight and 6 AM. "
                               "Add step-up verification for high-value transfers in those hours."})
    lab = s.get("labels")
    if lab and lab["missed"] > 0:
        tips.append({"title": "Teach the federation what it missed",
                     "detail": f"The model missed {lab['missed']} known fraud case(s) in this file. Use "
                               "'Train with this data' so your bank learns them locally and shares the "
                               "improvement with the other banks in the next round, without sharing the rows."})
    return tips


# ----------------------------------------------------------------------------- 3. fine-tune

def fine_tune(df: pd.DataFrame, model, scaler, bank_id: int, upload_id: int, cfg=CONFIG,
              epochs: int = 3) -> dict:
    """Train a copy of the global model on the labelled upload; save it and stage the data
    for this bank's next federated round."""
    import copy

    from sklearn.model_selection import train_test_split

    from fedguard.client.trainer import evaluate, make_loader, train
    from fedguard.data.balance import pos_weight

    X, y = features(df, scaler)
    if y is None:
        raise ValueError("This file has no isFraud column, so the model cannot learn from it.")
    if y.sum() < 5 or (y == 0).sum() < 5:
        raise ValueError("Training needs at least 5 fraud and 5 normal transactions in the file.")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=cfg.fl.seed)
    before = evaluate(model, X_te, y_te)
    local = copy.deepcopy(model)
    opt = torch.optim.Adam(local.parameters(), lr=cfg.fl.learning_rate)
    loss = train(local, make_loader(X_tr, y_tr, cfg.fl.batch_size, seed=cfg.fl.seed), opt, epochs,
                 pos_weight=pos_weight(y_tr, cap=cfg.fl.pos_weight_cap))
    after = evaluate(local, X_te, y_te)

    d = bank_dir(bank_id)
    torch.save([p.detach().clone() for p in local.state_dict().values()], d / f"finetuned_upload_{upload_id}.pt")
    contrib = d / "contrib"
    contrib.mkdir(exist_ok=True)
    out = pd.DataFrame(X, columns=scaler.features)
    out[LABEL] = y
    out.to_csv(contrib / f"upload_{upload_id}.csv", index=False)

    keys = ("f1", "precision", "recall", "pr_auc")
    return {"epochs": epochs, "train_rows": int(len(y_tr)), "test_rows": int(len(y_te)),
            "train_loss": float(loss),
            "before": {k: float(before[k]) for k in keys}, "after": {k: float(after[k]) for k in keys},
            "joins_next_round": True}
