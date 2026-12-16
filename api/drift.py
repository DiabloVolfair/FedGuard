"""Phase 8c: drift warning for bank uploads.

Before a bank scans or trains on a new file, FedGuard checks whether the file looks like the
bank's usual data. For every feature it computes the Population Stability Index (PSI) between
the bank's own training data and the upload:

    PSI = sum over bins of (new% - usual%) * ln(new% / usual%)
    < 0.10 no change     0.10 - 0.25 moderate change     > 0.25 large change

A large change does not mean fraud. It means the model may be less reliable on this file
(e.g. a new customer segment, another currency, a broken export), and training on it would
pull the bank's model away from its usual customers.
Everything is computed inside the bank: the upload and the bank's data never leave it.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from fedguard.config import CONFIG

MODERATE, LARGE = 0.10, 0.25

NICE = {
    "log_amount": "transaction amount", "log_oldbalanceOrg": "sender balance before",
    "log_newbalanceOrig": "sender balance after", "log_oldbalanceDest": "receiver balance before",
    "log_newbalanceDest": "receiver balance after", "hour_of_day": "time of day", "day_of_month": "day of month",
    "err_balance_orig": "sender balance mismatch", "err_balance_dest": "receiver balance mismatch",
    "orig_zero_after": "accounts emptied", "dest_zero_before": "new/empty receiver accounts",
    "type_CASH_IN": "share of CASH_IN", "type_CASH_OUT": "share of CASH_OUT", "type_DEBIT": "share of DEBIT",
    "type_PAYMENT": "share of PAYMENT", "type_TRANSFER": "share of TRANSFER",
}


@lru_cache(maxsize=16)
def _reference(path: str, mtime: float, n: int = 50_000) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=np.float32)
    df = df.drop(columns=[c for c in ("is_fraud",) if c in df.columns])
    return df.sample(n=min(n, len(df)), random_state=0)


def reference_for(bank_id: int, dataset: str = "paysim", partition: str = "non_iid") -> pd.DataFrame | None:
    p = Path(CONFIG.paths.data_partitions) / dataset / partition / f"bank_{bank_id}.csv"
    if not p.exists():
        return None
    return _reference(str(p), p.stat().st_mtime)


def psi(ref: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    ref, new = ref[np.isfinite(ref)], new[np.isfinite(new)]
    if len(ref) == 0 or len(new) == 0:
        return 0.0
    values = np.unique(ref)
    if len(values) <= 2:  # 0/1 indicator: compare the two shares
        edges = np.array([-np.inf, 0.5, np.inf])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    n = np.histogram(new, edges)[0] / len(new)
    r, n = np.clip(r, 1e-4, None), np.clip(n, 1e-4, None)
    return float(np.sum((n - r) * np.log(n / r)))


def check(X_new: np.ndarray, features: list[str], reference: pd.DataFrame | None) -> dict:
    if reference is None or len(X_new) < 50:
        return {"level": "unknown", "message": "Not enough data to compare with your usual transactions.",
                "features": []}
    rows = []
    for j, f in enumerate(features):
        if f not in reference.columns:
            continue
        ref = reference[f].to_numpy()
        new = X_new[:, j]
        v = psi(ref, new)
        direction = "higher" if np.nanmean(new) > np.nanmean(ref) else "lower"
        rows.append({"feature": f, "label": NICE.get(f, f), "psi": round(v, 3), "direction": direction,
                     "level": "large" if v > LARGE else "moderate" if v > MODERATE else "none"})
    rows.sort(key=lambda r: -r["psi"])
    large = [r for r in rows if r["level"] == "large"]
    moderate = [r for r in rows if r["level"] == "moderate"]
    if large:
        level = "high"
        top = ", ".join(f"{r['label']} ({r['direction']})" for r in large[:3])
        message = (f"This file looks very different from your usual transactions: {top}. "
                   "The model may be less reliable on it. Check that the export is correct before "
                   "training with it, because training would pull your model towards this data.")
    elif len(moderate) >= 2:
        level = "moderate"
        top = ", ".join(r["label"] for r in moderate[:3])
        message = f"Some differences from your usual transactions ({top}). Scores are still usable."
    else:
        level = "none"
        message = "This file looks like your usual transactions."
    return {"level": level, "message": message, "features": rows[:8],
            "max_psi": rows[0]["psi"] if rows else 0.0}
