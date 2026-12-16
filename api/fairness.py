"""Phase 8c: fairness view. Does every bank gain from joining the federation?

For each bank we compare, on the same global test set:
  * alone      a model trained only on that bank's own data (the local-only baseline)
  * federated  the global model of a federated run
  * pooled     all data in one place (the centralized upper bound, not allowed in practice)

The local-only numbers come from the baseline experiment
(python -m fedguard.baselines.centralized), saved as experiments/results/baseline_<dataset>_<split>.csv.
The dashboard can start that experiment in the background.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pandas as pd

from fedguard.config import CONFIG

_jobs: dict[str, subprocess.Popen] = {}
METRICS = ("f1", "precision", "recall", "pr_auc")


def baseline_path(dataset: str, partition: str):
    return CONFIG.paths.results / f"baseline_{dataset}_{partition}.csv"


def computing(dataset: str, partition: str) -> bool:
    p = _jobs.get(f"{dataset}/{partition}")
    return p is not None and p.poll() is None


def compute(dataset: str, partition: str, epochs: int) -> dict:
    key = f"{dataset}/{partition}"
    if computing(dataset, partition):
        return {"started": False, "computing": True}
    log = CONFIG.paths.results / f"baseline_{dataset}_{partition}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        _jobs[key] = subprocess.Popen(
            [sys.executable, "-m", "fedguard.baselines.centralized", "--mode", "both", "--dataset", dataset,
             "--scheme", partition, "--epochs", str(epochs)],
            cwd=CONFIG.paths.root, env={**os.environ, "PYTHONUNBUFFERED": "1"}, stdout=f, stderr=subprocess.STDOUT)
    return {"started": True, "computing": True}


def view(run) -> dict:
    """Per-bank comparison for a finished run."""
    p = baseline_path(run.dataset, run.partition)
    out = {"run": run.name, "dataset": run.dataset, "partition": run.partition,
           "federated": {"f1": run.final_f1, "pr_auc": run.final_pr_auc},
           "computing": computing(run.dataset, run.partition), "available": p.exists(), "banks": [],
           "pooled": None}
    if not p.exists():
        return out
    df = pd.read_csv(p)
    for _, r in df.iterrows():
        row = {k: (None if pd.isna(r.get(k)) else float(r[k])) for k in METRICS}
        if r["model"] == "centralized":
            out["pooled"] = row
        elif str(r["model"]).startswith("bank_"):
            bank = int(str(r["model"]).split("_")[1].split()[0])
            gain = None if run.final_pr_auc is None or row["pr_auc"] is None else run.final_pr_auc - row["pr_auc"]
            out["banks"].append({"bank_id": bank, "rows": int(r["rows"]), "alone": row,
                                 "gain_pr_auc": gain, "gain_f1": None if run.final_f1 is None or row["f1"] is None
                                 else run.final_f1 - row["f1"]})
    gains = [b["gain_pr_auc"] for b in out["banks"] if b["gain_pr_auc"] is not None]
    out["all_gain"] = bool(gains) and all(g >= 0 for g in gains)
    out["biggest_winner"] = max(out["banks"], key=lambda b: b["gain_pr_auc"] or -1)["bank_id"] if gains else None
    out["updated"] = pd.Timestamp(p.stat().st_mtime, unit="s").isoformat()
    return out
