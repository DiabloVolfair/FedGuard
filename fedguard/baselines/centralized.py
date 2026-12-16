"""Baselines that every federated result is compared against.

* centralized: all banks' training data pooled in one place (what you could do
  if privacy did not matter). This is the upper bound for federated learning.
* local-only: each bank trains alone on just its own data. This is what banks
  do today without collaboration, and is the lower bound FL should beat.

Usage:
    python -m fedguard.baselines.centralized                 # both, non-IID split
    python -m fedguard.baselines.centralized --mode centralized --epochs 5
    python -m fedguard.baselines.centralized --scheme iid
All models are evaluated on the same global test set.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from fedguard.data.loader import DATASET_NAMES  # noqa: E402
from fedguard.client.trainer import evaluate, make_loader, train
from fedguard.config import CONFIG
from fedguard.data.balance import pos_weight
from fedguard.data.dataset import load_bank, load_test, num_banks
from fedguard.models import FraudNet, count_parameters
from fedguard.utils import get_device, save_json, set_seed

SHOW = ["f1", "precision", "recall", "pr_auc", "roc_auc", "best_f1"]


def _fit(X, y, X_te, y_te, epochs, cfg, device, label, log_every=True):
    fl = cfg.fl
    set_seed(fl.seed)
    model = FraudNet(X.shape[1], fl.hidden_sizes, fl.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=fl.learning_rate)
    loader = make_loader(X, y, fl.batch_size, seed=fl.seed)
    pw = pos_weight(y, cap=fl.pos_weight_cap)
    history = []
    for ep in range(1, epochs + 1):
        t = time.time()
        loss = train(model, loader, opt, 1, pw, device)
        m = evaluate(model, X_te, y_te, device)
        history.append({"epoch": ep, "train_loss": loss, **m})
        if log_every:
            print(f"   [{label}] epoch {ep:>2}/{epochs}  loss {loss:.4f}  "
                  f"test F1 {m['f1']:.3f}  PR-AUC {m['pr_auc']:.3f}  ROC-AUC {m['roc_auc']:.3f}  ({time.time() - t:.0f}s)")
    return model, history


def _plot(central_hist, summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if central_hist:
        h = pd.DataFrame(central_hist)
        for col, c in [("f1", "#4C72B0"), ("pr_auc", "#55A868"), ("roc_auc", "#C44E52")]:
            axes[0].plot(h["epoch"], h[col], marker="o", label=col.upper().replace("_", "-"), color=c)
        axes[0].set_xlabel("Epoch"); axes[0].set_ylim(0, 1.02)
        axes[0].set_title("Centralized baseline: test metrics per epoch"); axes[0].legend()
    s = summary.set_index("model")[["f1", "pr_auc"]]
    s.plot.bar(ax=axes[1], color=["#4C72B0", "#55A868"])
    axes[1].set_title("Local-only banks vs centralized (test set)"); axes[1].set_ylim(0, 1.02)
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def run(mode: str, dataset: str, scheme: str, epochs: int, cfg=CONFIG) -> pd.DataFrame:
    device = get_device()
    X_te, y_te = load_test(dataset)
    n = num_banks(dataset, scheme)
    if n == 0:
        raise SystemExit(f"No bank files for {dataset}/{scheme}. Run: python -m fedguard.data.prepare --both")
    banks = [load_bank(i, dataset, scheme) for i in range(1, n + 1)]
    print(f">> {dataset} / {scheme}: {n} banks, test set {len(y_te):,} rows ({int(y_te.sum())} fraud), device={device}")

    rows, central_hist, results = [], [], {"dataset": dataset, "scheme": scheme, "epochs": epochs}
    if mode in ("centralized", "both"):
        X = np.concatenate([b[0] for b in banks]); y = np.concatenate([b[1] for b in banks])
        print(f">> Centralized: pooled {len(y):,} rows ({int(y.sum())} fraud)")
        model, central_hist = _fit(X, y, X_te, y_te, epochs, cfg, device, "central")
        print(f"   FraudNet parameters: {count_parameters(model):,}")
        results["centralized"] = central_hist
        rows.append({"model": "centralized", "rows": len(y), **central_hist[-1]})
        torch.save(model.state_dict(), cfg.paths.results / f"centralized_{dataset}_{scheme}.pt")

    if mode in ("local", "both"):
        results["local_only"] = {}
        for i, (Xb, yb) in enumerate(banks, start=1):
            print(f">> Local-only bank_{i}: {len(yb):,} rows ({int(yb.sum())} fraud)")
            _, hist = _fit(Xb, yb, X_te, y_te, epochs, cfg, device, f"bank_{i}", log_every=False)
            m = hist[-1]
            print(f"   test F1 {m['f1']:.3f}  PR-AUC {m['pr_auc']:.3f}  ROC-AUC {m['roc_auc']:.3f}")
            results["local_only"][f"bank_{i}"] = hist
            rows.append({"model": f"bank_{i} only", "rows": len(yb), **m})

    summary = pd.DataFrame(rows)[["model", "rows", *SHOW]]
    tag = f"{dataset}_{scheme}"
    cfg.paths.results.mkdir(parents=True, exist_ok=True)
    summary.to_csv(cfg.paths.results / f"baseline_{tag}.csv", index=False)
    save_json(results, cfg.paths.results / f"baseline_{tag}.json")
    _plot(central_hist, summary, cfg.paths.results / f"baseline_{tag}.png")
    print("\n" + summary.round(4).to_string(index=False))
    print(f"\n>> Saved experiments/results/baseline_{tag}.csv / .json / .png")
    return summary


def main(argv=None):
    c = CONFIG
    p = argparse.ArgumentParser(description="FedGuard centralized and local-only baselines")
    p.add_argument("--mode", default="both", choices=["centralized", "local", "both"])
    p.add_argument("--dataset", default=c.data.dataset, choices=DATASET_NAMES)
    p.add_argument("--scheme", default=c.fl.partition, choices=["iid", "non_iid", "natural"])
    p.add_argument("--epochs", type=int, default=c.fl.epochs_centralized)
    a = p.parse_args(argv)
    run(a.mode, a.dataset, a.scheme, a.epochs)


if __name__ == "__main__":
    main()
