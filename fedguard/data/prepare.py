"""Module 1 pipeline: raw data -> features -> test set + N bank partitions.

Usage (from the FedGuard folder, with .venv active):
    python -m fedguard.data.prepare                          # settings from .env
    python -m fedguard.data.prepare --dataset creditcard
    python -m fedguard.data.prepare --partition iid --banks 10
    python -m fedguard.data.prepare --dataset sparkov --partition natural   # Phase 8d: banks = US regions
    python -m fedguard.data.prepare --dataset baf --all                     # iid + non_iid + natural

Outputs:
    data/processed/<dataset>/test.csv           global test set (server-side evaluation)
    data/processed/<dataset>/meta.json          features, scaler, settings, stats
    data/partitions/<dataset>/<scheme>/bank_<k>.csv   one file per bank
    data/partitions/<dataset>/<scheme>/stats.csv      rows / fraud per bank
    experiments/results/partition_<dataset>_<scheme>.png   chart for the report
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from fedguard.config import CONFIG

from .loader import DATASET_NAMES, GROUP, LABEL, NATURAL_SPLIT, load_dataset
from .partition import natural_partition, partition, partition_stats
from .preprocess import Scaler, build_features, split_xy


def _save(X: np.ndarray, y: np.ndarray, cols: list[str], path: Path) -> None:
    df = pd.DataFrame(X, columns=cols)
    df[LABEL] = y
    df.to_csv(path, index=False, float_format="%.6g")


def _plot(stats: pd.DataFrame, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.bar(stats["bank"], stats["transactions"], color="#4C72B0", label="Transactions")
    ax1.set_ylabel("Transactions")
    ax2 = ax1.twinx()
    ax2.plot(stats["bank"], stats["fraud_rate_pct"], color="#C44E52", marker="o", label="Fraud rate (%)")
    ax2.set_ylabel("Fraud rate (%)")
    ax1.set_title(title)
    fig.legend(loc="upper right", bbox_to_anchor=(0.88, 0.88))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def prepare(
    dataset: str,
    scheme: str,
    num_banks: int,
    alpha: float,
    max_rows: int,
    test_fraction: float,
    min_fraud: int,
    seed: int,
    raw_dir: Path,
    processed_dir: Path,
    partitions_dir: Path,
    results_dir: Path,
) -> pd.DataFrame:
    t0 = time.time()
    print(f">> Loading {dataset} (max_rows={max_rows or 'all'})")
    raw = load_dataset(dataset, raw_dir, max_rows=max_rows, seed=seed)
    print(f"   {len(raw):,} rows, fraud rate {raw[LABEL].mean() * 100:.3f}%")

    groups = raw.pop(GROUP).to_numpy() if GROUP in raw.columns else None
    print(">> Building features")
    X, y, cols = split_xy(build_features(dataset, raw))
    del raw
    if groups is not None and len(groups) != len(y):
        groups = None  # rows were dropped (duplicates): natural split not possible
    print(f"   {X.shape[1]} features: {', '.join(cols)}")

    print(f">> Holding out {test_fraction:.0%} as the global test set (stratified)")
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=test_fraction, stratify=y, random_state=seed)
    X_tr, X_te, y_tr, y_te = X[idx_tr], X[idx_te], y[idx_tr], y[idx_te]
    del X
    g_tr = groups[idx_tr] if groups is not None else None

    print(f">> Partitioning training data into {num_banks} banks ({scheme}"
          + (f", alpha={alpha}" if scheme == "non_iid" else "") + ")")
    members = None
    if scheme == "natural":
        if g_tr is None:
            raise SystemExit(f"{dataset} has no natural split. Use --partition iid or non_iid.")
        banks, members = natural_partition(g_tr, num_banks)
        for b, m in members.items():
            print(f"   bank_{b}: {', '.join(m) if len(m) <= 14 else ', '.join(m[:14]) + ', ...'}")
    else:
        banks = partition(y_tr, scheme, num_banks, alpha, seed, min_fraud)

    print(">> Federated scaling: banks share only (count, sum, sum of squares)")
    binary = [Scaler._is_binary(X_tr[:, j]) for j in range(X_tr.shape[1])]
    scaler = Scaler.from_bank_stats([Scaler.bank_stats(X_tr[b]) for b in banks], cols, binary)

    out_proc = Path(processed_dir) / dataset
    out_part = Path(partitions_dir) / dataset / scheme
    out_proc.mkdir(parents=True, exist_ok=True)
    out_part.mkdir(parents=True, exist_ok=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    for old in out_part.glob("bank_*.csv"):  # avoid stale banks from a previous run with more banks
        old.unlink()

    print(f">> Writing files to {out_part.relative_to(CONFIG.paths.root) if out_part.is_relative_to(CONFIG.paths.root) else out_part}")
    for i, b in enumerate(banks, start=1):
        _save(scaler.transform(X_tr[b]), y_tr[b], cols, out_part / f"bank_{i}.csv")
    _save(scaler.transform(X_te), y_te, cols, out_proc / "test.csv")

    stats = pd.DataFrame(partition_stats(y_tr, banks))
    stats.to_csv(out_part / "stats.csv", index=False)
    _plot(stats, f"{dataset}: {scheme} split across {num_banks} banks",
          Path(results_dir) / f"partition_{dataset}_{scheme}.png")

    meta = {
        "dataset": dataset,
        "features": cols,
        "num_features": len(cols),
        "scaler": scaler.__dict__,
        "settings": {"partition": scheme, "num_banks": num_banks, "dirichlet_alpha": alpha,
                     "max_rows": max_rows, "test_fraction": test_fraction, "seed": seed},
        "train": {"rows": int(len(y_tr)), "fraud": int(y_tr.sum())},
        "test": {"rows": int(len(y_te)), "fraud": int(y_te.sum())},
        "banks": stats.to_dict(orient="records"),
        "bank_groups": {f"bank_{b}": m for b, m in members.items()} if members else None,
    }
    meta_path = out_proc / "meta.json"
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta["bank_groups_by_partition"] = {**old.get("bank_groups_by_partition", {}), scheme: meta.pop("bank_groups")}
    meta_path.write_text(json.dumps(meta, indent=2))
    scaler.save(out_proc / "scaler.json")

    print()
    print(stats.to_string(index=False))
    print(f"\n   Test set: {len(y_te):,} rows, {int(y_te.sum())} fraud")
    print(f">> Done in {time.time() - t0:.0f}s")
    return stats


def main(argv: list[str] | None = None) -> None:
    c = CONFIG
    p = argparse.ArgumentParser(description="FedGuard Module 1: preprocess and partition data")
    p.add_argument("--dataset", default=c.data.dataset, choices=DATASET_NAMES)
    p.add_argument("--partition", default=c.fl.partition, choices=["iid", "non_iid", "natural"])
    p.add_argument("--banks", type=int, default=c.fl.num_banks)
    p.add_argument("--alpha", type=float, default=c.fl.dirichlet_alpha)
    p.add_argument("--max-rows", type=int, default=c.data.max_rows, help="0 = all rows")
    p.add_argument("--test-fraction", type=float, default=c.fl.test_fraction)
    p.add_argument("--seed", type=int, default=c.fl.seed)
    p.add_argument("--both", action="store_true", help="write both iid and non_iid partitions")
    p.add_argument("--all", action="store_true", help="iid + non_iid + natural (where the dataset has one)")
    a = p.parse_args(argv)

    schemes = ["iid", "non_iid"] if (a.both or a.all) else [a.partition]
    if a.all and a.dataset in NATURAL_SPLIT:
        schemes.append("natural")
    for scheme in schemes:
        prepare(a.dataset, scheme, a.banks, a.alpha, a.max_rows, a.test_fraction,
                c.data.min_fraud_per_bank, a.seed, c.paths.data_raw, c.paths.data_processed,
                c.paths.data_partitions, c.paths.results)
        print()


if __name__ == "__main__":
    main()
