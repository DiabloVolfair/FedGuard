"""Phase 3 experiment: FedAvg vs FedProx on IID and non-IID banks.

Compares the federated global model with the Phase 2 baselines
(centralized = upper bound, local-only = what banks get alone).

Usage (from the FedGuard folder, .venv active):
    python -m experiments.fl_comparison                  # 4 runs x 20 rounds
    python -m experiments.fl_comparison --rounds 10      # quicker
Outputs: experiments/results/fl_comparison.csv and fl_comparison.png
"""

from __future__ import annotations

import argparse

import pandas as pd

from fedguard.data.loader import DATASET_NAMES  # noqa: E402
from fedguard.config import CONFIG
from fedguard.server.server_app import run

RES = CONFIG.paths.results


def _baseline(dataset: str, scheme: str) -> pd.DataFrame | None:
    path = RES / f"baseline_{dataset}_{scheme}.csv"
    return pd.read_csv(path) if path.exists() else None


def _plot(curves: dict, dataset: str, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=False)
    styles = {"fedavg": "-", "fedprox": "--"}
    colors = {"iid": "#4C72B0", "non_iid": "#C44E52"}
    for (strategy, scheme), df in curves.items():
        df = df[df["round"] > 0]
        for ax, metric in zip(axes, ["f1", "pr_auc"]):
            ax.plot(df["round"], df[metric], styles[strategy], color=colors[scheme], marker="o", ms=3,
                    label=f"{strategy.upper()} / {scheme.replace('_', '-').upper()}")
    for scheme in ("non_iid", "iid"):
        b = _baseline(dataset, scheme)
        if b is not None:
            for ax, metric in zip(axes, ["f1", "pr_auc"]):
                ax.axhline(b.loc[b["model"] == "centralized", metric].iloc[0], color="black", ls=":", lw=1.2,
                           label="Centralized (upper bound)")
                local = b[b["model"] != "centralized"]
                if len(local) and scheme == "non_iid":
                    ax.axhline(local[metric].mean(), color="grey", ls="-.", lw=1.2,
                               label="Local-only average (non-IID)")
            break
    from matplotlib.ticker import MaxNLocator

    for ax, metric in zip(axes, ["F1", "PR-AUC"]):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Federated round"); ax.set_ylabel(metric); ax.set_title(f"Global model test {metric}")
        h, l = ax.get_legend_handles_labels()
        uniq = dict(zip(l, h)); ax.legend(uniq.values(), uniq.keys(), fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="FedAvg vs FedProx, IID vs non-IID")
    p.add_argument("--dataset", default=CONFIG.data.dataset, choices=DATASET_NAMES)
    p.add_argument("--rounds", type=int, default=CONFIG.fl.num_rounds)
    p.add_argument("--strategies", default="fedavg,fedprox")
    p.add_argument("--schemes", default="iid,non_iid")
    a = p.parse_args(argv)

    rows, curves = [], {}
    for scheme in a.schemes.split(","):
        for strategy in a.strategies.split(","):
            name = f"cmp_{strategy}_{a.dataset}_{scheme}"
            summary = run(strategy, a.dataset, scheme, a.rounds, name=name, quiet=True)
            df = pd.read_csv(RES / "runs" / name / "rounds.csv")
            curves[(strategy, scheme)] = df
            best = df.loc[df["f1"].idxmax()]
            rows.append({"strategy": strategy, "partition": scheme, "rounds": a.rounds,
                         **{f"final_{k}": summary["final"][k] for k in ("f1", "precision", "recall", "pr_auc", "roc_auc")},
                         "best_round_f1": int(best["round"]), "best_f1": best["f1"],
                         "time_s": summary["duration_s"]})

    for scheme in a.schemes.split(","):
        b = _baseline(a.dataset, scheme)
        if b is not None:
            for _, r in b.iterrows():
                rows.append({"strategy": r["model"], "partition": scheme,
                             **{f"final_{k}": r[k] for k in ("f1", "precision", "recall", "pr_auc", "roc_auc")}})

    table = pd.DataFrame(rows)
    table.to_csv(RES / "fl_comparison.csv", index=False)
    _plot(curves, a.dataset, RES / "fl_comparison.png")
    cols = ["strategy", "partition", "final_f1", "final_precision", "final_recall", "final_pr_auc"]
    print("\n" + table[cols].round(4).to_string(index=False))
    print("\n>> Saved experiments/results/fl_comparison.csv and fl_comparison.png")


if __name__ == "__main__":
    main()
