"""Phase 4 experiment: how much accuracy does privacy cost?

Runs FedAvg on the non-IID banks with:
  * no privacy (Phase 3 setting)
  * secure aggregation only (should give the same accuracy: masking is exact)
  * differential privacy at epsilon = 10, 5, 3, 1 (+ secure aggregation)

Usage (from the FedGuard folder, .venv active):
    python -m experiments.privacy_tradeoff                 # 20 rounds each (6 runs)
    python -m experiments.privacy_tradeoff --rounds 10 --epsilons 5,1
Outputs: experiments/results/privacy_tradeoff.csv, privacy_tradeoff.png,
         privacy_budget.png (epsilon spent per round)
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import pandas as pd

from fedguard.data.loader import DATASET_NAMES  # noqa: E402
from fedguard.config import CONFIG
from fedguard.server.server_app import run

RES = CONFIG.paths.results


def _cfg(dp: bool, secure_agg: bool, epsilon: float | None = None):
    privacy = replace(CONFIG.privacy, dp_enabled=dp, secure_agg_enabled=secure_agg,
                      target_epsilon=epsilon if epsilon else CONFIG.privacy.target_epsilon)
    return replace(CONFIG, privacy=privacy)


def _plot(table: pd.DataFrame, budgets: dict, path_tradeoff, path_budget) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dp = table[table["epsilon"].notna()].sort_values("epsilon")
    nodp = table[table["setting"] == "no privacy"].iloc[0]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for metric, color in [("f1", "#4C72B0"), ("pr_auc", "#55A868"), ("recall", "#C44E52")]:
        ax.plot(dp["epsilon"], dp[metric], marker="o", color=color, label=f"{metric.upper().replace('_', '-')} with DP")
        ax.axhline(nodp[metric], color=color, ls=":", lw=1.2)
    ax.set_xscale("log"); ax.set_xticks(dp["epsilon"]); ax.set_xticklabels([f"{e:g}" for e in dp["epsilon"]])
    ax.set_xlabel("Privacy budget epsilon (smaller = stronger privacy)"); ax.set_ylabel("Test score")
    ax.set_title("Privacy vs accuracy (dotted = no privacy)"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(path_tradeoff, dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for eps, df in sorted(budgets.items()):
        ax.plot(df["round"], df["epsilon_max"], marker="o", ms=3, label=f"target epsilon = {eps:g}")
        ax.axhline(eps, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("Federated round"); ax.set_ylabel("Epsilon spent (worst bank)")
    ax.set_title("Privacy budget used over training"); ax.legend()
    fig.tight_layout(); fig.savefig(path_budget, dpi=150); plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="Privacy vs accuracy trade-off")
    p.add_argument("--dataset", default=CONFIG.data.dataset, choices=DATASET_NAMES)
    p.add_argument("--scheme", default="non_iid", choices=["iid", "non_iid", "natural"])
    p.add_argument("--rounds", type=int, default=CONFIG.fl.num_rounds)
    p.add_argument("--epsilons", default="10,5,3,1")
    a = p.parse_args(argv)

    settings = [("no privacy", False, False, None), ("secure aggregation", False, True, None)]
    settings += [(f"DP eps={e} + secure agg", True, True, float(e)) for e in a.epsilons.split(",")]

    rows, budgets = [], {}
    for label, dp, sa, eps in settings:
        name = "priv_" + label.replace(" ", "_").replace("=", "").replace("+", "")
        print(f"\n===== {label} =====")
        summary = run("fedavg", a.dataset, a.scheme, a.rounds, name=name, cfg=_cfg(dp, sa, eps), quiet=True)
        rounds = pd.read_csv(RES / "runs" / name / "rounds.csv")
        f = summary["final"]
        rows.append({"setting": label, "epsilon": eps, "secure_agg": sa,
                     "epsilon_spent": f.get("epsilon_max"),
                     **{k: f[k] for k in ("f1", "precision", "recall", "pr_auc", "roc_auc", "best_f1")},
                     "time_s": summary["duration_s"]})
        if dp:
            budgets[eps] = rounds[rounds["round"] > 0]

    table = pd.DataFrame(rows)
    table.to_csv(RES / "privacy_tradeoff.csv", index=False)
    _plot(table, budgets, RES / "privacy_tradeoff.png", RES / "privacy_budget.png")
    cols = ["setting", "epsilon_spent", "f1", "precision", "recall", "pr_auc"]
    print("\n" + table[cols].round(4).to_string(index=False))
    print("\n>> Saved experiments/results/privacy_tradeoff.csv, privacy_tradeoff.png, privacy_budget.png")


if __name__ == "__main__":
    main()
