"""Phase 5 experiment: model-poisoning attacks vs defences.

For each attack (none, label_flip, noise, scaling) and each defence (none,
norm, cosine, krum, trimmed_mean, median, fedguard), run FedAvg on the non-IID
banks with one malicious bank, and measure:
  * the global model's test F1 / PR-AUC
  * detection quality: how often the attacker was flagged (detection rate) and
    how often honest banks were flagged by mistake (false alarm rate)

Usage (from the FedGuard folder, .venv active):
    python -m experiments.attack_defense                       # 4 x 7 runs, 10 rounds each
    python -m experiments.attack_defense --attacks scaling --defenses none,fedguard --rounds 20
    python -m experiments.attack_defense --malicious 2,4       # two attackers
Outputs: experiments/results/attack_defense.csv, attack_defense.png,
         attack_trust.png (trust scores per round), attack_rounds.png
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from fedguard.data.loader import DATASET_NAMES  # noqa: E402
from fedguard.config import CONFIG
from fedguard.server.server_app import run

RES = CONFIG.paths.results
ATTACKS = "none,label_flip,noise,scaling"
DEFENSES = "none,norm,cosine,krum,trimmed_mean,median,fedguard"


def _cfg(attack: str, defense: str, malicious: str):
    d = replace(CONFIG.defense, attack_type=attack, defense=defense, malicious_banks=malicious)
    p = replace(CONFIG.privacy, secure_agg_enabled=False)  # the server must see updates to inspect them
    return replace(CONFIG, defense=d, privacy=p)


def _detection(clients: pd.DataFrame, malicious: list[int], start: int) -> dict:
    if "flagged" not in clients:
        return {"detection_rate": np.nan, "attacker_excluded_rate": np.nan, "false_alarm_rate": np.nan}
    c = clients[clients["round"] >= start]
    bad = c[c["bank_id"].isin(malicious)]
    good = c[~c["bank_id"].isin(malicious)]
    # flagged = the check fired this round; excluded = left out of the average
    # (with fedguard a low trust score also excludes rounds where the check did not fire)
    return {"detection_rate": bad["flagged"].mean() if len(bad) else np.nan,
            "attacker_excluded_rate": (1 - bad["included"]).mean() if len(bad) else np.nan,
            "false_alarm_rate": good["flagged"].mean() if len(good) else np.nan}


def _plots(table: pd.DataFrame, runs: dict, malicious: list[int]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. F1 per attack x defence
    piv = table.pivot(index="attack", columns="defense", values="f1")
    piv = piv.reindex([a for a in ATTACKS.split(",") if a in piv.index])
    piv = piv[[d for d in DEFENSES.split(",") if d in piv.columns]]
    ax = piv.plot.bar(figsize=(11, 4.5), width=0.85, colormap="tab10")
    ax.set_ylabel("Global model test F1"); ax.set_ylim(0, 1.05); ax.set_xlabel("Attack")
    ax.set_title(f"Model poisoning by bank(s) {malicious}: F1 per defence")
    ax.tick_params(axis="x", rotation=0); ax.legend(title="Defence", fontsize=8, ncol=4, loc="lower left")
    plt.tight_layout(); plt.savefig(RES / "attack_defense.png", dpi=150); plt.close()

    # 2. F1 per round, worst attack, no defence vs fedguard
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (attack, defense), (rounds, _) in runs.items():
        if attack == "scaling" and defense in ("none", "fedguard", "krum", "median"):
            r = rounds[rounds["round"] > 0]
            ax.plot(r["round"], r["f1"], marker="o", ms=3, label=f"scaling attack, defence = {defense}")
        if attack == "none" and defense == "none":
            r = rounds[rounds["round"] > 0]
            ax.plot(r["round"], r["f1"], "k:", label="no attack")
    ax.set_xlabel("Federated round"); ax.set_ylabel("Test F1"); ax.set_ylim(-0.02, 1.05)
    ax.set_title("Scaling (model replacement) attack over training"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(RES / "attack_rounds.png", dpi=150); plt.close(fig)

    # 3. trust scores per bank (fedguard, label flip)
    key = ("label_flip", "fedguard")
    if key in runs and "trust" in runs[key][1]:
        c = runs[key][1]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for b, g in c.groupby("bank_id"):
            ax.plot(g["round"], g["trust"], marker="o", ms=3,
                    label=f"bank_{b}" + (" (malicious)" if b in malicious else ""),
                    lw=2.5 if b in malicious else 1.2)
        ax.axhline(CONFIG.defense.trust_threshold, color="grey", ls=":", label="exclusion threshold")
        ax.set_xlabel("Federated round"); ax.set_ylabel("Trust score"); ax.set_ylim(-0.05, 1.05)
        ax.set_title("FedGuard trust scores (label-flip attack)"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(RES / "attack_trust.png", dpi=150); plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="Poisoning attacks vs defences")
    p.add_argument("--dataset", default=CONFIG.data.dataset, choices=DATASET_NAMES)
    p.add_argument("--scheme", default="non_iid", choices=["iid", "non_iid", "natural"])
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--attacks", default=ATTACKS)
    p.add_argument("--defenses", default=DEFENSES)
    p.add_argument("--malicious", default="2", help="malicious bank id(s), e.g. 2 or 2,4")
    a = p.parse_args(argv)
    malicious = [int(x) for x in a.malicious.split(",")]

    rows, runs = [], {}
    combos = [(at, de) for at in a.attacks.split(",") for de in a.defenses.split(",")]
    for i, (attack, defense) in enumerate(combos, start=1):
        name = f"atk_{attack}_{defense}"
        print(f"\n===== [{i}/{len(combos)}] attack={attack}, defence={defense} =====")
        summary = run("fedavg", a.dataset, a.scheme, a.rounds, name=name,
                      cfg=_cfg(attack, defense, a.malicious), quiet=True)
        rounds = pd.read_csv(RES / "runs" / name / "rounds.csv")
        clients = pd.read_csv(RES / "runs" / name / "clients.csv")
        runs[(attack, defense)] = (rounds, clients)
        det = _detection(clients, malicious, CONFIG.defense.attack_start_round) if attack != "none" else \
            {"detection_rate": np.nan, "attacker_excluded_rate": np.nan,
             "false_alarm_rate": clients["flagged"].mean() if "flagged" in clients else np.nan}
        f = summary["final"]
        rows.append({"attack": attack, "defense": defense,
                     **{k: f[k] for k in ("f1", "precision", "recall", "pr_auc")}, **det,
                     "time_s": summary["duration_s"]})

    table = pd.DataFrame(rows)
    table.to_csv(RES / "attack_defense.csv", index=False)
    _plots(table, runs, malicious)
    print("\n" + table.drop(columns=["time_s"]).round(3).to_string(index=False))
    print("\n>> Saved experiments/results/attack_defense.csv, attack_defense.png, attack_rounds.png, attack_trust.png")


if __name__ == "__main__":
    main()
