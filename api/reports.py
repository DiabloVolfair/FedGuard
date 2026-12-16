"""Phase 8b: downloadable run reports.

CSV  one file per table (rounds, banks per round, alerts), for spreadsheets / the report's tables
PDF  a few pages made with matplotlib (already installed, no extra package):
     1. run settings and final results
     2. global model per round (F1, precision, recall, PR-AUC) and loss
     3. banks: update size, trust, communication cost and training time
     4. security alerts and model versions (checksums)
"""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from api.models import Alert, ClientMetric, RoundMetric, Run  # noqa: E402

TABLES = ("rounds", "clients", "alerts")


def frames(db: Session, run: Run) -> dict[str, pd.DataFrame]:
    def df(model, order):
        rows = db.scalars(select(model).where(model.run_id == run.id).order_by(*order)).all()
        cols = [c.name for c in model.__table__.columns if c.name not in ("id", "run_id")]
        return pd.DataFrame([{c: getattr(r, c) for c in cols} for r in rows], columns=cols)

    return {"rounds": df(RoundMetric, [RoundMetric.round]),
            "clients": df(ClientMetric, [ClientMetric.round, ClientMetric.bank_id]),
            "alerts": df(Alert, [Alert.round, Alert.bank_id])}


def csv_bytes(db: Session, run: Run, table: str) -> bytes:
    return frames(db, run)[table].to_csv(index=False).encode()


def _settings(run: Run) -> list[tuple[str, str]]:
    f = lambda v, d=4: "–" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))  # noqa: E731
    return [
        ("Run", run.name), ("Status", run.status),
        ("Started", run.started_at.strftime("%Y-%m-%d %H:%M") if run.started_at else "–"),
        ("Duration", f"{run.duration_s:.0f} s" if run.duration_s else "–"),
        ("Strategy", run.strategy), ("Dataset / split", f"{run.dataset} / {run.partition}"),
        ("Banks / rounds", f"{run.num_banks} / {run.rounds}"),
        ("Differential privacy", f"on, target epsilon {run.target_epsilon}" if run.dp_enabled else "off"),
        ("Secure aggregation", "on" if run.secure_agg else "off"),
        ("Attack", "none" if run.attack == "none" else f"{run.attack} by bank(s) {run.malicious_banks}"),
        ("Defence", run.defense),
        ("Final global F1", f(run.final_f1)), ("Final global PR-AUC", f(run.final_pr_auc)),
    ]


def pdf_bytes(db: Session, run: Run) -> bytes:
    fr = frames(db, run)
    rounds, clients, alerts = fr["rounds"], fr["clients"], fr["alerts"]
    buf = io.BytesIO()
    a4 = (8.27, 11.69)
    with PdfPages(buf) as pdf:
        # 1. settings
        fig = plt.figure(figsize=a4)
        fig.text(0.08, 0.94, "FedGuard training run report", fontsize=18, weight="bold")
        fig.text(0.08, 0.915, "Privacy-preserving federated fraud detection across banks", fontsize=10, color="#555")
        y = 0.86
        for k, v in _settings(run):
            fig.text(0.08, y, k, fontsize=10, color="#555")
            fig.text(0.38, y, v, fontsize=10)
            y -= 0.03
        if len(clients):
            y -= 0.02
            fig.text(0.08, y, "Totals", fontsize=12, weight="bold")
            y -= 0.03
            up = clients["update_bytes"].dropna().sum()
            down = rounds["bytes_down"].dropna().sum() if "bytes_down" in rounds else 0
            for k, v in [("Data sent by banks (model updates)", f"{up / 2**20:.2f} MB"),
                         ("Data sent to banks (global model)", f"{down / 2**20:.2f} MB"),
                         ("Raw transactions sent", "0 (never leave the banks)"),
                         ("Updates flagged by the defence", str(int(clients["flagged"].fillna(False).astype(bool).sum()))),
                         ("Security alerts", str(len(alerts)))]:
                fig.text(0.08, y, k, fontsize=10, color="#555")
                fig.text(0.55, y, v, fontsize=10)
                y -= 0.03
        pdf.savefig(fig)
        plt.close(fig)

        # 2. global model per round
        if len(rounds):
            fig, axes = plt.subplots(2, 1, figsize=a4)
            r = rounds[rounds["round"] > 0] if (rounds["round"] > 0).any() else rounds
            for col in ("f1", "precision", "recall", "pr_auc"):
                if r[col].notna().any():
                    axes[0].plot(r["round"], r[col], marker="o", ms=3, label=col.replace("_", "-").upper())
            axes[0].set(title="Global model on the server's test set", xlabel="Round", ylabel="Score", ylim=(0, 1.02))
            axes[0].legend()
            axes[0].grid(alpha=0.3)
            axes[1].plot(rounds["round"], rounds["loss"], marker="o", ms=3, color="#d97706")
            axes[1].set(title="Global test loss", xlabel="Round", ylabel="Loss")
            axes[1].grid(alpha=0.3)
            for ax in axes:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # 3. banks
        if len(clients):
            fig, axes = plt.subplots(2, 2, figsize=a4)
            for (bank, g) in clients.groupby("bank_id"):
                axes[0, 0].plot(g["round"], g["update_norm"], marker="o", ms=2, label=f"bank {bank}")
                if g["trust"].notna().any():
                    axes[0, 1].plot(g["round"], g["trust"], marker="o", ms=2, label=f"bank {bank}")
                if g["train_seconds"].notna().any():
                    axes[1, 1].plot(g["round"], g["train_seconds"], marker="o", ms=2, label=f"bank {bank}")
            axes[0, 0].set(title="Update size per bank", xlabel="Round", ylabel="L2 norm")
            axes[0, 1].set(title="Trust score per bank", xlabel="Round", ylim=(0, 1.05))
            per_bank = clients.groupby("bank_id")["update_bytes"].sum() / 2**20
            axes[1, 0].bar([f"bank {b}" for b in per_bank.index], per_bank.values, color="#2563eb")
            axes[1, 0].set(title="Data sent per bank (all rounds)", ylabel="MB")
            axes[1, 1].set(title="Local training + upload time", xlabel="Round", ylabel="seconds")
            for ax in axes.flat:
                ax.grid(alpha=0.3)
                if ax is not axes[1, 0]:
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=7)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # 4. alerts + versions
        fig = plt.figure(figsize=a4)
        fig.text(0.08, 0.94, "Security alerts", fontsize=14, weight="bold")
        y = 0.91
        if not len(alerts):
            fig.text(0.08, y, "No alerts in this run.", fontsize=9)
            y -= 0.03
        for _, a in alerts.head(25).iterrows():
            fig.text(0.08, y, f"round {a['round']:>3}  {a['message'][:105]}", fontsize=7.5, family="monospace")
            y -= 0.022
        if len(alerts) > 25:
            fig.text(0.08, y, f"... and {len(alerts) - 25} more (see the alerts CSV)", fontsize=8)
            y -= 0.022
        y -= 0.03
        fig.text(0.08, y, "Global model versions (SHA-256)", fontsize=14, weight="bold")
        y -= 0.03
        if "model_sha256" in rounds:
            for _, r in rounds[rounds["model_sha256"].notna()].head(30).iterrows():
                f1 = "" if pd.isna(r["f1"]) else f"F1 {r['f1']:.4f}"
                fig.text(0.08, y, f"round {int(r['round']):>3}  {r['model_sha256']}  {f1}", fontsize=7, family="monospace")
                y -= 0.02
                if y < 0.04:
                    break
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()
