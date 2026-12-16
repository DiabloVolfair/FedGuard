"""Database tables.

runs            one federated training run (settings + status + final result)
round_metrics   global model test metrics after each round
client_metrics  each bank's contribution in each round (loss, update size,
                epsilon, defence scores and decision, trust)
alerts          security events: a bank flagged or excluded by the defence
predictions     transactions scored through the dashboard's Predict page
users           dashboard logins (server admin, one admin per bank)          [Phase 8]
bank_settings   each bank's own privacy (DP) choice                          [Phase 8]
uploads         CSVs a bank uploaded and the fraud scan of each one          [Phase 8]
bank_heartbeats latest status + CPU/RAM/GPU of each bank                     [Phase 8b]
(round_metrics also stores each round's model version checksum and communication cost)
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from api.db import Base


def _now():
    return datetime.now(timezone.utc)


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True, index=True)
    status: Mapped[str] = mapped_column(String(20), default="running")  # running | finished | failed
    strategy: Mapped[str] = mapped_column(String(20))
    dataset: Mapped[str] = mapped_column(String(30))
    partition: Mapped[str] = mapped_column(String(20))
    num_banks: Mapped[int] = mapped_column(Integer)
    rounds: Mapped[int] = mapped_column(Integer)
    dp_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    target_epsilon: Mapped[float | None] = mapped_column(Float, nullable=True)
    secure_agg: Mapped[bool] = mapped_column(Boolean, default=False)
    attack: Mapped[str] = mapped_column(String(20), default="none")
    malicious_banks: Mapped[str] = mapped_column(String(50), default="")
    defense: Mapped[str] = mapped_column(String(20), default="none")
    final_f1: Mapped[float | None] = mapped_column(Float, nullable=True)
    final_pr_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    duration_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    config: Mapped[dict] = mapped_column(JSON, default=dict)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    round_metrics: Mapped[list["RoundMetric"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    client_metrics: Mapped[list["ClientMetric"]] = relationship(back_populates="run", cascade="all, delete-orphan")
    alerts: Mapped[list["Alert"]] = relationship(back_populates="run", cascade="all, delete-orphan")


class RoundMetric(Base):
    __tablename__ = "round_metrics"
    __table_args__ = (UniqueConstraint("run_id", "round"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    round: Mapped[int] = mapped_column(Integer)
    loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    f1: Mapped[float | None] = mapped_column(Float, nullable=True)
    precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall: Mapped[float | None] = mapped_column(Float, nullable=True)
    pr_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    roc_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    epsilon_max: Mapped[float | None] = mapped_column(Float, nullable=True)
    flagged: Mapped[str] = mapped_column(String(50), default="")
    excluded: Mapped[str] = mapped_column(String(50), default="")
    elapsed_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Phase 8b: the global model version produced by this round + communication cost
    model_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_path: Mapped[str | None] = mapped_column(String(300), nullable=True)
    bytes_up: Mapped[float | None] = mapped_column(Float, nullable=True)
    bytes_down: Mapped[float | None] = mapped_column(Float, nullable=True)
    round_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)

    run: Mapped[Run] = relationship(back_populates="round_metrics")


class ClientMetric(Base):
    __tablename__ = "client_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    round: Mapped[int] = mapped_column(Integer)
    bank_id: Mapped[int] = mapped_column(Integer)
    num_examples: Mapped[int] = mapped_column(Integer)
    train_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    update_norm: Mapped[float | None] = mapped_column(Float, nullable=True)
    epsilon: Mapped[float | None] = mapped_column(Float, nullable=True)
    norm_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    cosine: Mapped[float | None] = mapped_column(Float, nullable=True)
    flagged: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    included: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    trust: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Phase 8b: communication cost + did the bank verify the model checksum
    update_bytes: Mapped[float | None] = mapped_column(Float, nullable=True)
    train_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_verified: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    run: Mapped[Run] = relationship(back_populates="client_metrics")


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    round: Mapped[int] = mapped_column(Integer)
    bank_id: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(30))  # flagged | excluded_low_trust
    message: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    run: Mapped[Run] = relationship(back_populates="alerts")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_name: Mapped[str] = mapped_column(String(200))
    probability: Mapped[float] = mapped_column(Float)
    is_fraud: Mapped[bool] = mapped_column(Boolean)
    transaction: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


# ----------------------------------------------------------------------------- Phase 8: bank portal

class User(Base):
    """A dashboard login. server_admin sees everything; bank_admin sees only bank_id."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(200))
    role: Mapped[str] = mapped_column(String(20))  # server_admin | bank_admin
    bank_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    display_name: Mapped[str] = mapped_column(String(100), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    last_login: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class BankSetting(Base):
    """A bank's own privacy choice, applied by that bank's client in the next training run."""

    __tablename__ = "bank_settings"

    bank_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dp_mode: Mapped[str] = mapped_column(String(10), default="default")  # default | on | off
    target_epsilon: Mapped[float] = mapped_column(Float, default=5.0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
    updated_by: Mapped[str] = mapped_column(String(50), default="")


class Upload(Base):
    """A CSV a bank uploaded through its portal, and the result of scanning it with the global model.

    The file itself stays in that bank's own storage folder (data/uploads/bank_<id>/);
    only the summary below is stored in the shared database.
    """

    __tablename__ = "uploads"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    bank_id: Mapped[int] = mapped_column(Integer, index=True)
    filename: Mapped[str] = mapped_column(String(200))
    stored_as: Mapped[str] = mapped_column(String(300))
    rows: Mapped[int] = mapped_column(Integer, default=0)
    has_labels: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(20), default="uploaded")  # uploaded | scanned | trained | invalid
    model_run: Mapped[str | None] = mapped_column(String(200), nullable=True)
    flagged: Mapped[int] = mapped_column(Integer, default=0)
    summary: Mapped[dict] = mapped_column(JSON, default=dict)      # scan summary, tips, validation
    training: Mapped[dict] = mapped_column(JSON, default=dict)     # local fine-tune result
    uploaded_by: Mapped[str] = mapped_column(String(50), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class BankHeartbeat(Base):
    """Latest heartbeat of each bank (Phase 8b). Written by the bank's own client."""

    __tablename__ = "bank_heartbeats"

    bank_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    status: Mapped[str] = mapped_column(String(20), default="idle")  # idle | training | finished
    round: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cpu_percent: Mapped[float | None] = mapped_column(Float, nullable=True)
    ram_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    ram_percent: Mapped[float | None] = mapped_column(Float, nullable=True)
    gpu_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    gpu_mem_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    host: Mapped[str | None] = mapped_column(String(100), nullable=True)
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class BankEvent(Base):
    """Phase 8c: live log lines of a bank's training node (written by the bank's own client,
    shown only in that bank's portal console)."""

    __tablename__ = "bank_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    bank_id: Mapped[int] = mapped_column(Integer, index=True)
    level: Mapped[str] = mapped_column(String(10), default="info")  # info | warn | error
    message: Mapped[str] = mapped_column(String(500))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
