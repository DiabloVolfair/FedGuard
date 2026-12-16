"""Request / response shapes for the API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    status: str
    strategy: str
    dataset: str
    partition: str
    num_banks: int
    rounds: int
    dp_enabled: bool
    target_epsilon: float | None
    secure_agg: bool
    attack: str
    malicious_banks: str
    defense: str
    final_f1: float | None
    final_pr_auc: float | None
    duration_s: float | None
    started_at: datetime
    finished_at: datetime | None


class RoundOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    round: int
    loss: float | None
    f1: float | None
    precision: float | None
    recall: float | None
    pr_auc: float | None
    roc_auc: float | None
    epsilon_max: float | None
    flagged: str
    excluded: str
    elapsed_s: float | None
    model_sha256: str | None = None
    bytes_up: float | None = None
    bytes_down: float | None = None
    round_seconds: float | None = None


class ClientOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    round: int
    bank_id: int
    num_examples: int
    train_loss: float | None
    update_norm: float | None
    epsilon: float | None
    norm_ratio: float | None
    cosine: float | None
    flagged: bool | None
    included: bool | None
    trust: float | None
    update_bytes: float | None = None
    train_seconds: float | None = None
    model_verified: bool | None = None


class AlertOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    run_id: int
    round: int
    bank_id: int
    kind: str
    message: str
    created_at: datetime


class StartRun(BaseModel):
    strategy: Literal["fedavg", "fedprox"] = "fedavg"
    dataset: Literal["paysim", "creditcard", "sparkov", "baf", "synthetic"] = "paysim"
    partition: Literal["iid", "non_iid", "natural"] = "non_iid"
    rounds: int = Field(10, ge=1, le=100)
    dp_enabled: bool = False
    target_epsilon: float = Field(5.0, gt=0, le=100)
    secure_agg: bool = False
    attack: Literal["none", "label_flip", "noise", "scaling"] = "none"
    malicious_banks: str = Field("2", pattern=r"^[0-9]+(,[0-9]+)*$|^$")
    defense: Literal["none", "norm", "cosine", "krum", "trimmed_mean", "median", "fedguard"] = "none"
    name: str | None = Field(None, pattern=r"^[A-Za-z0-9_\-]{1,80}$")
    start_from_active: bool = False  # Phase 8b: continue from the admin's active (rolled-back) model


class Transaction(BaseModel):
    """One PaySim-style transaction (raw values, before feature engineering)."""

    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"] = "TRANSFER"
    amount: float = Field(181000.0, ge=0)
    oldbalanceOrg: float = Field(181000.0, ge=0)
    newbalanceOrig: float = Field(0.0, ge=0)
    oldbalanceDest: float = Field(0.0, ge=0)
    newbalanceDest: float = Field(0.0, ge=0)
    step: int = Field(1, ge=1, le=744, description="hour of the 30-day simulation")
    run_name: str | None = None


class PredictionOut(BaseModel):
    probability: float
    is_fraud: bool
    threshold: float
    run_name: str
    explanation: list[str]
