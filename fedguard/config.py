"""Central configuration for FedGuard.

All settings live here so every module (data, clients, server, privacy,
defence, API) reads the same values. Defaults can be overridden with
environment variables or a `.env` file in the project root (see .env.example).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default, cast=str):
    """Read an environment variable and cast it to the type of the default."""
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    if cast is bool:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return cast(raw)


@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT
    data_raw: Path = PROJECT_ROOT / "data" / "raw"
    data_processed: Path = PROJECT_ROOT / "data" / "processed"
    data_partitions: Path = PROJECT_ROOT / "data" / "partitions"
    data_uploads: Path = PROJECT_ROOT / "data" / "uploads"   # bank_<id>/: each bank's own uploads
    results: Path = PROJECT_ROOT / "experiments" / "results"


@dataclass(frozen=True)
class DataConfig:
    """Dataset settings (Module 1)."""

    dataset: str = _env("FG_DATASET", "paysim")            # paysim | creditcard | sparkov | baf | synthetic
    # PaySim has 6.3M rows; a stratified sample keeps training fast on a laptop
    # (fraud rate is preserved). 0 = use every row.
    max_rows: int = _env("FG_MAX_ROWS", 1_000_000, int)
    min_fraud_per_bank: int = _env("FG_MIN_FRAUD_PER_BANK", 10, int)


@dataclass(frozen=True)
class FLConfig:
    """Federated learning settings (Modules 1-3)."""

    num_banks: int = _env("FG_NUM_BANKS", 5, int)
    num_rounds: int = _env("FG_NUM_ROUNDS", 20, int)
    compress: str = _env("FG_COMPRESS", "fp16")   # Phase 8c: fp16 | none (update compression)
    local_epochs: int = _env("FG_LOCAL_EPOCHS", 1, int)
    batch_size: int = _env("FG_BATCH_SIZE", 256, int)
    learning_rate: float = _env("FG_LEARNING_RATE", 1e-3, float)
    strategy: str = _env("FG_STRATEGY", "fedavg")          # fedavg | fedprox
    epochs_centralized: int = _env("FG_EPOCHS_CENTRALIZED", 10, int)
    hidden: str = _env("FG_HIDDEN", "64,32")               # FraudNet hidden layer sizes
    dropout: float = _env("FG_DROPOUT", 0.2, float)
    # Fraud class weight = min(genuine/fraud, cap). Higher -> more recall, less precision.
    pos_weight_cap: float = _env("FG_POS_WEIGHT_CAP", 20.0, float)
    use_smote: bool = _env("FG_USE_SMOTE", False, bool)
    fedprox_mu: float = _env("FG_FEDPROX_MU", 0.01, float)
    partition: str = _env("FG_PARTITION", "non_iid")       # iid | non_iid
    dirichlet_alpha: float = _env("FG_DIRICHLET_ALPHA", 0.5, float)
    test_fraction: float = _env("FG_TEST_FRACTION", 0.2, float)
    seed: int = _env("FG_SEED", 42, int)

    @property
    def hidden_sizes(self) -> tuple[int, ...]:
        return tuple(int(h) for h in self.hidden.split(",") if h.strip())


@dataclass(frozen=True)
class PrivacyConfig:
    """Privacy layer settings (Module 4)."""

    dp_enabled: bool = _env("FG_DP_ENABLED", False, bool)
    target_epsilon: float = _env("FG_DP_TARGET_EPSILON", 5.0, float)
    target_delta: float = _env("FG_DP_TARGET_DELTA", 1e-5, float)
    # Clipping bound C. Tuned on PaySim: C=1 clips away the fraud signal (each fraud
    # example's large weighted gradient is cut to the same size as a genuine one).
    max_grad_norm: float = _env("FG_DP_MAX_GRAD_NORM", 20.0, float)
    learning_rate: float = _env("FG_DP_LEARNING_RATE", 0.01, float)
    # 0 = calibrate the noise automatically so each bank ends at target_epsilon
    noise_multiplier: float = _env("FG_DP_NOISE_MULTIPLIER", 0.0, float)
    # DP noise is divided by the batch size, so DP training uses larger batches
    batch_size: int = _env("FG_DP_BATCH_SIZE", 1024, int)
    secure_agg_enabled: bool = _env("FG_SECURE_AGG_ENABLED", False, bool)


@dataclass(frozen=True)
class DefenseConfig:
    """Malicious client simulation and detection (Module 5)."""

    # Which banks attack: comma-separated ids, e.g. "2" or "2,4". Empty = none,
    # unless num_malicious > 0 (then banks 2, 3, ... are chosen).
    malicious_banks: str = _env("FG_MALICIOUS_BANKS", "")
    num_malicious: int = _env("FG_NUM_MALICIOUS", 0, int)
    attack_type: str = _env("FG_ATTACK_TYPE", "none")  # none | label_flip | noise | scaling
    attack_start_round: int = _env("FG_ATTACK_START_ROUND", 1, int)
    scaling_factor: float = _env("FG_SCALING_FACTOR", 10.0, float)   # boost for the scaling attack
    noise_std: float = _env("FG_NOISE_STD", 1.0, float)              # std of the noise attack
    # none | norm | cosine | krum | trimmed_mean | median | fedguard (norm + cosine + trust scores)
    defense: str = _env("FG_DEFENSE", "none")
    # flag an update more than this many times larger than the median update
    norm_ratio_threshold: float = _env("FG_NORM_RATIO", 3.0, float)
    cosine_threshold: float = _env("FG_COSINE_THRESHOLD", 0.0, float)
    trim_fraction: float = _env("FG_TRIM_FRACTION", 0.2, float)
    assumed_malicious: int = _env("FG_ASSUMED_MALICIOUS", 1, int)    # f for Krum
    trust_threshold: float = _env("FG_TRUST_THRESHOLD", 0.5, float)
    trust_penalty: float = _env("FG_TRUST_PENALTY", 0.5, float)      # trust *= penalty when flagged
    trust_recovery: float = _env("FG_TRUST_RECOVERY", 0.1, float)    # trust += recovery when clean

    @property
    def malicious_ids(self) -> list[int]:
        if self.attack_type == "none":
            return []
        if self.malicious_banks.strip():
            return sorted(int(b) for b in self.malicious_banks.split(",") if b.strip())
        return list(range(2, 2 + self.num_malicious))


@dataclass(frozen=True)
class DBConfig:
    """PostgreSQL / API settings (Module 6)."""

    user: str = _env("POSTGRES_USER", "fedguard")
    password: str = _env("POSTGRES_PASSWORD", "change_me")
    db: str = _env("POSTGRES_DB", "fedguard")
    host: str = _env("POSTGRES_HOST", "localhost")
    port: int = _env("POSTGRES_PORT", 5432, int)
    sslmode: str = _env("POSTGRES_SSLMODE", "")   # Phase 9: "require" for Amazon RDS
    api_port: int = _env("API_PORT", 8000, int)

    # log every federated round to the database (the dashboard reads it from there)
    logging_enabled: bool = _env("FG_DB_LOGGING", False, bool)
    # Phase 8 bank portal logins: signing key for login tokens + first-run passwords
    secret_key: str = _env("FG_SECRET_KEY", "dev-only-change-me")
    admin_password: str = _env("FG_ADMIN_PASSWORD", "admin123")
    bank_password: str = _env("FG_BANK_PASSWORD", "bank123")    # bank1..bankN all start with this
    token_hours: int = _env("FG_TOKEN_HOURS", 12, int)          # refresh token (stay logged in)
    access_minutes: float = _env("FG_ACCESS_MINUTES", 30, float)  # access token (Phase 8c)
    # full SQLAlchemy URL; overrides the POSTGRES_* values (e.g. sqlite:///fedguard.db for testing)
    url_override: str = _env("DATABASE_URL", "")

    @property
    def url(self) -> str:
        if self.url_override:
            return self.url_override
        url = f"postgresql+psycopg2://{self.user}:{self.password}@{self.host}:{self.port}/{self.db}"
        return f"{url}?sslmode={self.sslmode}" if self.sslmode else url


@dataclass(frozen=True)
class Config:
    paths: Paths = field(default_factory=Paths)
    data: DataConfig = field(default_factory=DataConfig)
    fl: FLConfig = field(default_factory=FLConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    defense: DefenseConfig = field(default_factory=DefenseConfig)
    db: DBConfig = field(default_factory=DBConfig)

    def summary(self) -> dict:
        """Settings as a plain dict (password hidden), for logging."""
        d = asdict(self)
        for k in ("password", "secret_key", "admin_password", "bank_password"):
            d["db"][k] = "***"
        d["paths"] = {k: str(v) for k, v in d["paths"].items()}
        return d


CONFIG = Config()
