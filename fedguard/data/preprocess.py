"""Cleaning, feature engineering and scaling.

Two stages:
1. ``build_features``: dataset-specific cleaning + feature engineering, with no
   learned parameters, so it is safe to run before splitting.
2. ``Scaler``: standardisation (mean 0, std 1). In FedGuard the statistics are
   computed *federatedly*: each bank shares only (count, sum, sum of squares)
   per feature, never rows, and the server combines them (``Scaler.from_bank_stats``).
   The result is identical to fitting on all training data pooled together.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .loader import LABEL

PAYSIM_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
PAYSIM_MONEY = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]

# Columns removed from PaySim and why (documented for the report):
#  - nameOrig / nameDest: account IDs, no predictive meaning, privacy-sensitive
#  - isFlaggedFraud: output of PaySim's own rule-based detector -> label leakage
PAYSIM_DROP = ["nameOrig", "nameDest", "isFlaggedFraud"]


def _signed_log(x: pd.Series | np.ndarray) -> np.ndarray:
    """log(1+|x|) keeping the sign; tames heavy-tailed money values."""
    return np.sign(x) * np.log1p(np.abs(x))


def paysim_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[c for c in PAYSIM_DROP if c in df.columns])
    out = pd.DataFrame(index=df.index)

    # Time: 'step' = hours since simulation start (30 days).
    out["hour_of_day"] = (df["step"] % 24).astype("float32")
    out["day_of_month"] = (df["step"] // 24).astype("float32")

    # Money columns on a log scale.
    for col in PAYSIM_MONEY:
        out[f"log_{col}"] = np.log1p(df[col].clip(lower=0))

    # Balance inconsistencies: in genuine transactions old - amount == new.
    # Fraudulent transfers often break this identity (strong signal in PaySim).
    out["err_balance_orig"] = _signed_log(df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"])
    out["err_balance_dest"] = _signed_log(df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"])
    out["orig_zero_after"] = (df["newbalanceOrig"] == 0).astype("float32")
    out["dest_zero_before"] = (df["oldbalanceDest"] == 0).astype("float32")

    # Transaction type, one-hot with a fixed category list (same columns at every bank).
    types = pd.Categorical(df["type"].astype(str), categories=PAYSIM_TYPES)
    out = pd.concat([out, pd.get_dummies(types, prefix="type", dtype="float32").set_index(df.index)], axis=1)

    out[LABEL] = df[LABEL].astype("int8").values
    return out


def creditcard_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.drop(columns=["Time", "Amount", LABEL]).astype("float32")  # V1..V28 (already PCA)
    out["hour_of_day"] = ((df["Time"] // 3600) % 24).astype("float32")
    out["log_amount"] = np.log1p(df["Amount"]).astype("float32")
    out[LABEL] = df[LABEL].astype("int8").values
    return out


# ----------------------------------------------------------------------------- Phase 8d

SPARKOV_CATEGORIES = ["entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
                      "health_fitness", "home", "kids_pets", "misc_net", "misc_pos", "personal_care",
                      "shopping_net", "shopping_pos", "travel"]


def _haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=np.float64)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def sparkov_features(df: pd.DataFrame) -> pd.DataFrame:
    """Card payments. Names, street, card number, merchant name, job: dropped (personal data /
    no general meaning). Card history features come from the loader (past transactions only)."""
    t = pd.to_datetime(df["trans_time"])
    out = pd.DataFrame(index=df.index)
    out["log_amount"] = np.log1p(df["amt"].clip(lower=0))
    out["hour_of_day"] = t.dt.hour.astype("float32")
    out["day_of_week"] = t.dt.dayofweek.astype("float32")
    out["night"] = ((t.dt.hour < 6) | (t.dt.hour >= 22)).astype("float32")
    out["age_years"] = ((t - pd.to_datetime(df["dob"])).dt.days / 365.25).astype("float32")
    out["gender_m"] = (df["gender"] == "M").astype("float32")
    out["log_city_pop"] = np.log1p(df["city_pop"])
    out["log_distance_km"] = np.log1p(_haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"]))
    secs = df["secs_since_prev"]
    out["first_card_txn"] = (secs < 0).astype("float32")
    out["log_secs_since_prev"] = np.log1p(secs.clip(lower=0))
    out["log_amt_vs_card_mean"] = _signed_log(np.log(df["amt_vs_card_mean"].clip(lower=1e-3)))
    out["log_card_txn_count"] = np.log1p(df["card_txn_count"])
    cats = pd.Categorical(df["category"].astype(str), categories=SPARKOV_CATEGORIES)
    out = pd.concat([out, pd.get_dummies(cats, prefix="cat", dtype="float32").set_index(df.index)], axis=1)
    out[LABEL] = df[LABEL].astype("int8").values
    return out


BAF_CATEGORIES = {
    "payment_type": ["AA", "AB", "AC", "AD", "AE"],
    "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
    "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
    "source": ["INTERNET", "TELEAPP"],
    "device_os": ["linux", "macintosh", "other", "windows", "x11"],
}
BAF_NUMERIC = ["income", "name_email_similarity", "prev_address_months_count", "current_address_months_count",
               "customer_age", "days_since_request", "intended_balcon_amount", "zip_count_4w", "velocity_6h",
               "velocity_24h", "velocity_4w", "bank_branch_count_8w", "date_of_birth_distinct_emails_4w",
               "credit_risk_score", "email_is_free", "phone_home_valid", "phone_mobile_valid",
               "bank_months_count", "has_other_cards", "proposed_credit_limit", "foreign_request",
               "session_length_in_minutes", "keep_alive_session", "device_distinct_emails_8w"]
# In BAF a negative value means "missing" for these columns.
BAF_MISSING_IF_NEGATIVE = ["prev_address_months_count", "current_address_months_count", "intended_balcon_amount",
                           "bank_months_count", "session_length_in_minutes", "device_distinct_emails_8w"]


def baf_features(df: pd.DataFrame) -> pd.DataFrame:
    """Account-opening applications. ``month`` is used only to split banks; ``device_fraud_count``
    is constant in the Base variant, so both are dropped."""
    out = df[BAF_NUMERIC].astype("float32").copy()
    for col in BAF_MISSING_IF_NEGATIVE:
        out[f"{col}_missing"] = (out[col] < 0).astype("float32")
        out[col] = out[col].clip(lower=0)
    for col in ("days_since_request", "zip_count_4w", "velocity_6h", "velocity_24h", "velocity_4w",
                "bank_branch_count_8w", "proposed_credit_limit", "intended_balcon_amount"):
        out[col] = np.log1p(out[col].clip(lower=0))
    for col, cats in BAF_CATEGORIES.items():
        c = pd.Categorical(df[col].astype(str), categories=cats)
        out = pd.concat([out, pd.get_dummies(c, prefix=col, dtype="float32").set_index(df.index)], axis=1)
    out[LABEL] = df[LABEL].astype("int8").values
    return out


FEATURE_BUILDERS = {"paysim": paysim_features, "creditcard": creditcard_features,
                    "sparkov": sparkov_features, "baf": baf_features,
                    "synthetic": paysim_features}  # the generator writes PaySim columns


def build_features(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Return a numeric DataFrame (features + ``is_fraud``) with no missing values."""
    feats = FEATURE_BUILDERS[name](df)
    feats = feats.replace([np.inf, -np.inf], np.nan)
    feature_cols = [c for c in feats.columns if c != LABEL]
    feats[feature_cols] = feats[feature_cols].fillna(0.0).astype("float32")
    return feats.drop_duplicates().reset_index(drop=True) if name == "creditcard" else feats


def split_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    cols = [c for c in df.columns if c != LABEL]
    return df[cols].to_numpy(np.float32), df[LABEL].to_numpy(np.int64), cols


@dataclass
class Scaler:
    """Standard scaler that can be saved to JSON (needed later by the API)."""

    features: list[str] = field(default_factory=list)
    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)

    # Binary 0/1 indicator columns are left unscaled so they stay interpretable.
    @staticmethod
    def _is_binary(col: np.ndarray) -> bool:
        return np.isin(np.unique(col[: 100_000]), [0.0, 1.0]).all()

    def fit(self, X: np.ndarray, features: list[str]) -> "Scaler":
        self.features = list(features)
        mean, std = X.mean(axis=0), X.std(axis=0)
        for j in range(X.shape[1]):
            if self._is_binary(X[:, j]):
                mean[j], std[j] = 0.0, 1.0
        std[std < 1e-8] = 1.0
        self.mean, self.std = mean.astype(float).tolist(), std.astype(float).tolist()
        return self

    @staticmethod
    def bank_stats(X: np.ndarray) -> dict:
        """What one bank shares with the server: aggregate statistics only."""
        X64 = X.astype(np.float64)
        return {"n": len(X64), "sum": X64.sum(axis=0), "sumsq": (X64 ** 2).sum(axis=0)}

    @classmethod
    def from_bank_stats(cls, stats: list[dict], features: list[str], binary: list[bool]) -> "Scaler":
        """Server side: combine per-bank statistics into global mean / std."""
        n = sum(s["n"] for s in stats)
        mean = sum(s["sum"] for s in stats) / n
        var = np.maximum(sum(s["sumsq"] for s in stats) / n - mean ** 2, 0.0)
        std = np.sqrt(var)
        for j, is_bin in enumerate(binary):
            if is_bin:
                mean[j], std[j] = 0.0, 1.0
        std[std < 1e-8] = 1.0
        return cls(list(features), mean.astype(float).tolist(), std.astype(float).tolist())

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - np.asarray(self.mean)) / np.asarray(self.std)).astype(np.float32)

    def fit_transform(self, X: np.ndarray, features: list[str]) -> np.ndarray:
        return self.fit(X, features).transform(X)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, indent=2))

    @classmethod
    def load(cls, path: Path) -> "Scaler":
        return cls(**json.loads(Path(path).read_text()))
