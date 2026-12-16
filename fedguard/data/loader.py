"""Load raw fraud datasets into a common format.

Every loader returns a pandas DataFrame whose label column is ``is_fraud``
(0 = genuine, 1 = fraud), so the rest of the pipeline is dataset-agnostic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LABEL = "is_fraud"

PAYSIM_DTYPES = {
    "step": "int32",
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


def _find_csv(folder: Path, pattern: str) -> Path:
    matches = sorted(Path(folder).glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No file matching '{pattern}' in {folder}. Run: bash scripts/download_data.sh"
        )
    return matches[0]


def stratified_sample(df: pd.DataFrame, max_rows: int, seed: int = 42) -> pd.DataFrame:
    """Down-sample to ``max_rows`` while keeping the fraud ratio unchanged."""
    if not max_rows or len(df) <= max_rows:
        return df.reset_index(drop=True)
    frac = max_rows / len(df)
    parts = [g.sample(frac=frac, random_state=seed) for _, g in df.groupby(LABEL, observed=True)]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_paysim(raw_dir: Path, max_rows: int = 0, seed: int = 42) -> pd.DataFrame:
    """PaySim mobile-money simulation (Kaggle: ealaxi/paysim1), ~6.3M rows."""
    path = _find_csv(Path(raw_dir) / "paysim", "*.csv")
    # Account-name columns are skipped at read time: they are dropped anyway and
    # would add ~1 GB of memory for 6.3M rows.
    cols = [c for c in PAYSIM_DTYPES if c not in ("nameOrig", "nameDest")]
    df = pd.read_csv(path, usecols=cols, dtype={c: PAYSIM_DTYPES[c] for c in cols})
    df = df.rename(columns={"isFraud": LABEL})
    return stratified_sample(df, max_rows, seed)


def load_creditcard(raw_dir: Path, max_rows: int = 0, seed: int = 42) -> pd.DataFrame:
    """European card transactions (Kaggle: mlg-ulb/creditcardfraud), 284,807 rows."""
    path = _find_csv(Path(raw_dir) / "creditcard", "creditcard*.csv")
    df = pd.read_csv(path, dtype=np.float64)
    df = df.rename(columns={"Class": LABEL})
    df[LABEL] = df[LABEL].astype("int8")
    return stratified_sample(df, max_rows, seed)


# ----------------------------------------------------------------------------- Phase 8d datasets
#
# Datasets with a *natural* way to split into banks return a ``_group`` column
# (e.g. the customer's US state); the "natural" partition scheme gives each bank
# whole groups, so banks differ the way real banks do (region, period, ...).
GROUP = "_group"


def load_sparkov(raw_dir: Path, max_rows: int = 0, seed: int = 42) -> pd.DataFrame:
    """Sparkov simulated card transactions (Kaggle: kartik2112/fraud-detection),
    fraudTrain.csv + fraudTest.csv, ~1.85M rows, 1,000 customers, 800 merchants, US states."""
    folder = Path(raw_dir) / "sparkov"
    files = sorted(folder.glob("fraud*.csv"))
    if not files:
        raise FileNotFoundError(f"No fraudTrain.csv / fraudTest.csv in {folder}. Run: bash scripts/download_data.sh sparkov")
    cols = ["trans_date_trans_time", "cc_num", "category", "amt", "gender", "state", "lat", "long",
            "city_pop", "dob", "unix_time", "merch_lat", "merch_long", "is_fraud"]
    df = pd.concat([pd.read_csv(f, usecols=cols) for f in files], ignore_index=True)
    df["trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df = df.drop(columns=["trans_date_trans_time"]).sort_values(["cc_num", "unix_time"], kind="stable")
    # Card history, computed from PAST transactions only (no peeking at the future):
    #   seconds since the same card's previous transaction, and amount vs that card's average so far.
    g = df.groupby("cc_num", sort=False)
    df["secs_since_prev"] = g["unix_time"].diff().fillna(-1)
    count = g.cumcount()                                   # this card's earlier transactions
    prev_mean = (g["amt"].cumsum() - df["amt"]) / count.replace(0, np.nan)
    df["amt_vs_card_mean"] = (df["amt"] / prev_mean).fillna(1.0)
    df["card_txn_count"] = count.astype("float32")
    df[GROUP] = df["state"].astype(str)
    df = df.drop(columns=["cc_num", "unix_time", "state"]).reset_index(drop=True)
    df[LABEL] = df[LABEL].astype("int8")
    return stratified_sample(df, max_rows, seed)


def load_baf(raw_dir: Path, max_rows: int = 0, seed: int = 42) -> pd.DataFrame:
    """Bank Account Fraud, Base variant (NeurIPS 2022; Kaggle:
    sgpjesus/bank-account-fraud-dataset-neurips-2022), 1M account-opening applications."""
    path = _find_csv(Path(raw_dir) / "baf", "Base*.csv")
    df = pd.read_csv(path)
    df = df.rename(columns={"fraud_bool": LABEL})
    df[LABEL] = df[LABEL].astype("int8")
    df[GROUP] = "month_" + df["month"].astype(str)  # 8 months; each bank sees different months
    return stratified_sample(df, max_rows, seed)


def load_synthetic(raw_dir: Path, max_rows: int = 0, seed: int = 42) -> pd.DataFrame:
    """PaySim-style transactions made by ``python -m scripts.generate_synthetic``.
    Same columns as PaySim + ``bank`` (which bank the customer belongs to)."""
    path = _find_csv(Path(raw_dir) / "synthetic", "synthetic*.csv")
    df = pd.read_csv(path)
    df = df.rename(columns={"isFraud": LABEL})
    df[GROUP] = "bank_" + df["bank"].astype(str)
    df = df.drop(columns=["bank", "pattern", "nameOrig", "nameDest"], errors="ignore")
    return stratified_sample(df, max_rows, seed)


LOADERS = {"paysim": load_paysim, "creditcard": load_creditcard,
           "sparkov": load_sparkov, "baf": load_baf, "synthetic": load_synthetic}

# Shown in the dashboard and used for argument choices everywhere.
DATASETS = {
    "paysim": "PaySim mobile money (6.3M transfers)",
    "creditcard": "ULB European cards (284k, PCA features)",
    "sparkov": "Sparkov US card payments (1.85M, banks = US regions)",
    "baf": "Bank Account Fraud, NeurIPS 2022 (1M account openings, banks = months)",
    "synthetic": "FedGuard synthetic generator (PaySim-style, chosen fraud patterns per bank)",
}
DATASET_NAMES = list(DATASETS)
NATURAL_SPLIT = {"sparkov", "baf", "synthetic"}  # datasets that support --partition natural


def load_dataset(name: str, raw_dir: Path, max_rows: int = 0, seed: int = 42) -> pd.DataFrame:
    if name not in LOADERS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {', '.join(LOADERS)}")
    return LOADERS[name](raw_dir, max_rows=max_rows, seed=seed)
