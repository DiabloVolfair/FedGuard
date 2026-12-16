"""Shared fixtures: small synthetic datasets with the real column layouts,
so tests run in seconds without the real (large) CSVs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_paysim(n: int = 20_000, fraud_rate: float = 0.01, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    types = rng.choice(["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"], n)
    amount = rng.lognormal(8, 1.5, n).round(2)
    old_o = rng.lognormal(9, 2, n).round(2)
    new_o = np.maximum(old_o - amount, 0)
    old_d = rng.lognormal(9, 2, n).round(2)
    new_d = old_d + amount
    fraud = (rng.random(n) < fraud_rate).astype(int)
    new_o[fraud == 1] = 0.0          # fraud empties the origin account
    new_d[fraud == 1] = old_d[fraud == 1]  # and the destination balance doesn't move
    return pd.DataFrame({
        "step": rng.integers(1, 744, n), "type": types, "amount": amount,
        "nameOrig": [f"C{i}" for i in range(n)], "oldbalanceOrg": old_o, "newbalanceOrig": new_o,
        "nameDest": [f"M{i}" for i in range(n)], "oldbalanceDest": old_d, "newbalanceDest": new_d,
        "isFraud": fraud, "isFlaggedFraud": 0,
    })


def make_creditcard(n: int = 10_000, fraud_rate: float = 0.01, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_800, n)))
    df["Amount"] = rng.lognormal(3, 1.5, n).round(2)
    df["Class"] = (rng.random(n) < fraud_rate).astype(int)
    return df


@pytest.fixture
def raw_dir(tmp_path):
    (tmp_path / "raw" / "paysim").mkdir(parents=True)
    (tmp_path / "raw" / "creditcard").mkdir(parents=True)
    make_paysim().to_csv(tmp_path / "raw" / "paysim" / "PS_test_log.csv", index=False)
    make_creditcard().to_csv(tmp_path / "raw" / "creditcard" / "creditcard.csv", index=False)
    return tmp_path / "raw"
