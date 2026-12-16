"""Phase 1 tests: loading, features, partitioning, federated scaling, end-to-end pipeline."""

import json

import numpy as np
import pandas as pd
import pytest

from fedguard.data.balance import pos_weight, smote
from fedguard.data.loader import LABEL, load_dataset, stratified_sample
from fedguard.data.partition import dirichlet_partition, iid_partition, partition_stats
from fedguard.data.prepare import prepare
from fedguard.data.preprocess import Scaler, build_features, split_xy


def test_stratified_sample_keeps_fraud_rate(raw_dir):
    df = load_dataset("paysim", raw_dir)
    small = stratified_sample(df, 5_000)
    assert len(small) == pytest.approx(5_000, abs=2)
    assert small[LABEL].mean() == pytest.approx(df[LABEL].mean(), abs=0.002)


@pytest.mark.parametrize("name", ["paysim", "creditcard"])
def test_features_are_numeric_and_leak_free(raw_dir, name):
    feats = build_features(name, load_dataset(name, raw_dir))
    assert not feats.isna().any().any()
    for leak in ["isFlaggedFraud", "nameOrig", "nameDest", "Class", "isFraud"]:
        assert leak not in feats.columns
    X, y, cols = split_xy(feats)
    assert X.dtype == np.float32 and set(np.unique(y)) <= {0, 1}
    assert LABEL not in cols


def test_paysim_one_hot_columns_fixed():
    df = pd.DataFrame({"step": [1], "type": ["PAYMENT"], "amount": [10.0], "oldbalanceOrg": [20.0],
                       "newbalanceOrig": [10.0], "oldbalanceDest": [0.0], "newbalanceDest": [10.0],
                       "is_fraud": [0]})
    feats = build_features("paysim", df)
    # all 5 type columns exist even though only one type is present -> same layout at every bank
    assert {f"type_{t}" for t in ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]} <= set(feats.columns)


def _labels(n=50_000, rate=0.01, seed=1):
    return (np.random.default_rng(seed).random(n) < rate).astype(int)


@pytest.mark.parametrize("splitter", ["iid", "non_iid"])
def test_partition_covers_everything_once(splitter):
    y = _labels()
    banks = iid_partition(y, 5) if splitter == "iid" else dirichlet_partition(y, 5, alpha=0.5)
    allidx = np.concatenate(banks)
    assert len(allidx) == len(y) and len(np.unique(allidx)) == len(y)


def test_non_iid_banks_differ_and_have_fraud():
    y = _labels()
    stats = partition_stats(y, dirichlet_partition(y, 5, alpha=0.3, min_fraud=10))
    rates = [s["fraud_rate_pct"] for s in stats]
    sizes = [s["transactions"] for s in stats]
    assert all(s["fraud"] >= 10 for s in stats)
    assert max(rates) > 1.5 * min(rates) and max(sizes) > 1.5 * min(sizes)


def test_federated_scaler_equals_pooled_scaler():
    rng = np.random.default_rng(0)
    X = rng.normal(5, 3, size=(3_000, 4)).astype(np.float32)
    X[:, 3] = rng.integers(0, 2, 3_000)  # binary column stays unscaled
    cols = ["a", "b", "c", "flag"]
    pooled = Scaler().fit(X, cols)
    parts = np.array_split(np.arange(len(X)), 4)
    fed = Scaler.from_bank_stats([Scaler.bank_stats(X[p]) for p in parts], cols,
                                 [Scaler._is_binary(X[:, j]) for j in range(4)])
    np.testing.assert_allclose(fed.mean, pooled.mean, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(fed.std, pooled.std, rtol=1e-4)
    assert fed.mean[3] == 0.0 and fed.std[3] == 1.0


def test_balance_helpers():
    y = np.array([0] * 990 + [1] * 10)
    assert pos_weight(y) == pytest.approx(99.0)
    X = np.random.default_rng(0).normal(size=(1000, 3)).astype(np.float32)
    X2, y2 = smote(X, y, ratio=0.1)
    assert (y2 == 1).sum() == pytest.approx(99, abs=1) and len(X2) == len(y2)


@pytest.mark.parametrize("dataset", ["paysim", "creditcard"])
def test_prepare_end_to_end(raw_dir, tmp_path, dataset):
    proc, parts, res = tmp_path / "processed", tmp_path / "partitions", tmp_path / "results"
    stats = prepare(dataset, "non_iid", 4, 0.5, 0, 0.2, 5, 42, raw_dir, proc, parts, res)
    assert len(stats) == 4
    meta = json.loads((proc / dataset / "meta.json").read_text())
    total = sum(len(pd.read_csv(parts / dataset / "non_iid" / f"bank_{i}.csv")) for i in range(1, 5))
    test = pd.read_csv(proc / dataset / "test.csv")
    assert total == meta["train"]["rows"] and len(test) == meta["test"]["rows"]
    assert list(test.columns[:-1]) == meta["features"]
    assert (res / f"partition_{dataset}_non_iid.png").exists()
    # scaled (non-binary) training features are ~ standardised overall
    allbanks = pd.concat(pd.read_csv(parts / dataset / "non_iid" / f"bank_{i}.csv") for i in range(1, 5))
    scaled = [f for f, sd in zip(meta["features"], meta["scaler"]["std"]) if sd != 1.0]
    assert scaled and abs(allbanks[scaled].mean()).max() < 0.05
