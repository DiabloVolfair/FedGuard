"""Phase 8d tests: Sparkov, BAF and synthetic data go through the whole data pipeline.

Small files with the real datasets' columns are generated here, so the tests run without
downloading anything."""

import json

import numpy as np
import pandas as pd
import pytest

from fedguard.data.loader import DATASET_NAMES, GROUP, LABEL, load_dataset
from fedguard.data.partition import natural_partition
from fedguard.data.prepare import prepare
from fedguard.data.preprocess import build_features
from scripts.generate_synthetic import generate

STATES = ["NY", "PA", "TX", "CA", "FL", "IL", "OH", "WA", "AZ", "GA"]


def fake_sparkov(path, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2019-01-01")
    cards = rng.integers(10**15, 10**16, 60)
    card = rng.choice(cards, n)
    secs = np.sort(rng.integers(0, 3600 * 24 * 300, n))
    fraud = rng.random(n) < 0.03
    df = pd.DataFrame({
        "Unnamed: 0": np.arange(n), "trans_date_trans_time": (t0 + pd.to_timedelta(secs, "s")).astype(str),
        "cc_num": card, "merchant": "fraud_X", "category": rng.choice(["grocery_pos", "shopping_net", "travel"], n),
        "amt": np.where(fraud, rng.uniform(300, 1200, n), rng.uniform(1, 150, n)).round(2),
        "first": "A", "last": "B", "gender": rng.choice(["M", "F"], n), "street": "s", "city": "c",
        "state": [STATES[c % len(STATES)] for c in card], "zip": 10001,
        "lat": rng.uniform(25, 48, n), "long": rng.uniform(-120, -70, n), "city_pop": rng.integers(100, 10**6, n),
        "job": "j", "dob": "1980-05-01", "trans_num": [f"t{i}" for i in range(n)], "unix_time": 1325376000 + secs,
        "merch_lat": rng.uniform(25, 48, n), "merch_long": rng.uniform(-120, -70, n), "is_fraud": fraud.astype(int),
    })
    path.mkdir(parents=True, exist_ok=True)
    df.iloc[: n // 2].to_csv(path / "fraudTrain.csv", index=False)
    df.iloc[n // 2:].to_csv(path / "fraudTest.csv", index=False)


def fake_baf(path, n=3000, seed=0):
    from fedguard.data.preprocess import BAF_CATEGORIES, BAF_NUMERIC

    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(-1, 50, n).astype(float) for c in BAF_NUMERIC})
    for c, cats in BAF_CATEGORIES.items():
        df[c] = rng.choice(cats, n)
    df["device_fraud_count"] = 0
    df["month"] = rng.integers(0, 8, n)
    df["fraud_bool"] = (rng.random(n) < 0.03).astype(int)
    path.mkdir(parents=True, exist_ok=True)
    df.to_csv(path / "Base.csv", index=False)


@pytest.fixture
def raw(tmp_path):
    fake_sparkov(tmp_path / "raw" / "sparkov")
    fake_baf(tmp_path / "raw" / "baf")
    out = tmp_path / "raw" / "synthetic"
    out.mkdir(parents=True)
    generate(20000, 5, seed=1).to_csv(out / "synthetic.csv", index=False)
    return tmp_path


@pytest.mark.parametrize("name", ["sparkov", "baf", "synthetic"])
def test_loader_and_features(raw, name):
    df = load_dataset(name, raw / "raw")
    assert LABEL in df and GROUP in df and df[LABEL].sum() > 0
    f = build_features(name, df.drop(columns=[GROUP]))
    feats = f.drop(columns=[LABEL])
    assert len(f) == len(df) and np.isfinite(feats.to_numpy()).all()
    assert not {"cc_num", "first", "last", "street", "trans_num", "nameOrig", "month"} & set(f.columns)  # no ids/PII


def test_sparkov_card_history_uses_only_the_past(raw):
    df = load_dataset("sparkov", raw / "raw")
    assert (df["secs_since_prev"] >= -1).all()
    first = df[df["card_txn_count"] == 0]
    assert (first["secs_since_prev"] == -1).all() and (first["amt_vs_card_mean"] == 1.0).all()


def test_natural_partition_regions_and_generated_banks():
    states = np.array(["NY", "CA", "TX", "FL", "IL", "NY", "WA"])
    banks, members = natural_partition(states, 5)
    assert members[1] == ["NY"] and "CA" in members[5] and "TX" in members[4]   # Northeast ... West
    assert sorted(np.concatenate(banks).tolist()) == list(range(len(states)))
    g = np.array(["bank_2", "bank_1", "bank_2", "bank_3"])
    banks, _ = natural_partition(g, 3)
    assert banks[1].tolist() == [0, 2]
    months = np.array([f"month_{m}" for m in [0, 1, 2, 3, 4, 5, 6, 7] * 10])
    banks, members = natural_partition(months, 5)
    assert all(len(b) for b in banks) and sum(len(m) for m in members.values()) == 8


@pytest.mark.parametrize("name", ["sparkov", "baf", "synthetic"])
def test_prepare_natural_split(raw, name):
    stats = prepare(name, "natural", 5, 0.5, 0, 0.2, 1, 42, raw / "raw", raw / "processed",
                    raw / "partitions", raw / "results")
    assert len(stats) == 5 and stats["transactions"].sum() > 0
    meta = json.loads((raw / "processed" / name / "meta.json").read_text())
    assert meta["bank_groups_by_partition"]["natural"]
    assert (raw / "partitions" / name / "natural" / "bank_5.csv").exists()


def test_generator_patterns_differ_by_bank():
    df = generate(50000, 5, seed=3)
    assert set(df["bank"]) == {1, 2, 3, 4, 5}
    pats = df[df.isFraud == 1].groupby("bank")["pattern"].agg(set)
    assert pats[2] != pats[4]                      # banks see different kinds of fraud
    assert (df["amount"] >= 0).all() and set(df["type"]) <= {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
    assert len(generate(30000, 12, seed=3)["bank"].unique()) == 12


def test_dataset_names_everywhere():
    from api.schemas import StartRun

    for name in DATASET_NAMES:
        assert StartRun(dataset=name, partition="natural").dataset == name
