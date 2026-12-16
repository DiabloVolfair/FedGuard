"""Phase 4 tests: secure aggregation is exact and hides updates; DP client tracks epsilon."""

from dataclasses import replace

import numpy as np
import pytest

from fedguard.client.bank_client import BankClient
from fedguard.config import CONFIG
from fedguard.privacy.secure_agg import KeyPair, decode, flatten, mask_update, unmask_sum
from fedguard.server.strategies import weighted_average


def _weights(seed):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(8, 4)).astype(np.float32), rng.normal(size=4).astype(np.float32)]


def test_shared_secret_is_symmetric():
    a, b = KeyPair(), KeyPair()
    assert a.shared_seed(b.public) == b.shared_seed(a.public)
    assert a.shared_seed(b.public) != a.shared_seed(KeyPair().public)


def test_secure_aggregate_equals_fedavg_and_hides_updates():
    ids, sizes = [1, 2, 3, 4], [100, 2500, 40, 900]
    ws = [_weights(i) for i in ids]
    keys = {i: KeyPair() for i in ids}
    pubs = {i: k.public for i, k in keys.items()}
    masked = [mask_update(w, n, i, keys[i], pubs, round_=7) for i, w, n in zip(ids, ws, sizes)]
    agg = unmask_sum(masked, sum(sizes), ws[0])
    ref = weighted_average([(w, n, {}) for w, n in zip(ws, sizes)])
    for a, r in zip(agg, ref):
        np.testing.assert_allclose(a, r, atol=1e-6)
    # a single masked update says nothing about the real one
    seen = decode(masked[0]) / sizes[0]
    assert abs(np.corrcoef(seen, flatten(ws[0]))[0, 1]) < 0.5
    assert np.abs(seen).mean() > 1e3


def test_masks_change_every_round():
    keys = {1: KeyPair(), 2: KeyPair()}
    pubs = {i: k.public for i, k in keys.items()}
    w = _weights(0)
    assert not np.array_equal(mask_update(w, 10, 1, keys[1], pubs, 1), mask_update(w, 10, 1, keys[1], pubs, 2))


def _toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    return X, (X[:, 0] > 1.5).astype(np.int64)


def test_dp_client_reports_growing_epsilon_within_budget():
    cfg = replace(CONFIG, privacy=replace(CONFIG.privacy, dp_enabled=True, target_epsilon=3.0, batch_size=256))
    X, y = _toy()
    client = BankClient(1, X, y, cfg)
    params = client.get_parameters({})
    eps = []
    for rnd in (1, 2, 3):
        params, _, m = client.fit(params, {"local_epochs": 1, "num_rounds": 3, "server_round": rnd})
        eps.append(m["epsilon"])
    assert eps[0] < eps[1] < eps[2] <= 3.0 * 1.05
    assert m["noise_multiplier"] > 0


def test_secure_agg_client_returns_masked_vector():
    cfg = replace(CONFIG, privacy=replace(CONFIG.privacy, secure_agg_enabled=True))
    X, y = _toy()
    c1, c2 = BankClient(1, X, y, cfg), BankClient(2, X, y, cfg)
    import json
    keys = json.dumps({1: c1.get_properties({})["public_key"], 2: c2.get_properties({})["public_key"]})
    out, n, m = c1.fit(c1.get_parameters({}), {"local_epochs": 1, "server_round": 1, "sa_public_keys": keys})
    assert m["secure_agg"] == 1 and len(out) == 1 and out[0].dtype == np.uint64
