"""Phase 5 tests: attacks change updates as intended; detectors and robust rules work."""

from dataclasses import replace

import numpy as np

from fedguard.client.attacks import MaliciousBankClient
from fedguard.config import CONFIG
from fedguard.defense.aggregator import DefenseAggregator
from fedguard.defense.detectors import coordinate_median, cosine_scores, krum_select, norm_ratios, trimmed_mean
from fedguard.defense.reputation import ReputationManager


def _honest_deltas(n=4, d=50, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=d)
    return np.stack([base + 0.2 * rng.normal(size=d) for _ in range(n)])


def test_detectors_flag_poisoned_updates():
    D = _honest_deltas()
    flipped = np.vstack([D, -D[0]])           # points the other way
    scaled = np.vstack([D, 10 * D[0]])        # 10x too large
    assert cosine_scores(flipped)[-1] < 0 < cosine_scores(flipped)[:-1].min()
    assert norm_ratios(scaled)[-1] > 3 > norm_ratios(scaled)[:-1].max()
    assert 4 not in krum_select(scaled, f=1)


def test_robust_rules_ignore_one_outlier():
    D = np.vstack([_honest_deltas(), np.full(50, 1e6)])
    honest_mean = _honest_deltas().mean(0)
    assert np.abs(coordinate_median(D) - honest_mean).max() < 1.0
    assert np.abs(trimmed_mean(D, 0.2) - honest_mean).max() < 1.0


def test_reputation_drops_and_recovers():
    r = ReputationManager(penalty=0.5, recovery=0.1, threshold=0.5)
    r.update(1, True); r.update(1, True)
    assert not r.trusted(1)
    for _ in range(3):
        r.update(1, False)
    assert r.trusted(1)


def test_fedguard_aggregator_excludes_attacker_and_keeps_honest():
    cfg = replace(CONFIG, defense=replace(CONFIG.defense, defense="fedguard"))
    agg = DefenseAggregator("fedguard", cfg)
    g = [np.zeros(50, dtype=np.float32)]
    D = _honest_deltas()
    updates = [([D[i].astype(np.float32)], 100, {"bank_id": i + 1}) for i in range(4)]
    updates.append(([(-10 * D[0]).astype(np.float32)], 1000, {"bank_id": 5}))
    new = agg(updates, 1, g)
    rep = {r["bank_id"]: r for r in agg.report}
    assert rep[5]["flagged"] == 1 and rep[5]["included"] == 0
    assert all(rep[b]["included"] == 1 for b in range(1, 5))
    np.testing.assert_allclose(new[0], D.mean(0), atol=1e-5)


def _toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    return X, (X[:, 0] > 1.5).astype(np.int64)


def test_attacks_change_the_update():
    X, y = _toy()
    for attack in ("label_flip", "noise", "scaling"):
        c = MaliciousBankClient(2, X, y, CONFIG, attack)
        g = c.get_parameters({})
        w, n, _ = c.fit(g, {"server_round": 1, "local_epochs": 1})
        assert any(not np.allclose(a, b) for a, b in zip(w, g))
        if attack == "scaling":
            assert n == 10 * len(c.y_train)
