"""Phase 2 tests: model, metrics, training loop, FedProx term, Flower client."""

import numpy as np
import pytest
import torch

from fedguard.client.bank_client import BankClient
from fedguard.client.trainer import evaluate, make_loader, train
from fedguard.metrics import compute_metrics
from fedguard.models import FraudNet, get_weights, set_weights


def _toy(n=4000, d=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 2.0).astype(np.int64)  # ~4% positives, learnable
    return X, y


def test_forward_shape_and_weights_roundtrip():
    m1, m2 = FraudNet(8), FraudNet(8)
    assert m1(torch.zeros(5, 8)).shape == (5,)
    set_weights(m2, get_weights(m1))
    for a, b in zip(get_weights(m1), get_weights(m2)):
        np.testing.assert_array_equal(a, b)


def test_metrics_perfect_and_degenerate():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_metrics(y, p)
    assert m["f1"] == m["roc_auc"] == m["pr_auc"] == 1.0
    m0 = compute_metrics(np.array([0, 0]), np.array([0.1, 0.2]))
    assert np.isnan(m0["roc_auc"]) and m0["f1"] == 0.0


def test_training_learns():
    torch.manual_seed(0)
    X, y = _toy()
    model = FraudNet(8)
    before = evaluate(model, X, y)["pr_auc"]
    train(model, make_loader(X, y, 128), torch.optim.Adam(model.parameters(), 1e-2), 5, pos_weight=5.0)
    after = evaluate(model, X, y)
    assert after["pr_auc"] > before + 0.3 and after["roc_auc"] > 0.95


def test_fedprox_keeps_weights_closer_to_global():
    X, y = _toy()
    dists = []
    for mu in (0.0, 10.0):
        torch.manual_seed(0)
        model = FraudNet(8)
        g = [p.detach().clone() for p in model.parameters()]
        train(model, make_loader(X, y, 128), torch.optim.Adam(model.parameters(), 1e-2), 3,
              proximal_mu=mu, global_params=g)
        dists.append(sum(((p - q) ** 2).sum().item() for p, q in zip(model.parameters(), g)))
    assert dists[1] < dists[0]


def test_bank_client_fit_and_evaluate():
    X, y = _toy()
    client = BankClient(1, X, y)
    params = client.get_parameters({})
    new_params, n, fit_metrics = client.fit(params, {"local_epochs": 2})
    assert n == len(client.y_train) and fit_metrics["bank_id"] == 1
    assert any(not np.allclose(a, b) for a, b in zip(params, new_params))
    loss, n_val, ev = client.evaluate(new_params, {})
    assert n_val == len(client.y_val) and 0 <= ev["f1"] <= 1 and loss > 0
