"""Phase 3 tests: aggregation maths and the strategy's aggregate_fit."""

import numpy as np
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

from fedguard.config import CONFIG
from fedguard.server.round_logger import RoundLogger
from fedguard.server.strategies import build_strategy, update_norm, weighted_average


def test_weighted_average_weights_by_examples():
    a = [np.array([0.0, 0.0]), np.array([1.0])]
    b = [np.array([4.0, 8.0]), np.array([5.0])]
    out = weighted_average([(a, 300, {}), (b, 100, {})])  # 3:1 weighting
    np.testing.assert_allclose(out[0], [1.0, 2.0])
    np.testing.assert_allclose(out[1], [2.0])


def test_update_norm():
    assert update_norm([np.array([3.0, 4.0])], [np.zeros(2)]) == 5.0


def test_fedprox_sends_mu_and_fedavg_does_not():
    w0 = [np.zeros(2)]
    assert build_strategy("fedavg", w0, CONFIG).on_fit_config_fn(1)["proximal_mu"] == 0.0
    assert build_strategy("fedprox", w0, CONFIG).on_fit_config_fn(1)["proximal_mu"] == CONFIG.fl.fedprox_mu


def test_aggregate_fit_combines_and_logs(tmp_path):
    w0 = [np.zeros(3, dtype=np.float32)]
    logger = RoundLogger(tmp_path, {"run": "t"}, use_db=False)
    strat = build_strategy("fedavg", w0, CONFIG, logger=logger)
    ok = Status(code=Code.OK, message="")
    results = [
        (None, FitRes(ok, ndarrays_to_parameters([np.full(3, 2.0, np.float32)]), 100, {"bank_id": 1, "train_loss": 0.1})),
        (None, FitRes(ok, ndarrays_to_parameters([np.full(3, 6.0, np.float32)]), 100, {"bank_id": 2, "train_loss": 0.2})),
    ]
    params, metrics = strat.aggregate_fit(1, results, [])
    np.testing.assert_allclose(parameters_to_ndarrays(params)[0], 4.0)
    assert metrics["num_clients"] == 2
    assert [r["bank_id"] for r in logger.clients] == [1, 2]
    assert (tmp_path / "clients.csv").exists()
