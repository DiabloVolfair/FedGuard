"""Module 3: the federated aggregation server, run as a Flower simulation.

Two simulation engines, same Flower clients (BankClient) and strategy:
* ``local`` (default): banks run one after another inside this process. Each
  BankClient only holds its own data, and only weights pass between client
  and strategy, exactly as over the network. Reliable on any laptop.
* ``ray``: Flower's built-in simulation, each bank in its own Ray worker
  process. Needs Ray to start worker processes on your machine.
* ``grpc``: real network deployment (Phase 7). This process is only the server:
  it listens on FG_SERVER_ADDRESS (default 0.0.0.0:8080) and waits for
  FG_NUM_BANKS bank processes (``python -m fedguard.client.run_bank``), each in its
  own Docker container with only its own data file. The server itself holds
  only the global test set.

The server only ever receives model weights. After every round the server evaluates the
new global model on its held-out test set and logs the results.

Usage (from the FedGuard folder, .venv active):
    python -m fedguard.server.server_app                              # settings from .env
    python -m fedguard.server.server_app --strategy fedprox --rounds 20
    python -m fedguard.server.server_app --scheme iid --name my_run
    python -m fedguard.server.server_app --engine ray                 # Flower's Ray simulation
    python -m fedguard.server.server_app --engine grpc                # wait for bank containers

Results go to experiments/results/runs/<run name>/ (rounds.csv, clients.csv, run.json).
Phase 7 (docker-compose.yml) runs the same server and clients as separate containers.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
import warnings
from pathlib import Path

import torch
from flwr.client import ClientApp
from flwr.common import (
    Code,
    Context,
    FitRes,
    Status,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.simulation import run_simulation

from fedguard.data.loader import DATASET_NAMES  # noqa: E402
from fedguard.client.trainer import evaluate
from fedguard.config import CONFIG, Config
from fedguard.data.dataset import load_bank, load_test, num_banks
from fedguard.models import FraudNet, get_weights, set_weights
from fedguard.server.client_app import client_fn
from fedguard.server.round_logger import RoundLogger
from fedguard.server.strategies import build_strategy
from fedguard.utils import get_device, set_seed

warnings.filterwarnings("ignore", category=DeprecationWarning)
os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")  # no usage data sent to Flower's servers


class _HideDeprecation(logging.Filter):
    """Flower 1.x marks run_simulation as deprecated in favour of its `flwr run` CLI.
    It still works; the notice is hidden so the training log stays readable."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return "DEPRECATED FEATURE" not in msg and "deprecated feature" not in msg


logging.getLogger("flwr").addFilter(_HideDeprecation())

# ----------------------------------------------------------------------------- server side

def make_evaluate_fn(dataset: str, num_features: int, cfg: Config, logger: RoundLogger, total_rounds: int):
    X_te, y_te = load_test(dataset)
    device = get_device()
    model = FraudNet(num_features, cfg.fl.hidden_sizes, cfg.fl.dropout)

    def evaluate_fn(server_round, parameters, config):
        set_weights(model, parameters)
        m = evaluate(model, X_te, y_te, device)
        row = {"round": server_round, **{k: m[k] for k in
               ("loss", "f1", "precision", "recall", "pr_auc", "roc_auc", "best_f1")}}
        logger.log_round(row)
        tag = "initial model" if server_round == 0 else f"round {server_round:>2}/{total_rounds}"
        eps = logger.round_extra.get("epsilon_max") if server_round > 0 else None
        print(f"   [server] {tag}  test F1 {m['f1']:.4f}  precision {m['precision']:.4f}  "
              f"recall {m['recall']:.4f}  PR-AUC {m['pr_auc']:.4f}"
              + (f"  epsilon {eps:.2f}" if eps is not None else ""), flush=True)
        return m["loss"], {k: m[k] for k in ("f1", "pr_auc", "roc_auc")}

    return evaluate_fn


def run(strategy: str, dataset: str, scheme: str, rounds: int, name: str | None = None,
        cfg: Config = CONFIG, aggregate_fn=None, quiet: bool = False, engine: str | None = None) -> dict:
    """Run one federated training experiment. Returns the run summary."""
    engine = engine or os.environ.get("FG_ENGINE", "local")
    if engine == "grpc":
        # the server cannot see the banks' files; it is told how many banks will connect
        n = cfg.fl.num_banks
        X0, _ = load_test(dataset)
    else:
        n = num_banks(dataset, scheme)
        if n == 0:
            raise SystemExit(f"No bank files for {dataset}/{scheme}. Run: python -m fedguard.data.prepare --both")
        X0, _ = load_bank(1, dataset, scheme)
    os.environ["FG_DATASET"], os.environ["FG_PARTITION"] = dataset, scheme  # read by client workers

    set_seed(cfg.fl.seed)
    model = FraudNet(X0.shape[1], cfg.fl.hidden_sizes, cfg.fl.dropout)
    start_note = _start_from_active(model, cfg)
    name = name or f"{strategy}_{dataset}_{scheme}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = cfg.paths.results / "runs" / name
    logger = RoundLogger(run_dir, {
        "run": name, "strategy": strategy, "dataset": dataset, "partition": scheme,
        "num_banks": n, "rounds": rounds, "local_epochs": cfg.fl.local_epochs,
        "learning_rate": cfg.fl.learning_rate, "batch_size": cfg.fl.batch_size,
        "proximal_mu": cfg.fl.fedprox_mu if strategy == "fedprox" else 0.0, "engine": engine,
        "dp_enabled": cfg.privacy.dp_enabled,
        "dp_target_epsilon": cfg.privacy.target_epsilon if cfg.privacy.dp_enabled else None,
        "dp_max_grad_norm": cfg.privacy.max_grad_norm if cfg.privacy.dp_enabled else None,
        "secure_agg": cfg.privacy.secure_agg_enabled,
        "attack": cfg.defense.attack_type, "malicious_banks": cfg.defense.malicious_ids,
        "defense": cfg.defense.defense,
        "start_from": start_note,
    })
    from fedguard.server.versions import save_version

    rel0, sha0 = save_version(run_dir, 0, get_weights(model))  # version 0 = the starting model
    logger.round_extra = {"model_sha256": sha0, "model_path": rel0}
    if start_note:
        print(f"   starting from the active model: {start_note}")
    if cfg.defense.malicious_ids:
        print(f"   attack: bank(s) {cfg.defense.malicious_ids} run '{cfg.defense.attack_type}' "
              f"from round {cfg.defense.attack_start_round}; defence: {cfg.defense.defense}")
    elif cfg.defense.defense != "none":
        print(f"   defence: {cfg.defense.defense}")
    if cfg.privacy.secure_agg_enabled and (cfg.defense.defense != "none" or cfg.defense.malicious_ids):
        raise SystemExit("Secure aggregation hides individual updates, so the server cannot inspect them for "
                         "attacks. Run Phase 5 experiments with FG_SECURE_AGG_ENABLED=false.")
    if aggregate_fn is None and cfg.defense.defense != "none":
        from fedguard.defense.aggregator import DefenseAggregator

        aggregate_fn = DefenseAggregator(cfg.defense.defense, cfg)
    if cfg.privacy.dp_enabled or cfg.privacy.secure_agg_enabled:
        print(f"   privacy: DP={'on, target epsilon ' + str(cfg.privacy.target_epsilon) if cfg.privacy.dp_enabled else 'off'}"
              f", secure aggregation={'on' if cfg.privacy.secure_agg_enabled else 'off'}")
    if engine == "ray" and cfg.privacy.secure_agg_enabled:
        raise SystemExit("Secure aggregation needs the key-exchange step, supported with --engine local only.")
    print(f">> Federated run '{name}': {strategy}, {dataset}/{scheme}, {n} banks, {rounds} rounds ({engine} engine)")

    strat = build_strategy(
        strategy, get_weights(model), cfg, logger=logger, aggregate_fn=aggregate_fn,
        fraction_fit=1.0, fraction_evaluate=1.0, min_fit_clients=n, min_evaluate_clients=n,
        min_available_clients=n,
        evaluate_fn=make_evaluate_fn(dataset, X0.shape[1], cfg, logger, rounds),
        num_rounds=rounds,
    )
    del X0

    try:
        if engine == "local":
            _run_local(strat, n, rounds, dataset, scheme, cfg)
        elif engine == "grpc":
            _run_grpc(strat, n, rounds)
        else:
            _run_ray(strat, n, rounds, quiet)
    except BaseException:
        logger.finish(status="failed")
        raise

    if strat.stopped and not logger.clients:
        logger.finish(status="stopped")
        print(">> Stopped before the first round finished; nothing to save.")
        return {"status": "stopped"}
    if not logger.clients:
        logger.finish(status="failed")
        raise SystemExit("!! No bank returned an update, so the model never trained. "
                         "Scroll up for the client error (look for 'Traceback').")
    # final global model, used by the dashboard's Predict page
    torch.save([torch.as_tensor(w) for w in strat.current_weights], run_dir / "global_model.pt")
    summary = logger.finish(status="stopped" if strat.stopped else "finished")
    f = summary["final"]
    print(f">> Done in {summary['duration_s']:.0f}s. Final global model: F1 {f.get('f1', float('nan')):.4f}, "
          f"PR-AUC {f.get('pr_auc', float('nan')):.4f}. Logs: {run_dir}")
    return summary


def _start_from_active(model, cfg: Config) -> str | None:
    """Phase 8b: with FG_START_FROM_ACTIVE=true a run continues from the admin's active
    (possibly rolled-back) model version instead of a fresh random model."""
    if os.environ.get("FG_START_FROM_ACTIVE", "false").lower() != "true":
        return None
    from fedguard.server.versions import get_active, load_weights

    active = get_active(cfg.paths.results)
    if not active:
        print("   FG_START_FROM_ACTIVE is set but no active model was chosen; starting fresh.")
        return None
    try:
        set_weights(model, load_weights(cfg.paths.results / active["path"]))
    except Exception as exc:  # noqa: BLE001  (missing file or different model size)
        print(f"   could not load the active model ({exc.__class__.__name__}); starting fresh.")
        return None
    return f"{active['run']} round {active['round']} (sha256 {active['sha256'][:12]})"


def _run_local(strat, n: int, rounds: int, dataset: str, scheme: str, cfg: Config) -> None:
    """In-process simulation: the same Flower round protocol, without separate processes.

    Per round: strategy.configure (fit config) -> every BankClient.fit(global weights)
    -> strategy.aggregate_fit(updates) -> strategy.evaluate(new global model).
    """
    from fedguard.client.bank_client import BankClient

    from fedguard.client.bank_settings import apply_bank_settings

    device = get_device()
    clients = []
    for b in range(1, n + 1):
        X, y = load_bank(b, dataset, scheme)
        bcfg, note = apply_bank_settings(b, cfg)  # Phase 8: a bank's own privacy choice
        if note:
            print(f"   bank {b}: {note}")
        if b in cfg.defense.malicious_ids:
            from fedguard.client.attacks import MaliciousBankClient

            clients.append(MaliciousBankClient(b, X, y, bcfg, cfg.defense.attack_type, device=device))
        else:
            clients.append(BankClient(b, X, y, bcfg, device=device))

    if strat.secure_agg:  # setup step: banks publish their key-agreement public keys
        strat.public_keys = {c.bank_id: c.get_properties({})["public_key"] for c in clients}

    from fedguard.client.heartbeat import Heartbeat

    hb = Heartbeat([c.bank_id for c in clients], cfg)  # Phase 8b: banks report status + health
    hb.start()
    try:
        _local_rounds(strat, clients, rounds)
    finally:
        hb.stop()


def _local_rounds(strat, clients, rounds: int) -> None:
    params = strat.initialize_parameters(client_manager=None)
    strat.evaluate(0, params)
    for rnd in range(1, rounds + 1):
        if not strat.checkpoint(rnd):
            break
        global_weights = parameters_to_ndarrays(params)
        fit_config = strat.fit_config_for(rnd, global_weights)
        results = []
        for c in clients:
            weights, num_examples, metrics = c.fit(global_weights, fit_config)
            results.append((None, FitRes(Status(Code.OK, ""), ndarrays_to_parameters(weights),
                                         num_examples, metrics)))
        params, _ = strat.aggregate_fit(rnd, results, [])
        strat.evaluate(rnd, params)


def _run_grpc(strat, n: int, rounds: int) -> None:
    """Real deployment: a Flower gRPC server that waits for n bank containers."""
    from flwr.server import start_server

    address = os.environ.get("FG_SERVER_ADDRESS", "0.0.0.0:8080")
    certificates = None
    tls_dir = os.environ.get("FG_TLS_DIR", "")  # Phase 9: encrypt the bank <-> server link
    if tls_dir:
        from pathlib import Path

        d = Path(tls_dir)
        certificates = tuple((d / f).read_bytes() for f in ("ca.crt", "server.crt", "server.key"))
    print(f"   [server] listening on {address} ({'TLS' if certificates else 'no TLS'}), "
          f"waiting for {n} banks to connect ...", flush=True)
    start_server(server_address=address, config=ServerConfig(num_rounds=rounds, round_timeout=None),
                 strategy=strat, certificates=certificates)


def _run_ray(strat, n: int, rounds: int, quiet: bool) -> None:
    def server_fn(context: Context):
        return ServerAppComponents(strategy=strat, config=ServerConfig(num_rounds=rounds))

    use_gpu = torch.cuda.is_available() and os.environ.get("FG_CLIENT_GPU", "true").lower() != "false"
    backend_config = {
        "client_resources": {"num_cpus": 1, "num_gpus": (1.0 / n) if use_gpu else 0.0},
        "init_args": {"logging_level": logging.ERROR, "log_to_driver": False},
    }
    if quiet:
        logging.getLogger("flwr").setLevel(logging.WARNING)
    run_simulation(server_app=ServerApp(server_fn=server_fn), client_app=ClientApp(client_fn=client_fn),
                   num_supernodes=n, backend_config=backend_config)


def main(argv=None):
    c = CONFIG
    p = argparse.ArgumentParser(description="FedGuard federated training (simulation, or networked with --engine grpc)")
    p.add_argument("--strategy", default=c.fl.strategy, choices=["fedavg", "fedprox"])
    p.add_argument("--dataset", default=c.data.dataset, choices=DATASET_NAMES)
    p.add_argument("--scheme", default=c.fl.partition, choices=["iid", "non_iid", "natural"])
    p.add_argument("--rounds", type=int, default=c.fl.num_rounds)
    p.add_argument("--name", default=None, help="run folder name (default: auto)")
    p.add_argument("--engine", default=os.environ.get("FG_ENGINE", "local"), choices=["local", "ray", "grpc"])
    a = p.parse_args(argv)
    run(a.strategy, a.dataset, a.scheme, a.rounds, a.name, engine=a.engine)


if __name__ == "__main__":
    main()
