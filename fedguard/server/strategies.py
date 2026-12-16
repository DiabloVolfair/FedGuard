"""Module 3: aggregation strategies.

``FedGuardStrategy`` extends Flower's FedAvg so FedGuard controls every step of
aggregation. Each round:

    1. configure_fit  -> send global weights + training settings to the banks
    2. banks train locally (bank_client.py) and return updated weights
    3. aggregate_fit  -> combine the updates into the new global model

Aggregation is written out explicitly (``weighted_average``) rather than hidden
inside Flower, because later phases plug into exactly this point:
    Phase 4: secure aggregation (server only sees masked updates, see
             fedguard/privacy/secure_agg.py)
    Phase 5: malicious-update detection / robust aggregation (aggregate_fn,
             see fedguard/defense/aggregator.py)

FedAvg vs FedProx: both average the same way. FedProx additionally tells each
bank to add a proximal term (mu/2)*||w - w_global||^2 to its loss, which keeps
banks with very different data (non-IID) from drifting apart.
"""

from __future__ import annotations

import json
import os
import time
from typing import Callable

import numpy as np
from flwr.common import (
    FitRes,
    GetPropertiesIns,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from fedguard.privacy.secure_agg import unmask_sum
from fedguard.server.versions import save_version, weights_sha256

Update = tuple[list[np.ndarray], int, dict]  # (weights, num_examples, metrics)


def weighted_average(updates: list[Update]) -> list[np.ndarray]:
    """FedAvg: w_global = sum_k (n_k / n) * w_k  (n_k = examples at bank k)."""
    total = sum(n for _, n, _ in updates)
    return [
        sum(w[i] * (n / total) for w, n, _ in updates).astype(updates[0][0][i].dtype)
        for i in range(len(updates[0][0]))
    ]


def update_norm(new: list[np.ndarray], old: list[np.ndarray]) -> float:
    """L2 size of a bank's change to the model (used for monitoring and Phase 5)."""
    return float(np.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(new, old))))


class FedGuardStrategy(FedAvg):
    def __init__(
        self,
        name: str,
        initial_weights: list[np.ndarray],
        local_epochs: int,
        learning_rate: float,
        proximal_mu: float = 0.0,
        logger=None,
        aggregate_fn: Callable[[list[Update], int, list[np.ndarray]], list[np.ndarray]] | None = None,
        num_rounds: int = 1,
        secure_agg: bool = False,
        **kwargs,
    ):
        self.name = name
        self.proximal_mu = proximal_mu
        self.logger = logger
        self.aggregate_fn = aggregate_fn or (lambda updates, rnd, global_w: weighted_average(updates))
        self.current_weights = initial_weights
        self.secure_agg = secure_agg
        self.compress = os.environ.get("FG_COMPRESS", "fp16")
        self._round_global = None
        self.public_keys: dict[int, str] = {}  # bank_id -> DH public key (hex), for secure aggregation
        self._train_cfg = {"local_epochs": local_epochs, "learning_rate": learning_rate,
                           "proximal_mu": proximal_mu, "num_rounds": num_rounds}
        super().__init__(
            initial_parameters=ndarrays_to_parameters(initial_weights),
            on_fit_config_fn=self._fit_config,
            fit_metrics_aggregation_fn=lambda m: {},
            evaluate_metrics_aggregation_fn=_weighted_client_metrics,
            **kwargs,
        )

    def _fit_config(self, server_round: int) -> dict:
        cfg = {"server_round": server_round, **self._train_cfg}
        if self.secure_agg:
            cfg["sa_public_keys"] = json.dumps(self.public_keys)
        elif self.compress != "none":
            cfg["compress"] = self.compress
        return cfg

    def configure_fit(self, server_round, parameters, client_manager):
        # Networked mode (Docker): before the first round, ask every connected bank for its
        # key-agreement public key, so banks can derive their pairwise masks.
        # (The local engine sets public_keys itself and never calls this method.)
        if self.secure_agg and not self.public_keys:
            n = self.min_available_clients
            client_manager.wait_for(n)
            for proxy in client_manager.all().values():
                props = proxy.get_properties(GetPropertiesIns(config={}), timeout=None,
                                             group_id=server_round).properties
                self.public_keys[int(props["bank_id"])] = str(props["public_key"])
            print(f"   [server] secure aggregation: collected public keys from banks "
                  f"{sorted(self.public_keys)}", flush=True)
        if not self.checkpoint(server_round):
            return []  # stopped: Flower skips the remaining rounds quickly
        instructions = super().configure_fit(server_round, parameters, client_manager)
        sha = self.start_round(parameters_to_ndarrays(parameters))
        for _, ins in instructions:
            ins.config["model_sha256"] = sha
        return instructions

    stopped = False

    def evaluate(self, server_round, parameters):
        if self.stopped:  # stopped from the dashboard: don't log the remaining (skipped) rounds
            return None
        return super().evaluate(server_round, parameters)

    def configure_evaluate(self, server_round, parameters, client_manager):
        return [] if self.stopped else super().configure_evaluate(server_round, parameters, client_manager)

    def checkpoint(self, server_round: int) -> bool:
        """Phase 8c: pause / resume / stop from the dashboard, checked before every round."""
        if self.stopped:
            return False
        if self.logger is None:
            return True
        from fedguard.server.control import checkpoint

        if not checkpoint(self.logger.run_dir, server_round, on_status=self.logger.set_status):
            self.stopped = True
        return not self.stopped

    def start_round(self, global_weights) -> str:
        """Phase 8b: called when a round starts; returns the checksum sent with the model."""
        self._round_t0 = time.time()
        self._round_global = [np.asarray(w, np.float32) for w in global_weights]
        self._round_sha = weights_sha256(global_weights)
        self._bytes_down_each = sum(np.asarray(w).nbytes for w in global_weights)
        return self._round_sha

    def fit_config_for(self, server_round: int, global_weights) -> dict:
        """Fit settings for one round incl. the model checksum (used by the local engine)."""
        return {**self.on_fit_config_fn(server_round), "model_sha256": self.start_round(global_weights)}

    def __repr__(self) -> str:
        return f"FedGuardStrategy({self.name}, mu={self.proximal_mu})"

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures,
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        if not results:
            return None, {}
        if failures and not self.accept_failures:
            return None, {}

        updates: list[Update] = []
        client_rows = []
        for _, res in results:
            w = parameters_to_ndarrays(res.parameters)
            m = dict(res.metrics)
            if m.get("compressed") and self._round_global is not None:  # Phase 8c: fp16 change -> weights
                w = [g + d.astype(np.float32) for g, d in zip(self._round_global, w)]
            masked = bool(m.get("secure_agg", 0))
            updates.append((w, res.num_examples, m))
            row = {
                "round": server_round,
                "bank_id": int(m.get("bank_id", -1)),
                "num_examples": res.num_examples,
                "train_loss": float(m.get("train_loss", float("nan"))),
                # Phase 8b: communication cost = bytes actually received from this bank
                "update_bytes": sum(len(t) for t in res.parameters.tensors),
                "train_seconds": float(m.get("train_seconds", float("nan"))),
                "model_verified": int(m["model_verified"]) if "model_verified" in m else None,
                # with secure aggregation the server cannot see a single bank's update
                "update_norm": float("nan") if masked else update_norm(w, self.current_weights),
            }
            if "epsilon" in m:
                row["epsilon"] = float(m["epsilon"])
                row["noise_multiplier"] = float(m["noise_multiplier"])
            client_rows.append(row)
        updates.sort(key=lambda u: u[2].get("bank_id", 0))  # deterministic order

        if all(u[2].get("secure_agg", 0) for u in updates):
            total = sum(n for _, n, _ in updates)
            new_weights = unmask_sum([u[0][0] for u in updates], total, self.current_weights)
        elif any(u[2].get("secure_agg", 0) for u in updates):
            raise RuntimeError("Mixed masked and unmasked updates: every bank must use secure aggregation")
        else:
            new_weights = self.aggregate_fn(updates, server_round, self.current_weights)
        self.current_weights = new_weights
        version = {}
        if self.logger is not None:  # Phase 8b: save this round's global model as a version
            rel, sha = save_version(self.logger.run_dir, server_round, new_weights)
            t0 = getattr(self, "_round_t0", None)
            version = {"model_sha256": sha, "model_path": rel,
                       "bytes_up": sum(r["update_bytes"] for r in client_rows),
                       "bytes_down": getattr(self, "_bytes_down_each", 0) * len(client_rows),
                       "round_seconds": round(time.time() - t0, 2) if t0 else None}

        # defence decisions per bank (Phase 5), if a defence is active
        report = {r["bank_id"]: r for r in getattr(self.aggregate_fn, "report", [])}
        for row in client_rows:
            row.update({k: v for k, v in report.get(row["bank_id"], {}).items() if k != "bank_id"})
        if self.logger:
            self.logger.log_clients(sorted(client_rows, key=lambda r: r["bank_id"]))
            eps = [r["epsilon"] for r in client_rows if "epsilon" in r]
            flagged = sorted(r["bank_id"] for r in client_rows if r.get("flagged"))
            excluded = sorted(r["bank_id"] for r in client_rows if r.get("included") == 0)
            self.logger.round_extra = {"secure_agg": int(self.secure_agg), **version,
                                       **({"epsilon_max": max(eps)} if eps else {}),
                                       **({"flagged": " ".join(map(str, flagged)),
                                           "excluded": " ".join(map(str, excluded))} if report else {})}
        return ndarrays_to_parameters(new_weights), {"num_clients": len(updates)}


def _weighted_client_metrics(metrics: list[tuple[int, dict]]) -> dict:
    """Average of each bank's local-validation metrics, weighted by size."""
    total = sum(n for n, _ in metrics) or 1
    keys = [k for k in ("f1", "precision", "recall", "pr_auc") if all(k in m for _, m in metrics)]
    return {f"clients_{k}": sum(n * float(m[k]) for n, m in metrics) / total for k in keys}


def build_strategy(name: str, initial_weights, cfg, logger=None, **kwargs) -> FedGuardStrategy:
    name = name.lower()
    if name not in ("fedavg", "fedprox"):
        raise ValueError(f"Unknown strategy '{name}' (use fedavg | fedprox)")
    mu = cfg.fl.fedprox_mu if name == "fedprox" else 0.0
    kwargs.setdefault("num_rounds", cfg.fl.num_rounds)
    kwargs.setdefault("secure_agg", cfg.privacy.secure_agg_enabled)
    return FedGuardStrategy(name, initial_weights, cfg.fl.local_epochs, cfg.fl.learning_rate,
                            proximal_mu=mu, logger=logger, **kwargs)
