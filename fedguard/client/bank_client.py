"""Module 2: a bank as a Flower federated-learning client.

Each bank keeps its transactions private. In every federated round it:
1. receives the current global model weights from the server,
2. trains on its own data for a few local epochs,
3. sends back only the updated weights (+ sample count and metrics).

Raw data never leaves the bank. Privacy options (Phase 4, set in .env):
* FG_DP_ENABLED: train with DP-SGD (Opacus); the bank reports its epsilon.
* FG_SECURE_AGG_ENABLED: send a masked update instead of the raw weights,
  so the server can only recover the sum over all banks.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from flwr.client import NumPyClient
from sklearn.model_selection import train_test_split

from fedguard.client.heartbeat import log_event, set_status
from fedguard.config import CONFIG
from fedguard.data.balance import pos_weight as compute_pos_weight
from fedguard.data.balance import smote
from fedguard.models import FraudNet, get_weights, set_weights
from fedguard.server.versions import weights_nbytes, weights_sha256
from fedguard.privacy.secure_agg import KeyPair, mask_update

from .trainer import evaluate, make_loader, train


class BankClient(NumPyClient):
    def __init__(self, bank_id: int, X: np.ndarray, y: np.ndarray, cfg=CONFIG,
                 device: str | torch.device = "cpu", val_fraction: float = 0.1):
        self.bank_id = bank_id
        self.cfg = cfg
        self.device = device
        fl = cfg.fl
        stratify = y if (y == 1).sum() >= 2 else None
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X, y, test_size=val_fraction, stratify=stratify, random_state=fl.seed + bank_id
        )
        if fl.use_smote:
            self.X_train, self.y_train = smote(self.X_train, self.y_train, seed=fl.seed)
        self.pos_weight = compute_pos_weight(self.y_train, cap=fl.pos_weight_cap)
        self.model = FraudNet(X.shape[1], fl.hidden_sizes, fl.dropout)
        self.privacy = cfg.privacy
        batch = self.privacy.batch_size if self.privacy.dp_enabled else fl.batch_size
        self.loader = make_loader(self.X_train, self.y_train, batch, seed=fl.seed + bank_id)
        self.dp = None  # DPTrainer, created on the first round (needs the total number of rounds)
        self.keypair = KeyPair() if self.privacy.secure_agg_enabled else None

    # --- Flower API ---
    def get_parameters(self, config):
        return get_weights(self.model)

    def get_properties(self, config):
        """Public information a bank shares before training: its key-agreement public key."""
        props = {"bank_id": self.bank_id}
        if self.keypair is not None:
            props["public_key"] = format(self.keypair.public, "x")
        return props

    def fit(self, parameters, config):
        rnd = int(config.get("server_round", 0))
        b = self.bank_id
        if "model_sha256" in config:
            ok = weights_sha256(parameters) == config["model_sha256"]
            log_event(b, f"Round {rnd}: received the global model, checksum "
                         + (f"OK ({config['model_sha256'][:12]}…)" if ok else "MISMATCH, model changed in transit"),
                      "info" if ok else "error")
        else:
            log_event(b, f"Round {rnd}: received the global model")
        log_event(b, f"Round {rnd}: training locally on {len(self.y_train):,} of my transactions"
                     + (f", {config.get('local_epochs')} epoch(s)" if config.get("local_epochs") else ""))
        try:
            weights, n, metrics = self.train_round(parameters, config)
        except Exception as exc:
            log_event(b, f"Round {rnd}: training failed: {exc.__class__.__name__}: {exc}", "error")
            raise
        weights, n, metrics = self.pack_update(weights, parameters, n, metrics, config)
        loss = metrics.get("train_loss")
        eps = metrics.get("epsilon")
        log_event(b, f"Round {rnd}: done in {metrics.get('train_seconds', 0):.1f} s"
                     + (f", loss {loss:.4f}" if isinstance(loss, float) and loss == loss else "")
                     + (f", privacy spent ε={eps:.2f}" if eps is not None else ""))
        how = ("masked (secure aggregation)" if metrics.get("secure_agg")
               else "float16 change" if metrics.get("compressed") else "full weights")
        log_event(b, f"Round {rnd}: sent my model update to the server: {metrics['update_bytes'] / 1024:.1f} KB, {how}. "
                     "No transactions were sent.")
        return weights, n, metrics

    @staticmethod
    def pack_update(weights, parameters, n, metrics, config):
        """Phase 8c: send the CHANGE to the model (new - received) as float16: half the bytes,
        and a change is small, so float16 keeps it accurate. Not with secure aggregation
        (masked updates must be exact)."""
        if config.get("compress") == "fp16" and not metrics.get("secure_agg"):
            weights = [(np.asarray(w, np.float32) - np.asarray(g, np.float32)).astype(np.float16)
                       for w, g in zip(weights, parameters)]
            metrics["compressed"] = 1
        metrics["update_bytes"] = weights_nbytes(weights)
        return weights, n, metrics

    def train_round(self, parameters, config):
        t0 = time.time()
        rnd = int(config.get("server_round", 0))
        set_status(self.bank_id, "training", rnd)
        try:
            weights, n, metrics = self._fit(parameters, config)
        finally:
            set_status(self.bank_id, "idle", rnd)
        # Phase 8b: did we train on exactly the model the server published? + communication cost
        if "model_sha256" in config:
            metrics["model_verified"] = int(weights_sha256(parameters) == config["model_sha256"])
        metrics["train_seconds"] = round(time.time() - t0, 3)
        return weights, n, metrics

    def _fit(self, parameters, config):
        fl = self.cfg.fl
        epochs = int(config.get("local_epochs", fl.local_epochs))
        lr = float(config.get("learning_rate", fl.learning_rate))
        mu = float(config.get("proximal_mu", 0.0))
        metrics = {"bank_id": self.bank_id}

        if self.privacy.dp_enabled:
            if self.dp is None:
                from fedguard.privacy.dp import DPTrainer

                total_epochs = int(config.get("num_rounds", fl.num_rounds)) * epochs
                p = self.privacy
                self.dp = DPTrainer(self.model, self.loader, p.learning_rate, total_epochs, p.target_epsilon,
                                    p.target_delta, p.max_grad_norm, p.noise_multiplier)
                self.model, self.loader = self.dp.model, self.dp.loader
            set_weights(self.model, parameters)
            # Note: with DP the FedProx term is not applied (Opacus clips per-sample
            # gradients of the data loss only).
            loss = train(self.model, self.loader, self.dp.optimizer, epochs, self.pos_weight, self.device)
            metrics.update(epsilon=self.dp.epsilon(), noise_multiplier=self.dp.noise_multiplier)
        else:
            set_weights(self.model, parameters)
            global_params = [torch.as_tensor(w) for w in parameters] if mu > 0 else None
            optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
            loss = train(self.model, self.loader, optimizer, epochs, self.pos_weight, self.device,
                         proximal_mu=mu, global_params=global_params)
        metrics["train_loss"] = loss

        weights, n = get_weights(self.model), len(self.y_train)
        if self.keypair is not None and "sa_public_keys" in config:
            public_keys = {int(k): int(v, 16) for k, v in json.loads(config["sa_public_keys"]).items()}
            masked = mask_update(weights, n, self.bank_id, self.keypair, public_keys,
                                 int(config.get("server_round", 0)))
            metrics["secure_agg"] = 1
            return [masked], n, metrics
        return weights, n, metrics

    def evaluate(self, parameters, config):
        set_weights(self.model, parameters)
        m = evaluate(self.model, self.X_val, self.y_val, self.device)
        metrics = {k: m[k] for k in ("f1", "precision", "recall", "pr_auc", "roc_auc")}
        metrics["bank_id"] = self.bank_id
        return m["loss"], len(self.y_val), metrics


def make_bank_client(bank_id: int, dataset: str | None = None, scheme: str | None = None,
                     cfg=CONFIG) -> BankClient:
    """Build a client from the partition files written in Phase 1."""
    from fedguard.data.dataset import load_bank

    X, y = load_bank(bank_id, dataset, scheme)
    return BankClient(bank_id, X, y, cfg)
