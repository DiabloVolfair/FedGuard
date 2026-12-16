"""Simulated malicious banks (Module 5 experiments).

A compromised or dishonest bank can try to damage the shared model
("model poisoning"). FedGuard simulates three well-known attacks:

* label_flip: trains on its data with fraud/genuine labels swapped, so its
  update teaches the model to call fraud genuine.
* noise:      skips training and sends random weights (global + Gaussian noise).
* scaling:    label-flip update, boosted by a factor (e.g. 10x) so it dominates
  the average, and the bank also claims 10x more transactions than it has
  (FedAvg weights updates by claimed size). Also called model replacement.

The attacker behaves honestly until ``attack_start_round``.
"""

from __future__ import annotations

import numpy as np

from fedguard.client.bank_client import BankClient
from fedguard.client.trainer import make_loader

ATTACKS = ("label_flip", "noise", "scaling")


class MaliciousBankClient(BankClient):
    def __init__(self, bank_id, X, y, cfg, attack: str, **kwargs):
        if attack not in ATTACKS:
            raise ValueError(f"Unknown attack '{attack}' (use {', '.join(ATTACKS)})")
        super().__init__(bank_id, X, y, cfg, **kwargs)
        self.attack = attack
        d = cfg.defense
        self.start_round, self.factor, self.noise_std = d.attack_start_round, d.scaling_factor, d.noise_std
        self.rng = np.random.default_rng(cfg.fl.seed + 1000 + bank_id)
        if attack in ("label_flip", "scaling"):
            batch = cfg.privacy.batch_size if cfg.privacy.dp_enabled else cfg.fl.batch_size
            self.honest_loader = self.loader
            self.flipped_loader = make_loader(self.X_train, 1 - self.y_train, batch, seed=cfg.fl.seed + bank_id)

    def train_round(self, parameters, config):
        # the attack changes what this bank "trained"; BankClient.fit then sends it as usual
        rnd = int(config.get("server_round", 1))
        if rnd < self.start_round:
            return super().train_round(parameters, config)

        if self.attack == "noise":
            weights = [w + self.rng.normal(0, self.noise_std, w.shape).astype(w.dtype) for w in parameters]
            return weights, len(self.y_train), {"bank_id": self.bank_id, "train_loss": float("nan")}

        # label_flip / scaling: train on flipped labels
        self.loader = self.flipped_loader
        weights, n, metrics = super().train_round(parameters, config)
        self.loader = self.honest_loader
        if self.attack == "scaling":
            weights = [g + self.factor * (w - g) for w, g in zip(weights, parameters)]
            n = int(n * self.factor)
        return weights, n, metrics
