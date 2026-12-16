"""Module 4a: differential privacy for local training (Opacus, DP-SGD).

How DP-SGD protects each transaction:
1. every transaction's gradient is computed separately (per-sample gradients),
2. each one is clipped to a maximum size C (``max_grad_norm``), so no single
   transaction can move the model much,
3. Gaussian noise with std = noise_multiplier * C is added to the summed gradient.

The privacy guarantee is (epsilon, delta)-DP: the trained model is almost
equally likely whether or not any one transaction was in the bank's data.
Smaller epsilon = stronger privacy = more noise = usually lower accuracy.
Opacus's accountant tracks epsilon as training goes on; FedGuard calibrates the
noise so that after *all* federated rounds each bank has spent at most the
target epsilon.
"""

from __future__ import annotations

import warnings

import torch
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from torch import nn
from torch.utils.data import DataLoader


class DPTrainer:
    """Wraps a bank's model / optimizer / data loader with Opacus, once, and keeps
    the privacy accountant alive across federated rounds."""

    def __init__(self, model: nn.Module, loader: DataLoader, lr: float, total_epochs: int,
                 target_epsilon: float, target_delta: float, max_grad_norm: float,
                 noise_multiplier: float = 0.0, secure_mode: bool = False):
        errors = ModuleValidator.validate(model, strict=False)
        if errors:
            raise ValueError(f"Model is not compatible with Opacus: {errors}")
        self.target_delta = target_delta
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        with warnings.catch_warnings():
            # Opacus notes that its fast (non-cryptographic) RNG is fine for research
            warnings.simplefilter("ignore")
            self.engine = PrivacyEngine(secure_mode=secure_mode)
            if noise_multiplier > 0:
                self.model, self.optimizer, self.loader = self.engine.make_private(
                    module=model, optimizer=optimizer, data_loader=loader,
                    noise_multiplier=noise_multiplier, max_grad_norm=max_grad_norm)
            else:
                self.model, self.optimizer, self.loader = self.engine.make_private_with_epsilon(
                    module=model, optimizer=optimizer, data_loader=loader,
                    target_epsilon=target_epsilon, target_delta=target_delta,
                    epochs=total_epochs, max_grad_norm=max_grad_norm)
        self.noise_multiplier = float(self.optimizer.noise_multiplier)

    def epsilon(self) -> float:
        """Privacy budget spent so far (all rounds) by this bank."""
        try:
            return float(self.engine.get_epsilon(self.target_delta))
        except ValueError:  # no steps taken yet
            return 0.0
