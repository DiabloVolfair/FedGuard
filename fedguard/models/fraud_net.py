"""FraudNet: the shared model every bank trains.

A small multilayer perceptron for tabular data. Deliberately uses no
BatchNorm: Opacus (differential privacy, Phase 4) needs per-sample gradients,
which BatchNorm breaks. Output is a single logit; sigmoid(logit) = P(fraud).
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
from torch import nn


class FraudNet(nn.Module):
    def __init__(self, in_features: int, hidden: tuple[int, ...] = (64, 32), dropout: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.sigmoid(self(x))


# --- Converting weights to / from plain NumPy arrays (what Flower sends over the network) ---

def _unwrap(model: nn.Module) -> nn.Module:
    """Opacus wraps the model in GradSampleModule; keys get a '_module.' prefix."""
    return getattr(model, "_module", model)


def get_weights(model: nn.Module) -> list[np.ndarray]:
    return [v.detach().cpu().numpy().copy() for v in _unwrap(model).state_dict().values()]


def set_weights(model: nn.Module, weights: list[np.ndarray]) -> None:
    m = _unwrap(model)
    keys = m.state_dict().keys()
    m.load_state_dict(OrderedDict((k, torch.as_tensor(w)) for k, w in zip(keys, weights)), strict=True)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in _unwrap(model).parameters())
