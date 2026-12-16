"""Training and evaluation loops shared by bank clients and the baseline.

``train`` supports:
* class weighting for imbalance (pos_weight in BCEWithLogitsLoss)
* FedProx: adds (mu/2)*||w - w_global||^2 to the loss (Phase 3, non-IID data)
* any optimizer / loader, including Opacus-wrapped ones (Phase 4, DP)
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fedguard.metrics import compute_metrics


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True,
                seed: int = 42) -> DataLoader:
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None)


def train(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    pos_weight: float = 1.0,
    device: torch.device | str = "cpu",
    proximal_mu: float = 0.0,
    global_params: list[torch.Tensor] | None = None,
) -> float:
    """Train in place. Returns the mean loss of the last epoch."""
    model.to(device).train()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    if proximal_mu > 0 and global_params is not None:
        global_params = [g.detach().to(device) for g in global_params]

    last = 0.0
    for _ in range(epochs):
        total, n = 0.0, 0
        for xb, yb in loader:
            if len(xb) == 0:  # Opacus Poisson sampling can yield empty batches
                continue
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            if proximal_mu > 0 and global_params is not None:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                loss = loss + (proximal_mu / 2) * prox
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
            n += len(xb)
        last = total / max(n, 1)
    return last


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device: torch.device | str = "cpu",
            batch_size: int = 8192) -> np.ndarray:
    model.to(device).eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def evaluate(model: nn.Module, X: np.ndarray, y: np.ndarray, device: torch.device | str = "cpu",
             threshold: float = 0.5) -> dict:
    """Metrics + unweighted BCE loss on (X, y)."""
    prob = predict(model, X, device)
    eps = 1e-7
    p = np.clip(prob, eps, 1 - eps)
    loss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return {"loss": loss, **compute_metrics(y, prob, threshold)}
