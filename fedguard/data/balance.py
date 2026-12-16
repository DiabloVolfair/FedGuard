"""Class-imbalance handling (fraud is ~0.1% of PaySim).

Applied *locally at each bank, on training data only*; the test set always
keeps the real fraud rate.

* ``pos_weight``: weight for the fraud class in BCEWithLogitsLoss (default
  approach: no synthetic data, works with differential privacy).
* ``smote``: oversample fraud with SMOTE (optional, for comparison experiments).
"""

from __future__ import annotations

import numpy as np


def pos_weight(y: np.ndarray, cap: float = 100.0) -> float:
    """negatives / positives, capped so a bank with very few frauds doesn't explode the loss."""
    pos = max(int((y == 1).sum()), 1)
    neg = int((y == 0).sum())
    return float(min(neg / pos, cap))


def smote(X: np.ndarray, y: np.ndarray, ratio: float = 0.1, seed: int = 42):
    """Oversample fraud until fraud:genuine = ``ratio``. Returns (X, y)."""
    from imblearn.over_sampling import SMOTE

    n_pos = int((y == 1).sum())
    if n_pos < 2:
        return X, y
    current = n_pos / max(int((y == 0).sum()), 1)
    if current >= ratio:
        return X, y
    sampler = SMOTE(sampling_strategy=ratio, k_neighbors=min(5, n_pos - 1), random_state=seed)
    X_res, y_res = sampler.fit_resample(X, y)
    return X_res.astype(np.float32), y_res.astype(np.int64)
