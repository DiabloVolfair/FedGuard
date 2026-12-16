"""Module 5: detecting malicious updates and robust aggregation.

All methods look at each bank's *update* = (its new weights - current global
weights), flattened into one vector. Benign banks push the model in broadly
similar directions; poisoned updates tend to be unusually large or point the
other way.

Detectors (flag suspicious banks, then average the rest):
* norm:   size of each update relative to the median update size (the median
          cannot be dragged by one attacker). Flags ratio > threshold (3x).
          A ratio, rather than a z-score, because with non-IID banks honest
          update sizes legitimately differ; a z-score on near-identical banks
          would flag the one honest bank whose data looks different.
* cosine: cosine similarity between a bank's update and the coordinate-wise
          median update. Flags updates pointing away (similarity < threshold).

Robust aggregation rules (no explicit flagging needed):
* krum (multi-Krum, Blanchard et al. 2017): score each update by the summed
          squared distance to its n-f-2 nearest neighbours; keep the n-f best.
* trimmed_mean (Yin et al. 2018): per coordinate, drop the largest and
          smallest trim_fraction of values, average the rest.
* median: per coordinate median.
"""

from __future__ import annotations

import numpy as np


def flat(weights: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([w.ravel() for w in weights]).astype(np.float64)


def unflat(vec: np.ndarray, like: list[np.ndarray]) -> list[np.ndarray]:
    out, i = [], 0
    for w in like:
        out.append(vec[i:i + w.size].reshape(w.shape).astype(w.dtype))
        i += w.size
    return out


def deltas(updates: list[list[np.ndarray]], global_weights: list[np.ndarray]) -> np.ndarray:
    g = flat(global_weights)
    return np.stack([flat(u) - g for u in updates])


# ----------------------------------------------------------------------------- detectors

def norm_ratios(D: np.ndarray) -> np.ndarray:
    """Each update's L2 norm divided by the median norm."""
    norms = np.linalg.norm(D, axis=1)
    return norms / (np.median(norms) + 1e-12)


def cosine_scores(D: np.ndarray) -> np.ndarray:
    """Cosine similarity of each update to the coordinate-wise median update."""
    ref = np.median(D, axis=0)
    ref_n = np.linalg.norm(ref) + 1e-12
    return (D @ ref) / (np.linalg.norm(D, axis=1) * ref_n + 1e-12)


# ----------------------------------------------------------------------------- robust rules

def krum_select(D: np.ndarray, f: int) -> np.ndarray:
    """Indices of the n-f updates with the best (lowest) Krum score."""
    n = len(D)
    k = max(n - f - 2, 1)
    dist = ((D[:, None, :] - D[None, :, :]) ** 2).sum(-1)
    scores = np.array([np.sort(np.delete(dist[i], i))[:k].sum() for i in range(n)])
    return np.sort(np.argsort(scores)[: max(n - f, 1)])


def trimmed_mean(D: np.ndarray, fraction: float) -> np.ndarray:
    n = len(D)
    t = min(int(np.floor(fraction * n)), (n - 1) // 2)
    s = np.sort(D, axis=0)
    return s[t:n - t].mean(axis=0)


def coordinate_median(D: np.ndarray) -> np.ndarray:
    return np.median(D, axis=0)
