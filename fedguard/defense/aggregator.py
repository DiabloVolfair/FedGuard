"""Plugs the detectors into the server's aggregation step.

``DefenseAggregator(updates, round, global_weights)`` returns the new global
weights and records, per bank, what the defence saw and decided
(``self.report``), which the server writes to clients.csv for the dashboard.
"""

from __future__ import annotations

import numpy as np

from fedguard.server.strategies import Update, weighted_average

from .detectors import (
    coordinate_median,
    cosine_scores,
    deltas,
    flat,
    krum_select,
    norm_ratios,
    trimmed_mean,
    unflat,
)
from .reputation import ReputationManager

DEFENSES = ("none", "norm", "cosine", "krum", "trimmed_mean", "median", "fedguard")


class DefenseAggregator:
    def __init__(self, method: str, cfg):
        if method not in DEFENSES:
            raise ValueError(f"Unknown defence '{method}' (use {', '.join(DEFENSES)})")
        self.method, self.d = method, cfg.defense
        self.reputation = ReputationManager(self.d.trust_penalty, self.d.trust_recovery, self.d.trust_threshold)
        self.report: list[dict] = []

    def __call__(self, updates: list[Update], rnd: int, global_weights: list[np.ndarray]) -> list[np.ndarray]:
        ids = [int(u[2].get("bank_id", i + 1)) for i, u in enumerate(updates)]
        D = deltas([u[0] for u in updates], global_weights)
        nr, cs = norm_ratios(D), cosine_scores(D)
        flagged = np.zeros(len(updates), dtype=bool)
        keep = np.ones(len(updates), dtype=bool)
        new = None

        if self.method in ("norm", "fedguard"):
            flagged |= nr > self.d.norm_ratio_threshold
        if self.method in ("cosine", "fedguard"):
            flagged |= cs < self.d.cosine_threshold
        if self.method == "fedguard":
            for i, b in enumerate(ids):
                self.reputation.update(b, bool(flagged[i]))
            # excluded if flagged now, or if its trust is too low from earlier rounds
            keep = np.array([self.reputation.trusted(b) for b in ids]) & ~flagged
        elif self.method in ("norm", "cosine"):
            keep = ~flagged
        elif self.method == "krum":
            sel = krum_select(D, self.d.assumed_malicious)
            keep = np.isin(np.arange(len(updates)), sel)
            flagged = ~keep
        elif self.method == "trimmed_mean":
            new = flat(global_weights) + trimmed_mean(D, self.d.trim_fraction)
        elif self.method == "median":
            new = flat(global_weights) + coordinate_median(D)

        if new is not None:
            weights = unflat(new, global_weights)
        elif keep.any():
            weights = weighted_average([u for u, k in zip(updates, keep) if k])
        else:  # everything rejected: keep the old model
            weights = [w.copy() for w in global_weights]

        self.report = [{
            "bank_id": b, "norm_ratio": float(nr[i]), "cosine": float(cs[i]),
            "flagged": int(flagged[i]), "included": int(keep[i]) if new is None else 1,
            "trust": float(self.reputation.trust.get(b, 1.0)),
        } for i, b in enumerate(ids)]
        return weights
