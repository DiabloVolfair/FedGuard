"""Per-bank trust scores across rounds (FedGuard's own defence).

Every bank starts with trust 1.0. Each round:
    flagged  -> trust *= penalty   (e.g. halves)
    clean    -> trust = min(1, trust + recovery)
A bank whose trust is below the threshold is excluded from aggregation, even
in a round where its update happens to look normal. This stops an attacker
that alternates between honest and poisoned rounds, and lets a bank that was
flagged once by mistake earn its way back.
"""

from __future__ import annotations


class ReputationManager:
    def __init__(self, penalty: float = 0.5, recovery: float = 0.1, threshold: float = 0.5):
        self.penalty, self.recovery, self.threshold = penalty, recovery, threshold
        self.trust: dict[int, float] = {}

    def update(self, bank_id: int, flagged: bool) -> float:
        t = self.trust.get(bank_id, 1.0)
        t = t * self.penalty if flagged else min(1.0, t + self.recovery)
        self.trust[bank_id] = t
        return t

    def trusted(self, bank_id: int) -> bool:
        return self.trust.get(bank_id, 1.0) >= self.threshold
