"""Split training data across simulated banks.

* IID: every bank gets a random, equal-sized slice (same fraud rate everywhere).
  Unrealistic but a useful reference point.
* Non-IID (Dirichlet): for each class, the share each bank receives is drawn
  from Dir(alpha). Banks end up with different sizes AND different fraud rates,
  like real banks with different customer bases. Lower alpha = more different.
"""

from __future__ import annotations

import numpy as np


def iid_partition(y: np.ndarray, num_banks: int, seed: int = 42) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    return [np.sort(part) for part in np.array_split(idx, num_banks)]


def dirichlet_partition(
    y: np.ndarray,
    num_banks: int,
    alpha: float = 0.5,
    seed: int = 42,
    min_fraud: int = 10,
    min_size_frac: float = 0.02,
    max_tries: int = 1000,
) -> list[np.ndarray]:
    """Label-skewed split. Retries until every bank has at least ``min_fraud``
    fraud cases and ``min_size_frac`` of the data, so no bank is useless."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    n_fraud = int((y == 1).sum())
    min_fraud = min(min_fraud, n_fraud // num_banks)
    min_size = int(min_size_frac * len(y))

    for _ in range(max_tries):
        parts: list[list[np.ndarray]] = [[] for _ in range(num_banks)]
        for c in classes:
            idx_c = rng.permutation(np.flatnonzero(y == c))
            props = rng.dirichlet(np.full(num_banks, alpha))
            cuts = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            for b, chunk in enumerate(np.split(idx_c, cuts)):
                parts[b].append(chunk)
        banks = [np.sort(np.concatenate(p)) for p in parts]
        if all(len(b) >= min_size and (y[b] == 1).sum() >= min_fraud for b in banks):
            return banks
    raise RuntimeError(
        f"Could not find a split with >= {min_fraud} frauds per bank after {max_tries} tries; "
        "increase FG_DIRICHLET_ALPHA or use fewer banks."
    )


# Phase 8d: US regions for the Sparkov dataset with 5 banks (one regional bank per region).
US_REGIONS_5 = {
    "Northeast": "CT ME MA NH RI VT NJ NY PA DE MD DC",
    "Southeast": "VA WV NC SC GA FL KY TN AL MS AR LA",
    "Midwest": "OH IN IL MI WI MN IA MO ND SD NE KS",
    "Southwest": "TX OK NM AZ",
    "West": "CO WY MT ID UT NV CA OR WA AK HI",
}


def natural_partition(groups: np.ndarray, num_banks: int) -> tuple[list[np.ndarray], dict[int, list[str]]]:
    """Each bank gets WHOLE groups (a US state, a month, a generated bank), so banks differ the way
    real banks do. Groups are assigned largest-first to the bank with the fewest rows so far,
    except: 5 banks + US states -> the five US regions above."""
    groups = np.asarray(groups).astype(str)
    names, counts = np.unique(groups, return_counts=True)
    state_to_region = {st: r for r, sts in US_REGIONS_5.items() for st in sts.split()}
    if num_banks == len(US_REGIONS_5) and set(names) <= set(state_to_region):
        regions = list(US_REGIONS_5)
        assign = {g: regions.index(state_to_region[g]) for g in names}
    elif len(names) == num_banks and all(n.startswith("bank_") for n in names):
        assign = {g: int(g.split("_")[1]) - 1 for g in names}   # generator already said which bank
    else:
        if len(names) < num_banks:
            raise ValueError(f"Only {len(names)} natural groups for {num_banks} banks; use fewer banks.")
        load = np.zeros(num_banks)
        assign = {}
        for g, c in sorted(zip(names, counts), key=lambda t: -t[1]):
            b = int(np.argmin(load))
            assign[g] = b
            load[b] += c
    bank_of_row = np.array([assign[g] for g in groups])
    banks = [np.flatnonzero(bank_of_row == b) for b in range(num_banks)]
    members = {b + 1: sorted(g for g, a in assign.items() if a == b) for b in range(num_banks)}
    return banks, members


def partition(y: np.ndarray, scheme: str, num_banks: int, alpha: float, seed: int, min_fraud: int,
              groups: np.ndarray | None = None):
    if scheme == "natural":
        if groups is None:
            raise ValueError("This dataset has no natural split; use iid or non_iid.")
        return natural_partition(groups, num_banks)[0]
    if scheme == "iid":
        return iid_partition(y, num_banks, seed)
    if scheme == "non_iid":
        return dirichlet_partition(y, num_banks, alpha, seed, min_fraud)
    raise ValueError(f"Unknown partition scheme '{scheme}' (use iid | non_iid | natural)")


def partition_stats(y: np.ndarray, banks: list[np.ndarray]) -> list[dict]:
    rows = []
    for i, b in enumerate(banks, start=1):
        fraud = int((y[b] == 1).sum())
        rows.append({
            "bank": f"bank_{i}",
            "transactions": len(b),
            "fraud": fraud,
            "fraud_rate_pct": round(100 * fraud / max(len(b), 1), 4),
            "share_of_data_pct": round(100 * len(b) / len(y), 2),
        })
    return rows
