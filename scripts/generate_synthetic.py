"""Phase 8d: FedGuard synthetic transaction generator (PaySim-style columns).

Real datasets give realism; this generator gives CONTROL: you choose how many banks there
are, how big each one is, how much fraud each sees and which kinds of fraud. Useful for
  * runs with 10, 20, 50 banks (scaling experiments),
  * banks that see *different kinds* of fraud (does federation help a bank catch fraud it
    has never seen locally? see the fairness view),
  * demo files for the bank portal's Upload & scan page, and drifted files to test the
    drift warning.

Fraud patterns (each row is one transaction, labelled isFraud=1):
  account_takeover   attacker empties the account: TRANSFER / CASH_OUT of the full balance
  mule_fanout        money sent to fresh "mule" accounts (destination had zero balance)
  card_testing       tiny night-time payments to test a stolen card, then over-limit payments
  balance_mismatch   ledger manipulated: balance does not change after a cash-out
  night_burst        large cash-outs between midnight and 5 am

Usage:
    python -m scripts.generate_synthetic                         # 5 banks, 1,000,000 rows
    python -m scripts.generate_synthetic --banks 10 --rows 2000000
    python -m fedguard.data.prepare --dataset synthetic --all    # then train as usual
    python -m scripts.generate_synthetic --upload-for 4 --rows 5000           # portal demo file
    python -m scripts.generate_synthetic --upload-for 4 --rows 5000 --drift   # drifted demo file

Output: data/raw/synthetic/synthetic.csv (or data/samples/... for uploads).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
PATTERNS = ["account_takeover", "mule_fanout", "card_testing", "balance_mismatch", "night_burst"]

# Default bank profiles: share of rows, fraud rate, mix of transaction types, mix of fraud patterns.
PROFILES = [
    {"name": "large retail bank", "share": 0.30, "fraud_rate": 0.0015,
     "types": [0.25, 0.30, 0.02, 0.35, 0.08], "patterns": {"account_takeover": 0.7, "card_testing": 0.3}},
    {"name": "business bank", "share": 0.25, "fraud_rate": 0.0010,
     "types": [0.15, 0.25, 0.01, 0.20, 0.39], "patterns": {"mule_fanout": 0.6, "account_takeover": 0.4}},
    {"name": "digital-only bank", "share": 0.20, "fraud_rate": 0.0030,
     "types": [0.20, 0.35, 0.01, 0.38, 0.06], "patterns": {"account_takeover": 0.5, "night_burst": 0.5}},
    {"name": "card issuer", "share": 0.15, "fraud_rate": 0.0020,
     "types": [0.10, 0.15, 0.05, 0.65, 0.05], "patterns": {"card_testing": 0.6, "balance_mismatch": 0.4}},
    {"name": "small cooperative bank", "share": 0.10, "fraud_rate": 0.0050,
     "types": [0.30, 0.35, 0.02, 0.25, 0.08],
     "patterns": {"balance_mismatch": 0.3, "mule_fanout": 0.3, "night_burst": 0.4}},
]
DAY_HOURS = np.array([1, 0.5, 0.3, 0.3, 0.5, 1, 2, 4, 6, 8, 9, 9, 9, 9, 9, 9, 9, 8, 7, 6, 5, 4, 3, 2], float)
TYPE_AMOUNT = {"CASH_IN": (10.5, 1.2), "CASH_OUT": (11.0, 1.2), "DEBIT": (8.0, 1.0),
               "PAYMENT": (8.5, 1.1), "TRANSFER": (12.0, 1.4)}  # lognormal (mean, sigma) of the amount


def profiles_for(num_banks: int, rng: np.random.Generator) -> list[dict]:
    """The 5 defaults; more banks reuse them with random variation."""
    out = []
    for i in range(num_banks):
        p = dict(PROFILES[i % len(PROFILES)])
        if i >= len(PROFILES):
            p["fraud_rate"] *= float(rng.uniform(0.5, 2.0))
            p["name"] = f"{p['name']} #{i // len(PROFILES) + 1}"
        out.append(p)
    shares = np.array([p["share"] for p in out])
    for p, s in zip(out, shares / shares.sum()):
        p["share"] = float(s)
    return out


def _step(rng, n, hours=None):
    hour = rng.choice(24, n, p=DAY_HOURS / DAY_HOURS.sum()) if hours is None else rng.choice(hours, n)
    return rng.integers(0, 30, n) * 24 + hour


def genuine(rng: np.random.Generator, n: int, type_mix, amount_scale: float = 1.0) -> pd.DataFrame:
    t = rng.choice(TYPES, n, p=np.asarray(type_mix) / np.sum(type_mix))
    mu = np.array([TYPE_AMOUNT[x][0] for x in t]) + np.log(amount_scale)
    sd = np.array([TYPE_AMOUNT[x][1] for x in t])
    amount = np.round(rng.lognormal(mu, sd), 2)
    cash_in = t == "CASH_IN"
    # Honest customers keep money in the account: the balance covers the spend with some left over
    # (rarely they spend almost everything). Cash-in accounts may start empty.
    cover = np.where(rng.random(n) < 0.03, rng.uniform(1.0, 1.1, n), rng.lognormal(1.5, 1.0, n) + 1.05)
    old = np.where(cash_in, np.round(rng.lognormal(11.5, 1.5, n) * (rng.random(n) > 0.15), 2), np.round(amount * cover, 2))
    new = np.where(cash_in, old + amount, np.maximum(old - amount, 0.0))
    merchant = t == "PAYMENT"
    dold = np.where(merchant, 0.0, np.round(rng.lognormal(12, 1.6, n) * (rng.random(n) > 0.05), 2))
    dnew = np.where(merchant, 0.0, np.where(cash_in, np.maximum(dold - amount, 0), dold + amount))
    return pd.DataFrame({"step": _step(rng, n), "type": t, "amount": amount, "oldbalanceOrg": old,
                         "newbalanceOrig": np.round(new, 2), "oldbalanceDest": dold,
                         "newbalanceDest": np.round(dnew, 2), "isFraud": 0, "pattern": "genuine",
                         "_merchant": merchant})


def fraud(rng: np.random.Generator, n: int, pattern: str) -> pd.DataFrame:
    old = np.round(rng.lognormal(12.0, 1.3, n), 2)
    if pattern == "account_takeover":
        t = rng.choice(["TRANSFER", "CASH_OUT"], n)
        amount, new = old.copy(), np.zeros(n)
        dold = np.where(t == "TRANSFER", 0.0, np.round(rng.lognormal(11, 1.5, n), 2))
        dnew = np.where(t == "TRANSFER", 0.0, dold + amount)           # PaySim quirk: dest not updated
        step = _step(rng, n)
    elif pattern == "mule_fanout":
        t = np.full(n, "TRANSFER")
        amount = np.round(np.minimum(rng.lognormal(10.0, 0.6, n), old * 0.6), 2)
        new, dold, dnew = old - amount, np.zeros(n), amount
        step = _step(rng, n)
    elif pattern == "card_testing":
        t = np.full(n, "PAYMENT")
        small = rng.random(n) < 0.5
        amount = np.where(small, np.round(rng.uniform(0.5, 9.99, n), 2), np.round(old * rng.uniform(1.2, 3.0, n), 2))
        new = np.where(small, old - amount, 0.0)                         # over-limit: balance can't cover it
        dold = dnew = np.zeros(n)
        step = np.where(small, _step(rng, n, hours=[0, 1, 2, 3, 4]), _step(rng, n))
    elif pattern == "balance_mismatch":
        t = rng.choice(["CASH_OUT", "DEBIT"], n)
        amount = np.round(old * rng.uniform(0.2, 0.9, n), 2)
        new = old.copy()                                                 # money left, balance unchanged
        dold = np.round(rng.lognormal(11, 1.5, n), 2)
        dnew = dold + amount
        step = _step(rng, n)
    elif pattern == "night_burst":
        t = np.full(n, "CASH_OUT")
        amount = np.round(old * rng.uniform(0.8, 1.0, n), 2)
        new = old - amount
        dold = np.round(rng.lognormal(11, 1.5, n), 2)
        dnew = dold + amount
        step = _step(rng, n, hours=[0, 1, 2, 3, 4])
    else:
        raise ValueError(f"Unknown pattern {pattern}; choose from {PATTERNS}")
    return pd.DataFrame({"step": step, "type": t, "amount": amount, "oldbalanceOrg": old,
                         "newbalanceOrig": np.round(new, 2), "oldbalanceDest": dold,
                         "newbalanceDest": np.round(dnew, 2), "isFraud": 1, "pattern": pattern,
                         "_merchant": t == "PAYMENT"})


def bank_rows(rng, bank_id: int, profile: dict, n: int, drift: bool = False) -> pd.DataFrame:
    n_fraud = max(int(round(n * profile["fraud_rate"])), 1)
    types = list(profile["types"])
    if drift:  # different customers: far more transfers, 5x larger amounts
        types = [0.05, 0.15, 0.0, 0.1, 0.7]
    parts = [genuine(rng, n - n_fraud, types, amount_scale=5.0 if drift else 1.0)]
    pats = list(profile["patterns"])
    counts = rng.multinomial(n_fraud, np.array(list(profile["patterns"].values())) / sum(profile["patterns"].values()))
    parts += [fraud(rng, c, p) for p, c in zip(pats, counts) if c]
    df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    df["bank"] = bank_id
    m = len(df)
    df["nameOrig"] = [f"C{bank_id}{i:09d}" for i in rng.integers(0, 10**9, m)]
    df["nameDest"] = np.where(df.pop("_merchant"), [f"M{i:09d}" for i in rng.integers(0, 10**9, m)],
                              [f"C{i:09d}" for i in rng.integers(0, 10**9, m)])
    df["isFlaggedFraud"] = 0
    return df


COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
           "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud", "bank", "pattern"]


def generate(rows: int, num_banks: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    profs = profiles_for(num_banks, rng)
    sizes = rng.multinomial(rows, [p["share"] for p in profs])
    df = pd.concat([bank_rows(rng, i + 1, p, int(n)) for i, (p, n) in enumerate(zip(profs, sizes))],
                   ignore_index=True)
    return df.sort_values("step", kind="stable").reset_index(drop=True)[COLUMNS]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="FedGuard synthetic PaySim-style data")
    p.add_argument("--rows", type=int, default=1_000_000)
    p.add_argument("--banks", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--upload-for", type=int, default=None, metavar="BANK",
                   help="write a bank-portal upload file for this bank instead of a training set")
    p.add_argument("--drift", action="store_true", help="(with --upload-for) customers unlike the bank's usual ones")
    a = p.parse_args(argv)

    if a.upload_for:
        rng = np.random.default_rng(a.seed + 1000 * a.upload_for)
        prof = profiles_for(max(a.banks, a.upload_for), rng)[a.upload_for - 1]
        df = bank_rows(rng, a.upload_for, prof, a.rows, drift=a.drift)
        df = df[[c for c in COLUMNS if c not in ("bank", "pattern")]]
        out = a.out or ROOT / "data" / "samples" / f"synthetic_bank{a.upload_for}_upload{'_drift' if a.drift else ''}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"Wrote {len(df):,} rows ({int(df['isFraud'].sum())} fraud) for bank {a.upload_for} -> {out}")
        return

    df = generate(a.rows, a.banks, a.seed)
    out = a.out or ROOT / "data" / "raw" / "synthetic" / "synthetic.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    s = df.groupby("bank").agg(rows=("isFraud", "size"), fraud=("isFraud", "sum"))
    s["fraud_rate_%"] = (100 * s["fraud"] / s["rows"]).round(3)
    s["patterns"] = df[df.isFraud == 1].groupby("bank")["pattern"].agg(lambda x: ", ".join(sorted(set(x))))
    print(s.to_string())
    print(f"\nWrote {len(df):,} rows to {out}\nNext: python -m fedguard.data.prepare --dataset synthetic --all")


if __name__ == "__main__":
    main()
