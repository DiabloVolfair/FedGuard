"""Make demo CSVs for the bank portal's "Upload & scan" page (Phase 8).

Takes PaySim transactions that were NOT used for training (outside the stratified sample
from Phase 1), so the scan shows how the federated model does on unseen data.

    python -m scripts.make_sample_upload                       # 5,000 rows, ~2% fraud
    python -m scripts.make_sample_upload --rows 20000 --fraud 0.01

Writes to data/samples/:
    bank_upload_labelled.csv    with the isFraud column  -> scan + "Train with this data"
    bank_upload_unlabelled.csv  without isFraud           -> scan only (what a bank has day to day)
"""

from __future__ import annotations

import argparse

import pandas as pd

from fedguard.config import CONFIG
from fedguard.data.loader import LABEL, PAYSIM_DTYPES, _find_csv

COLS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
        "oldbalanceDest", "newbalanceDest", "isFraud"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", type=int, default=5000)
    p.add_argument("--fraud", type=float, default=0.02, help="share of fraud rows (default 0.02)")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args(argv)

    path = _find_csv(CONFIG.paths.data_raw / "paysim", "*.csv")
    print(f">> reading {path.name} ...")
    df = pd.read_csv(path, usecols=COLS, dtype={c: PAYSIM_DTYPES[c] for c in COLS})

    # rows used in training = the same stratified sample Phase 1 drew (same seed): leave them out
    max_rows, seed = CONFIG.data.max_rows, CONFIG.fl.seed
    used = set()
    if max_rows and len(df) > max_rows:
        frac = max_rows / len(df)
        lab = df["isFraud"].rename(LABEL)
        for _, g in lab.groupby(lab, observed=True):
            used.update(g.sample(frac=frac, random_state=seed).index)
    unseen = df.drop(index=list(used))
    print(f"   {len(unseen):,} transactions were not used for training")

    n_fraud = max(1, int(a.rows * a.fraud))
    fraud = unseen[unseen["isFraud"] == 1]
    normal = unseen[unseen["isFraud"] == 0]
    out = pd.concat([fraud.sample(min(n_fraud, len(fraud)), random_state=a.seed),
                     normal.sample(a.rows - min(n_fraud, len(fraud)), random_state=a.seed)])
    out = out.sample(frac=1.0, random_state=a.seed).sort_values("step").reset_index(drop=True)

    d = CONFIG.paths.root / "data" / "samples"
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / "bank_upload_labelled.csv", index=False)
    out.drop(columns=["isFraud"]).to_csv(d / "bank_upload_unlabelled.csv", index=False)
    print(f">> wrote {len(out):,} rows ({int(out['isFraud'].sum())} fraud) to data/samples/"
          "bank_upload_labelled.csv and bank_upload_unlabelled.csv")


if __name__ == "__main__":
    main()
