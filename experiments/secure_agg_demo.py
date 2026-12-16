"""Phase 4 demo: what the server sees with and without secure aggregation.

Uses the real FraudNet size and the real non-IID bank sizes. Prints, for one
bank, its true model weights vs the masked numbers the server receives, then
shows that adding all masked updates gives exactly the FedAvg result.

Usage:  python -m experiments.secure_agg_demo
Output: printed report + experiments/results/secure_agg_demo.txt
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout

import numpy as np
import torch

from fedguard.config import CONFIG
from fedguard.data.dataset import load_meta
from fedguard.models import FraudNet, get_weights
from fedguard.privacy.secure_agg import KeyPair, decode, flatten, mask_update, unmask_sum
from fedguard.server.strategies import weighted_average


def demo() -> None:
    try:
        meta = load_meta()
        sizes = [b["transactions"] for b in meta["banks"]]
        n_features = meta["num_features"]
    except FileNotFoundError:
        sizes, n_features = [29111, 83116, 198329, 23380, 466064], 16
    sizes = [int(s * 0.9) for s in sizes]  # 10% of each bank is kept for local validation

    banks = list(range(1, len(sizes) + 1))
    weights = []
    for b in banks:  # each bank's (different) locally trained model
        torch.manual_seed(b)
        weights.append(get_weights(FraudNet(n_features, CONFIG.fl.hidden_sizes)))

    print("STEP 1: key agreement (Diffie-Hellman, 2048-bit)")
    keys = {b: KeyPair() for b in banks}
    public = {b: k.public for b, k in keys.items()}
    for b in banks:
        print(f"   bank_{b} publishes public key {format(public[b], 'x')[:24]}...  (private key never leaves the bank)")
    s12, s21 = keys[1].shared_seed(public[2]), keys[2].shared_seed(public[1])
    print(f"   bank_1 and bank_2 derive the same shared secret without sending it: {s12 == s21} ({s12.hex()[:16]}...)")

    print("\nSTEP 2: each bank masks its update")
    masked = [mask_update(w, n, b, keys[b], public, round_=1) for b, w, n in zip(banks, weights, sizes)]
    real = flatten(weights[0])
    seen = decode(masked[0]) / sizes[0]
    print("   bank_1 first 6 weights (real)       :", np.array2string(real[:6], precision=4))
    print("   what the server receives for bank_1 :", np.array2string(seen[:6], precision=1, max_line_width=200))
    print(f"   correlation real vs received: {np.corrcoef(real, seen)[0, 1]:+.4f}  (~0 = server learns nothing)")

    print("\nSTEP 3: server adds all masked updates, masks cancel")
    agg = unmask_sum(masked, sum(sizes), weights[0])
    ref = weighted_average([(w, n, {}) for w, n in zip(weights, sizes)])
    err = max(float(np.abs(a - r).max()) for a, r in zip(agg, ref))
    print("   secure aggregate (first 6):", np.array2string(flatten(agg)[:6], precision=4))
    print("   plain FedAvg     (first 6):", np.array2string(flatten(ref)[:6], precision=4))
    print(f"   max difference: {err:.2e}  (fixed-point rounding only)")


def main():
    buf = io.StringIO()
    with redirect_stdout(buf):
        demo()
    text = buf.getvalue()
    print(text)
    CONFIG.paths.results.mkdir(parents=True, exist_ok=True)
    (CONFIG.paths.results / "secure_agg_demo.txt").write_text(text)
    print(">> Saved experiments/results/secure_agg_demo.txt")


if __name__ == "__main__":
    main()
