"""Module 4b: secure aggregation with pairwise masking.

Goal: the server learns only the SUM of the banks' updates, never an
individual bank's update. (Simplified from Bonawitz et al., "Practical Secure
Aggregation for Privacy-Preserving Machine Learning", CCS 2017.)

Protocol, per round:
1. Key agreement (once): each bank i has a Diffie-Hellman key pair
   (a_i, g^a_i mod p) and publishes only g^a_i. Any two banks i, j derive the
   same shared secret s_ij = (g^a_j)^a_i = (g^a_i)^a_j without telling anyone.
2. Masking: bank i turns its update into integers (fixed point) and adds, for
   every other bank j, a pseudo-random mask PRG(s_ij, round):
       +mask_ij  if i < j,   -mask_ij  if i > j
   All arithmetic is modulo 2^64, so a masked update looks like random numbers.
3. Aggregation: the server adds all masked updates. Every mask appears once
   with + and once with -, so they cancel exactly and only the sum remains.

Updates are pre-multiplied by the bank's sample count n_i so the server can
compute the FedAvg weighted mean: sum(n_i * w_i) / sum(n_i).

Not covered (documented limitation): banks dropping out mid-round. The full
protocol recovers their masks with Shamir secret sharing.
"""

from __future__ import annotations

import hashlib
import secrets

import numpy as np

# RFC 3526 group 14: 2048-bit MODP prime, generator 2
P = int(
    "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74020BBEA63B139B22514A08798E3404DD"
    "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
    "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3DC2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F"
    "83655D23DCA3AD961C62F356208552BB9ED529077096966D670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B"
    "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9DE2BCBF6955817183995497CEA956AE515D2261898FA0510"
    "15728E5A8AACAA68FFFFFFFFFFFFFFFF", 16)
G = 2
SCALE = 2 ** 24  # fixed-point precision (~6e-8)


# ----------------------------------------------------------------------------- key agreement

class KeyPair:
    def __init__(self):
        self.private = secrets.randbelow(P - 3) + 2
        self.public = pow(G, self.private, P)

    def shared_seed(self, other_public: int) -> bytes:
        return hashlib.sha256(pow(other_public, self.private, P).to_bytes(256, "big")).digest()


# ----------------------------------------------------------------------------- fixed point

def flatten(weights: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([w.ravel() for w in weights]).astype(np.float64)


def unflatten(vec: np.ndarray, like: list[np.ndarray]) -> list[np.ndarray]:
    out, i = [], 0
    for w in like:
        out.append(vec[i:i + w.size].reshape(w.shape).astype(w.dtype))
        i += w.size
    return out


def encode(x: np.ndarray) -> np.ndarray:
    """float -> int64 fixed point -> uint64 (two's complement, wraps mod 2^64)."""
    return np.round(x * SCALE).astype(np.int64).view(np.uint64)


def decode(x: np.ndarray) -> np.ndarray:
    return x.view(np.int64).astype(np.float64) / SCALE


def _prg(seed: bytes, round_: int, size: int) -> np.ndarray:
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed + round_.to_bytes(8, "big")).digest(), "big"))
    return rng.integers(0, 2 ** 64, size=size, dtype=np.uint64, endpoint=False)


# ----------------------------------------------------------------------------- client side

def mask_update(weights: list[np.ndarray], num_examples: int, my_id: int, keypair: KeyPair,
                public_keys: dict[int, int], round_: int) -> np.ndarray:
    """What a bank sends instead of its weights: encode(n_i * w_i) + sum of pairwise masks."""
    masked = encode(flatten(weights) * num_examples)
    for other_id, other_pub in public_keys.items():
        if other_id == my_id:
            continue
        mask = _prg(keypair.shared_seed(other_pub), round_, masked.size)
        masked = masked + mask if my_id < other_id else masked - mask  # uint64 wraps mod 2^64
    return masked


# ----------------------------------------------------------------------------- server side

def unmask_sum(masked_updates: list[np.ndarray], total_examples: int, like: list[np.ndarray]) -> list[np.ndarray]:
    """Sum the masked updates (masks cancel) and divide by total examples -> FedAvg weights."""
    total = np.zeros_like(masked_updates[0])
    for m in masked_updates:
        total = total + m
    return unflatten(decode(total) / total_examples, like)
