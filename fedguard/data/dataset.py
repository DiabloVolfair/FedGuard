"""Read prepared data back (used by bank clients and the server from Phase 2 on)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from fedguard.config import CONFIG

from .loader import LABEL


def _read(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m fedguard.data.prepare")
    df = pd.read_csv(path, dtype=np.float32)
    y = df.pop(LABEL).to_numpy(np.int64)
    return df.to_numpy(np.float32), y


def load_bank(bank_id: int, dataset: str | None = None, scheme: str | None = None,
              with_uploads: bool | None = None):
    """(X, y) for one bank. ``bank_id`` starts at 1.

    Phase 8: labelled data a bank added through its portal ("Train with this data") is
    stored in data/uploads/bank_<id>/contrib/ and joins that bank's training data here,
    so it is used in the next federated round. Set FG_USE_UPLOADS=false to leave it out.
    """
    dataset = dataset or CONFIG.data.dataset
    scheme = scheme or CONFIG.fl.partition
    X, y = _read(CONFIG.paths.data_partitions / dataset / scheme / f"bank_{bank_id}.csv")
    if with_uploads is None:
        with_uploads = os.environ.get("FG_USE_UPLOADS", "true").lower() != "false"
    if with_uploads and dataset == "paysim":
        extra = sorted((CONFIG.paths.data_uploads / f"bank_{bank_id}" / "contrib").glob("upload_*.csv"))
        if extra:
            parts = [_read(p) for p in extra]
            X = np.concatenate([X] + [p[0] for p in parts])
            y = np.concatenate([y] + [p[1] for p in parts])
    return X, y


def load_test(dataset: str | None = None):
    """(X, y) global test set, held by the server only."""
    dataset = dataset or CONFIG.data.dataset
    return _read(CONFIG.paths.data_processed / dataset / "test.csv")


def load_meta(dataset: str | None = None) -> dict:
    dataset = dataset or CONFIG.data.dataset
    return json.loads((CONFIG.paths.data_processed / dataset / "meta.json").read_text())


def num_banks(dataset: str | None = None, scheme: str | None = None) -> int:
    dataset = dataset or CONFIG.data.dataset
    scheme = scheme or CONFIG.fl.partition
    return len(list((CONFIG.paths.data_partitions / dataset / scheme).glob("bank_*.csv")))
