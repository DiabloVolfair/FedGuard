"""Client side of the Flower simulation: turns a partition id into a BankClient.

Kept in its own module (not in server_app.py) so Ray worker processes can
import it when server_app.py is run as a script.
"""

from __future__ import annotations

import os
from functools import lru_cache

from flwr.common import Context

from fedguard.config import CONFIG, Config
from fedguard.data.dataset import load_bank
from fedguard.utils import get_device


@lru_cache(maxsize=None)
def _cached_client(bank_id: int, dataset: str, scheme: str):
    """One BankClient per bank per worker process (data loaded once, same val split every round)."""
    from fedguard.client.bank_client import BankClient

    X, y = load_bank(bank_id, dataset, scheme)
    cfg = Config()
    if bank_id in cfg.defense.malicious_ids:
        from fedguard.client.attacks import MaliciousBankClient

        return MaliciousBankClient(bank_id, X, y, cfg, cfg.defense.attack_type, device=get_device())
    return BankClient(bank_id, X, y, cfg, device=get_device())


def client_fn(context: Context):
    bank_id = int(context.node_config["partition-id"]) + 1
    dataset = os.environ.get("FG_DATASET", CONFIG.data.dataset)
    scheme = os.environ.get("FG_PARTITION", CONFIG.fl.partition)
    return _cached_client(bank_id, dataset, scheme).to_client()
