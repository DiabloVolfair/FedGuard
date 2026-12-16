"""Phase 7: networked (Docker) mode pieces that can be tested without Docker."""

import socket
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fedguard.client.run_bank import wait_for_server
from fedguard.server.strategies import FedGuardStrategy

ROOT = Path(__file__).resolve().parent.parent


def test_wait_for_server_ok_and_timeout():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    port = srv.getsockname()[1]
    wait_for_server(f"127.0.0.1:{port}", timeout=5)  # returns at once
    srv.close()
    with pytest.raises(SystemExit):
        wait_for_server(f"127.0.0.1:{port}", timeout=0)


class _Proxy:
    def __init__(self, bank_id):
        self.bank_id = bank_id

    def get_properties(self, ins, timeout, group_id):
        return SimpleNamespace(properties={"bank_id": self.bank_id, "public_key": f"ab{self.bank_id}"})


class _Manager:
    def __init__(self, n):
        self.clients = {str(i): _Proxy(i) for i in range(1, n + 1)}

    def wait_for(self, n, timeout=None):
        return True

    def all(self):
        return self.clients

    def num_available(self):
        return len(self.clients)

    def sample(self, num_clients, min_num_clients=None, criterion=None):
        return list(self.clients.values())[:num_clients]


def test_secure_agg_keys_collected_over_network():
    w = [np.zeros((2, 2), np.float32)]
    s = FedGuardStrategy("fedavg", w, 1, 0.01, secure_agg=True, fraction_fit=1.0,
                         min_fit_clients=3, min_available_clients=3)
    from flwr.common import ndarrays_to_parameters

    ins = s.configure_fit(1, ndarrays_to_parameters(w), _Manager(3))
    assert s.public_keys == {1: "ab1", 2: "ab2", 3: "ab3"}
    assert len(ins) == 3 and "sa_public_keys" in ins[0][1].config


def test_compose_gives_each_bank_only_its_own_file():
    text = (ROOT / "docker-compose.yml").read_text()
    for b in range(1, 6):
        block = text.split(f"  bank-{b}:")[1].split("\n  bank-")[0]
        mounts = [l.split("#")[0] for l in block.splitlines() if l.strip().startswith("- ./data")]
        parts = [m for m in mounts if "partitions" in m]
        uploads = [m for m in mounts if "uploads" in m]
        assert len(parts) == 1 and f"bank_{b}.csv" in parts[0]          # only its own training file
        assert len(uploads) == 1 and f"uploads/bank_{b}:" in uploads[0]  # only its own portal uploads
        assert len(mounts) == 2
