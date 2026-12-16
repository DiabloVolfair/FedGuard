"""Run ONE bank as its own process and connect it to the federated server over the network.

This is what each bank container runs in Phase 7 (docker-compose.yml). The bank
loads only its own partition file, trains locally when the server asks, and sends
back model weights. Its raw transactions never leave the process / container.

Settings (environment variables, normally set by docker-compose.yml):
    FG_BANK_ID           which bank this is (1..N)              required
    FG_SERVER_ADDRESS    where the FL server listens            default fl-server:8080
    FG_DATASET, FG_PARTITION, FG_DP_*, FG_SECURE_AGG_ENABLED, FG_MALICIOUS_BANKS, FG_ATTACK_TYPE
                         same meaning as in .env

Usage outside Docker (server first, in another terminal):
    python -m fedguard.server.server_app --engine grpc
    FG_BANK_ID=1 FG_SERVER_ADDRESS=127.0.0.1:8080 python -m fedguard.client.run_bank
"""

from __future__ import annotations

import logging
import os
import socket
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")

from flwr.client import start_client  # noqa: E402

from fedguard.config import Config  # noqa: E402
from fedguard.data.dataset import load_bank  # noqa: E402
from fedguard.utils import get_device  # noqa: E402


class _HideDeprecation(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return "DEPRECATED FEATURE" not in msg and "deprecated feature" not in msg


logging.getLogger("flwr").addFilter(_HideDeprecation())


def build_client(bank_id: int, cfg: Config):
    X, y = load_bank(bank_id, cfg.data.dataset, cfg.fl.partition)
    print(f"[bank {bank_id}] loaded {len(y):,} transactions ({int(y.sum())} fraud) from my own file only",
          flush=True)
    if bank_id in cfg.defense.malicious_ids:
        from fedguard.client.attacks import MaliciousBankClient

        print(f"[bank {bank_id}] simulating a MALICIOUS bank: attack '{cfg.defense.attack_type}'", flush=True)
        return MaliciousBankClient(bank_id, X, y, cfg, cfg.defense.attack_type, device=get_device())
    from fedguard.client.bank_client import BankClient

    return BankClient(bank_id, X, y, cfg, device=get_device())


def wait_for_server(address: str, timeout: float) -> None:
    """Containers start in any order: wait until the server's port accepts connections."""
    host, port = address.rsplit(":", 1)
    host = host.strip("[]")
    deadline = time.time() + timeout
    while True:
        try:
            with socket.create_connection((host, int(port)), timeout=3):
                return
        except OSError:
            if time.time() > deadline:
                raise SystemExit(f"Server {address} not reachable after {timeout:.0f}s. Is fl-server running?")
            time.sleep(2)


def main() -> None:
    if "FG_BANK_ID" not in os.environ:
        raise SystemExit("Set FG_BANK_ID (1..N) to say which bank this process is.")
    bank_id = int(os.environ["FG_BANK_ID"])
    address = os.environ.get("FG_SERVER_ADDRESS", "fl-server:8080")
    from fedguard.client.bank_settings import apply_bank_settings

    cfg, note = apply_bank_settings(bank_id, Config())
    if note:
        print(f"[bank {bank_id}] {note}", flush=True)
    client = build_client(bank_id, cfg)
    privacy = []
    if cfg.privacy.dp_enabled:
        privacy.append(f"DP target epsilon {cfg.privacy.target_epsilon}")
    if cfg.privacy.secure_agg_enabled:
        privacy.append("secure aggregation")
    print(f"[bank {bank_id}] connecting to server at {address}"
          + (f" ({', '.join(privacy)})" if privacy else ""), flush=True)
    from fedguard.client.heartbeat import Heartbeat

    hb = Heartbeat([bank_id], cfg)  # Phase 8b: online status + CPU/RAM/GPU for the admin dashboard
    hb.start()
    try:
        wait_for_server(address, float(os.environ.get("FG_CONNECT_TIMEOUT", 600)))
        ca = os.environ.get("FG_TLS_CA", "")  # Phase 9: CA certificate that signed the server's
        if ca:
            from pathlib import Path

            print(f"[bank {bank_id}] using TLS (server certificate checked against {ca})", flush=True)
            start_client(server_address=address, client=client.to_client(),
                         root_certificates=Path(ca).read_bytes())
        else:
            start_client(server_address=address, client=client.to_client(), insecure=True)
    finally:
        hb.stop()
    print(f"[bank {bank_id}] training finished, disconnected.", flush=True)


if __name__ == "__main__":
    main()
