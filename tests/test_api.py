"""Phase 6 tests: database recorder and API endpoints (SQLite in a temp folder), as the server admin."""

import pytest
from fastapi.testclient import TestClient

from api import db as dbmod
from api.recorder import DBRecorder


@pytest.fixture
def client(tmp_path):
    url = f"sqlite:///{tmp_path / 'test.db'}"
    dbmod.get_engine(url)
    rec = DBRecorder(url)
    rec.start_run({"run": "r1", "strategy": "fedavg", "dataset": "paysim", "partition": "non_iid",
                   "num_banks": 2, "rounds": 1, "attack": "scaling", "malicious_banks": [2],
                   "defense": "fedguard", "started_at": "2026-11-29 10:00:00"})
    rec.add_round({"round": 0, "f1": 0.1, "loss": 0.7})
    rec.add_clients([
        {"round": 1, "bank_id": 1, "num_examples": 100, "train_loss": 0.2, "update_norm": 1.0,
         "norm_ratio": 1.0, "cosine": 0.9, "flagged": 0, "included": 1, "trust": 1.0},
        {"round": 1, "bank_id": 2, "num_examples": 1000, "train_loss": 0.9, "update_norm": 9.0,
         "norm_ratio": 9.0, "cosine": -0.3, "flagged": 1, "included": 0, "trust": 0.5},
    ])
    rec.add_round({"round": 1, "f1": 0.95, "loss": 0.1, "flagged": "2", "excluded": "2"})
    rec.finish({"final": {"f1": 0.95, "pr_auc": 0.97}, "duration_s": 3.0})
    from api.main import app

    with TestClient(app) as c:
        token = c.post("/api/auth/login", json={"username": "admin", "password": "admin123"}).json()["token"]
        c.headers["Authorization"] = f"Bearer {token}"
        yield c


def test_runs_rounds_clients_alerts(client):
    runs = client.get("/api/runs").json()
    assert len(runs) == 1 and runs[0]["status"] == "finished" and runs[0]["final_f1"] == 0.95
    rid = runs[0]["id"]
    assert [r["round"] for r in client.get(f"/api/runs/{rid}/rounds").json()] == [0, 1]
    clients = client.get(f"/api/runs/{rid}/clients").json()
    assert clients[1]["flagged"] is True and clients[1]["included"] is False
    alerts = client.get(f"/api/runs/{rid}/alerts").json()
    assert len(alerts) == 1 and alerts[0]["bank_id"] == 2 and "flagged" in alerts[0]["message"]


def test_overview_and_health(client):
    assert client.get("/api/health").json()["database"] == "ok"
    ov = client.get("/api/overview").json()
    assert ov["runs_total"] == 1 and ov["alerts_total"] == 1 and ov["latest"]["name"] == "r1"


def test_start_run_rejects_secure_agg_with_defence(client):
    r = client.post("/api/runs", json={"secure_agg": True, "defense": "fedguard"})
    assert r.status_code == 400


def test_delete_run(client):
    rid = client.get("/api/runs").json()[0]["id"]
    assert client.delete(f"/api/runs/{rid}").status_code == 200
    assert client.get("/api/runs").json() == []
