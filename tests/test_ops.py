"""Phase 8b tests: model versions + checksum + rollback, heartbeat, communication cost, CSV/PDF exports."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sqlalchemy import create_engine, inspect, text

from api import db as dbmod
from fedguard.client import heartbeat
from fedguard.server import versions
from tests.test_bank_portal import env, login  # noqa: F401  (shared fixture)


def test_checksum_and_version_roundtrip(tmp_path):
    w = [np.ones((3, 2), np.float32), np.arange(4, dtype=np.float32)]
    rel, sha = versions.save_version(tmp_path / "runs" / "r9", 2, w)
    assert rel == "runs/r9/versions/round_002.pt" and len(sha) == 64
    assert versions.weights_sha256(versions.load_weights(tmp_path / rel)) == sha
    w2 = [w[0], w[1] + 1e-3]
    assert versions.weights_sha256(w2) != sha                 # any change gives a new checksum
    assert versions.weights_nbytes(w) == (6 + 4) * 4

    info = versions.set_active(tmp_path, "r9", 2, rel, sha, by="admin")
    assert versions.get_active(tmp_path)["sha256"] == sha and info["set_by"] == "admin"
    torch.save([torch.as_tensor(x) for x in w2], tmp_path / rel)  # tamper with the file
    with pytest.raises(ValueError, match="Checksum mismatch"):
        versions.set_active(tmp_path, "r9", 2, rel, sha)
    versions.clear_active(tmp_path)
    assert versions.get_active(tmp_path) is None


def test_migration_adds_new_columns(tmp_path):
    url = f"sqlite:///{tmp_path / 'old.db'}"
    eng = create_engine(url)
    with eng.begin() as c:  # a Phase 6/8 database without the Phase 8b columns
        c.execute(text("CREATE TABLE client_metrics (id INTEGER PRIMARY KEY, run_id INTEGER, round INTEGER, "
                       "bank_id INTEGER)"))
    dbmod.init_db(url)
    cols = {c["name"] for c in inspect(create_engine(url)).get_columns("client_metrics")}
    assert {"update_bytes", "train_seconds", "model_verified"} <= cols
    assert "bank_heartbeats" in inspect(create_engine(url)).get_table_names()


def test_heartbeat_upsert(tmp_path):
    url = f"sqlite:///{tmp_path / 'hb.db'}"
    dbmod.init_db(url)
    cfg = SimpleNamespace(db=SimpleNamespace(logging_enabled=True, url=url))
    hb = heartbeat.Heartbeat([7], cfg)
    hb.engine = hb._connect()
    heartbeat.set_status(7, "training", 3)
    assert hb.beat() and hb.beat()                            # second beat updates, no duplicate row
    with create_engine(url).connect() as c:
        rows = c.execute(text("SELECT bank_id, status, round, ram_mb FROM bank_heartbeats")).all()
    assert len(rows) == 1 and rows[0][1] == "training" and rows[0][2] == 3 and rows[0][3] > 0
    hb.stop()
    with create_engine(url).connect() as c:
        assert c.execute(text("SELECT status FROM bank_heartbeats")).scalar() == "finished"


def _add_versions(tmp_path):
    """Give run r1 (from the shared fixture) two saved model versions + cost metrics."""
    from api.models import ClientMetric, RoundMetric
    from api.db import session

    results = tmp_path / "results"
    with session() as db:
        for r in db.query(RoundMetric).all():
            w = [np.full((2, 2), r.round, np.float32)]
            rel, sha = versions.save_version(results / "runs" / "r1", r.round, w)
            r.model_path, r.model_sha256, r.bytes_up, r.bytes_down, r.round_seconds = rel, sha, 900, 400, 1.5
        for c in db.query(ClientMetric).all():
            c.update_bytes, c.train_seconds, c.model_verified = 450, 0.7, True
        db.commit()


def test_ops_routes(env, tmp_path):  # noqa: F811
    c, _ = env
    _add_versions(tmp_path)
    bank = login(c, "bank1", "bank123")
    assert c.get("/api/banks/status", headers=bank).status_code == 403      # admin only
    admin = login(c, "admin", "admin123")
    rid = c.get("/api/runs", headers=admin).json()[0]["id"]

    vs = c.get(f"/api/runs/{rid}/versions", headers=admin).json()
    assert vs and vs[0]["file_exists"] and not vs[0]["active"]
    assert c.get("/api/models/active", headers=admin).json()["mode"] == "latest"
    a = c.post("/api/models/active", headers=admin, json={"run_id": rid, "round": vs[0]["round"]}).json()
    assert a["mode"] == "pinned" and a["sha256"] == vs[0]["sha256"] and a["set_by"] == "admin"
    assert c.get(f"/api/runs/{rid}/versions", headers=admin).json()[0]["active"]
    assert c.post("/api/models/active", headers=admin, json={"run_id": rid, "round": 99}).status_code == 404
    assert c.delete("/api/models/active", headers=admin).json()["mode"] == "latest"

    cost = c.get(f"/api/runs/{rid}/cost", headers=admin).json()
    assert cost["total_bytes_up"] == 900 and cost["raw_rows_sent"] == 0
    assert cost["banks"][0]["verified"] == 1

    st = c.get("/api/banks/status", headers=admin).json()
    assert st and all(not b["online"] for b in st)          # no bank running

    for table in ("rounds", "clients", "alerts"):
        r = c.get(f"/api/runs/{rid}/export/{table}.csv", headers=admin)
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv") and "round" in r.text
    assert c.get(f"/api/runs/{rid}/export/secrets.csv", headers=admin).status_code == 404
    pdf = c.get(f"/api/runs/{rid}/report.pdf", headers=admin)
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF" and len(pdf.content) > 5000


def test_bank_uses_rolled_back_model(env, tmp_path):  # noqa: F811
    """After a rollback the bank portal scans with the pinned model."""
    from api import predictor

    c, _ = env
    run_dir = tmp_path / "results" / "runs" / "r1"
    w = [t.numpy() for t in torch.load(run_dir / "global_model.pt", weights_only=True)]
    rel, sha = versions.save_version(run_dir, 0, w)
    versions.set_active(tmp_path / "results", "r1", 0, rel, sha)
    label, model, scaler = predictor.current_model()
    assert "round 0" in label
    assert json.loads((tmp_path / "results" / "active_model.json").read_text())["round"] == 0
