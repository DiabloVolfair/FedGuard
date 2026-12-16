"""Phase 8 tests: logins, access control, bank portal pages, upload -> scan -> local training."""

import json

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from api import auth
from api import db as dbmod
from api.recorder import DBRecorder
from fedguard.config import CONFIG
from fedguard.data.preprocess import Scaler, build_features
from fedguard.models import FraudNet


def paysim_rows(n, fraud_every=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        fraud = i % fraud_every == 0
        amount = float(rng.uniform(1e4, 5e5) if fraud else rng.uniform(10, 5e3))
        old = amount if fraud else float(rng.uniform(amount, amount + 1e4))
        rows.append({"step": int(rng.integers(1, 700)), "type": "TRANSFER" if fraud else "PAYMENT",
                     "amount": amount, "oldbalanceOrg": old, "newbalanceOrig": 0.0 if fraud else old - amount,
                     "oldbalanceDest": 0.0, "newbalanceDest": 0.0 if fraud else 0.0, "isFraud": int(fraud),
                     "nameOrig": f"C{i}", "nameDest": f"M{i}"})
    return pd.DataFrame(rows)


@pytest.fixture
def env(tmp_path):
    paths = CONFIG.paths
    for name in ("data_processed", "data_partitions", "data_uploads", "results"):
        object.__setattr__(paths, name, tmp_path / name)  # Paths is frozen; point it at a temp folder
    # federated scaler + two bank training files + one trained global model
    raw = paysim_rows(400)
    f = build_features("paysim", raw.drop(columns=["nameOrig", "nameDest"]).rename(columns={"isFraud": "is_fraud"}))
    feats = [c for c in f.columns if c != "is_fraud"]
    sc = Scaler().fit(f[feats].to_numpy(np.float32), feats)
    (tmp_path / "data_processed" / "paysim").mkdir(parents=True)
    sc.save(tmp_path / "data_processed" / "paysim" / "scaler.json")
    part = tmp_path / "data_partitions" / "paysim" / "non_iid"
    part.mkdir(parents=True)
    scaled = pd.DataFrame(sc.transform(f[feats].to_numpy(np.float32)), columns=feats)
    scaled["is_fraud"] = f["is_fraud"].values
    scaled.iloc[:150].to_csv(part / "bank_1.csv", index=False)
    scaled.iloc[150:].to_csv(part / "bank_2.csv", index=False)
    run = tmp_path / "results" / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"run": "r1", "dataset": "paysim"}, indent=1))
    torch.manual_seed(0)
    torch.save([p.detach() for p in FraudNet(len(feats), (8, 4)).state_dict().values()], run / "global_model.pt")
    from api import predictor

    predictor._load.cache_clear()

    url = f"sqlite:///{tmp_path / 'test.db'}"
    dbmod.get_engine(url)
    rec = DBRecorder(url)
    rec.start_run({"run": "r1", "strategy": "fedavg", "dataset": "paysim", "partition": "non_iid",
                   "num_banks": 2, "rounds": 1, "attack": "scaling", "malicious_banks": [2],
                   "defense": "fedguard", "started_at": "2026-12-03 10:00:00"})
    rec.add_clients([
        {"round": 1, "bank_id": 1, "num_examples": 150, "train_loss": 0.2, "update_norm": 1.0,
         "norm_ratio": 1.0, "cosine": 0.9, "flagged": 0, "included": 1, "trust": 1.0},
        {"round": 1, "bank_id": 2, "num_examples": 250, "train_loss": 0.9, "update_norm": 9.0,
         "norm_ratio": 9.0, "cosine": -0.3, "flagged": 1, "included": 0, "trust": 0.5},
    ])
    rec.add_round({"round": 1, "f1": 0.9, "loss": 0.1, "flagged": "2", "excluded": "2"})
    rec.finish({"final": {"f1": 0.9, "pr_auc": 0.95}, "duration_s": 1.0})
    from api.main import app

    with TestClient(app) as c:
        yield c, raw
    object.__setattr__(paths, "data_processed", CONFIG.paths.root / "data" / "processed")
    object.__setattr__(paths, "data_partitions", CONFIG.paths.root / "data" / "partitions")
    object.__setattr__(paths, "data_uploads", CONFIG.paths.root / "data" / "uploads")
    object.__setattr__(paths, "results", CONFIG.paths.root / "experiments" / "results")
    predictor._load.cache_clear()


def login(c, user, pw):
    r = c.post("/api/auth/login", json={"username": user, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_password_hash_and_token():
    h = auth.hash_password("secret1")
    assert auth.verify_password("secret1", h) and not auth.verify_password("wrong", h)
    t = auth.create_token({"sub": "1"})
    assert auth.decode_token(t)["sub"] == "1"
    with pytest.raises(Exception):
        auth.decode_token(t[:-3] + "abc")


def test_login_and_access_rules(env):
    c, _ = env
    assert c.post("/api/auth/login", json={"username": "bank1", "password": "nope"}).status_code == 401
    assert c.get("/api/runs").status_code == 401                         # not logged in
    bank1 = login(c, "bank1", "bank123")
    assert c.get("/api/auth/me", headers=bank1).json()["bank_id"] == 1
    assert c.get("/api/runs", headers=bank1).status_code == 403          # admin-only pages
    assert c.get("/api/overview", headers=bank1).status_code == 403
    assert c.get("/api/bank/data?bank_id=2", headers=bank1).status_code == 403  # another bank
    admin = login(c, "admin", "admin123")
    assert c.get("/api/runs", headers=admin).status_code == 200
    assert c.get("/api/bank/data?bank_id=2", headers=admin).json()["bank_id"] == 2


def test_bank_pages(env):
    c, _ = env
    h2 = login(c, "bank2", "bank123")
    d = c.get("/api/bank/data", headers=h2).json()
    assert d["available"] and d["rows"] == 250 and d["federation"]["rows"] == 400 and d["checks"]
    tr = c.get("/api/bank/training", headers=h2).json()
    assert tr["run"]["name"] == "r1" and tr["rounds"][0]["flagged"] is True
    sec = c.get("/api/bank/security", headers=h2).json()
    assert sec["times_flagged"] == 1 and sec["alerts"] and sec["possible_causes"]
    h1 = login(c, "bank1", "bank123")
    assert c.get("/api/bank/security", headers=h1).json()["alerts"] == []   # bank 1 sees none of bank 2's
    p = c.put("/api/bank/privacy", headers=h1, json={"dp_mode": "on", "target_epsilon": 3}).json()
    assert p["dp_mode"] == "on" and p["target_epsilon"] == 3
    assert any("Joined run" in e["message"] for e in c.get("/api/bank/logs", headers=h1).json())


def test_upload_scan_train(env):
    c, _ = env
    h1 = login(c, "bank1", "bank123")
    bad = c.post("/api/bank/uploads?filename=bad.csv", headers=h1, content=b"a,b\n1,2\n").json()
    assert bad["status"] == "invalid" and "Missing required column" in bad["validation"]["errors"][0]

    csv = paysim_rows(300, seed=1).to_csv(index=False).encode()
    u = c.post("/api/bank/uploads?filename=my%20batch.csv", headers=h1, content=csv).json()
    assert u["status"] == "scanned" and u["rows"] == 300 and u["has_labels"]
    s = u["summary"]
    assert {"by_type", "by_amount", "by_hour", "tips", "labels", "top_flagged"} <= set(s)
    assert s["tips"]

    h2 = login(c, "bank2", "bank123")
    assert c.get(f"/api/bank/uploads/{u['id']}", headers=h2).status_code == 404   # not bank 2's
    t = c.post(f"/api/bank/uploads/{u['id']}/train", headers=h1).json()
    assert t["status"] == "trained" and "after" in t["training"]
    contrib = CONFIG.paths.data_uploads / "bank_1" / "contrib" / f"upload_{u['id']}.csv"
    assert contrib.exists()
    from fedguard.data.dataset import load_bank

    X, y = load_bank(1, "paysim", "non_iid")
    assert len(y) == 150 + 300                      # joins bank 1's next federated round
    assert c.delete(f"/api/bank/uploads/{u['id']}", headers=h1).status_code == 200
    assert not contrib.exists()
