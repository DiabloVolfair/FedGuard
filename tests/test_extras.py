"""Phase 8c tests: sessions, run control, fp16 updates, live console, drift, SHAP, fairness, alerts."""

import numpy as np
import pandas as pd

from fedguard.client.bank_client import BankClient
from fedguard.config import CONFIG
from fedguard.server import control
from tests.test_bank_portal import env, login, paysim_rows  # noqa: F401  (shared fixture)


# ----------------------------------------------------------------------------- sessions

def test_refresh_tokens(env):  # noqa: F811
    c, _ = env
    r = c.post("/api/auth/login", json={"username": "bank1", "password": "bank123"}).json()
    assert r["token"] and r["refresh_token"] and r["expires_in"] > 0
    # the refresh token is not an access token
    assert c.get("/api/auth/me", headers={"Authorization": f"Bearer {r['refresh_token']}"}).status_code == 401
    r2 = c.post("/api/auth/refresh", json={"refresh_token": r["refresh_token"]}).json()
    assert c.get("/api/auth/me", headers={"Authorization": f"Bearer {r2['token']}"}).json()["bank_id"] == 1
    assert c.post("/api/auth/refresh", json={"refresh_token": r["token"]}).status_code == 401   # access != refresh
    # changing the password ends every session
    h = {"Authorization": f"Bearer {r2['token']}"}
    assert c.post("/api/auth/password", headers=h, json={"old_password": "bank123", "new_password": "newpass1"}).status_code == 200
    assert c.post("/api/auth/refresh", json={"refresh_token": r2["refresh_token"]}).status_code == 401


# ----------------------------------------------------------------------------- run control

def test_pause_resume_stop_checkpoint(tmp_path):
    assert control.get_state(tmp_path) == "running" and control.checkpoint(tmp_path, 1)
    control.set_state(tmp_path, "stop")
    assert not control.checkpoint(tmp_path, 2)
    control.set_state(tmp_path, "paused")
    import threading

    threading.Timer(0.3, lambda: control.set_state(tmp_path, "running")).start()
    seen = []
    assert control.checkpoint(tmp_path, 3, on_status=seen.append, poll=0.05)   # waits, then continues
    assert seen == ["paused", "running"]


def test_control_endpoint(env):  # noqa: F811
    c, _ = env
    admin = login(c, "admin", "admin123")
    rid = c.get("/api/runs", headers=admin).json()[0]["id"]
    assert c.post(f"/api/runs/{rid}/control", headers=admin, json={"action": "pause"}).status_code == 409  # finished
    from api.db import session
    from api.models import Run

    with session() as s:
        s.get(Run, rid).status = "running"
        s.commit()
    r = c.post(f"/api/runs/{rid}/control", headers=admin, json={"action": "pause"}).json()
    assert r["state"] == "paused"
    assert control.get_state(CONFIG.paths.results / "runs" / "r1") == "paused"
    bank = login(c, "bank1", "bank123")
    assert c.post(f"/api/runs/{rid}/control", headers=bank, json={"action": "stop"}).status_code == 403


# ----------------------------------------------------------------------------- fp16 updates

def test_fp16_update_roundtrip():
    rng = np.random.default_rng(0)
    g = [rng.normal(0, 1, (16, 64)).astype(np.float32), rng.normal(0, 1, 64).astype(np.float32)]
    w = [x + rng.normal(0, 0.01, x.shape).astype(np.float32) for x in g]
    out, _, m = BankClient.pack_update(w, g, 10, {}, {"compress": "fp16"})
    assert m["compressed"] == 1 and all(o.dtype == np.float16 for o in out)
    assert m["update_bytes"] == sum(x.nbytes for x in w) // 2
    back = [gg + o.astype(np.float32) for gg, o in zip(g, out)]
    assert max(np.abs(b - x).max() for b, x in zip(back, w)) < 1e-4        # change kept accurately
    full, _, m2 = BankClient.pack_update(w, g, 10, {"secure_agg": 1}, {"compress": "fp16"})
    assert "compressed" not in m2 and full[0].dtype == np.float32         # never with secure aggregation


# ----------------------------------------------------------------------------- live console

def test_live_console_is_per_bank(env, tmp_path):  # noqa: F811
    from types import SimpleNamespace

    from fedguard.client import heartbeat

    c, _ = env
    from api import db as dbmod

    url = str(dbmod.get_engine().url)
    hb = heartbeat.Heartbeat([1, 2], SimpleNamespace(db=SimpleNamespace(logging_enabled=True, url=url)))
    hb.engine = hb._connect()
    heartbeat.log_event(1, "Round 1: training locally on 150 of my transactions")
    heartbeat.log_event(2, "bank two secret line")
    assert hb.beat()
    h1 = login(c, "bank1", "bank123")
    r = c.get("/api/bank/console", headers=h1).json()
    assert [l["message"] for l in r["lines"]] == ["Round 1: training locally on 150 of my transactions"]
    assert c.get(f"/api/bank/console?after_id={r['lines'][-1]['id']}", headers=h1).json()["lines"] == []
    assert c.get("/api/bank/console?bank_id=2", headers=h1).status_code == 403


# ----------------------------------------------------------------------------- drift + SHAP

def _upload(c, h, df, name):
    return c.post(f"/api/bank/uploads?filename={name}", headers=h, content=df.to_csv(index=False).encode()).json()


def test_drift_warning(env):  # noqa: F811
    c, _ = env
    h1 = login(c, "bank1", "bank123")
    normal = _upload(c, h1, paysim_rows(300, seed=1), "normal.csv")
    assert normal["summary"]["drift"]["level"] in ("none", "moderate")
    odd = paysim_rows(300, seed=2)
    for col in ("amount", "oldbalanceOrg", "newbalanceOrig"):
        odd[col] = odd[col] * 1000
    odd["step"] = 3                                  # everything at 3 am on day 1
    d = _upload(c, h1, odd, "odd.csv")["summary"]["drift"]
    assert d["level"] == "high" and d["features"][0]["psi"] > 0.25 and "different" in d["message"]


def test_shap_explanation_adds_up(env):  # noqa: F811
    c, _ = env
    h1 = login(c, "bank1", "bank123")
    u = _upload(c, h1, paysim_rows(300, seed=1), "x.csv")
    row = (u["summary"]["top_flagged"] or [{"row": 1}])[0]["row"]
    e = c.get(f"/api/bank/uploads/{u['id']}/explain?row={row}", headers=h1).json()
    assert abs(e["check"]) < 1e-3                    # base + sum(SHAP) == the transaction's score
    names = {f["feature"] for f in e["features"]}
    assert "type" in names and not any(n.startswith("type_") for n in names)   # one-hot grouped
    assert e["summary"]
    h2 = login(c, "bank2", "bank123")
    assert c.get(f"/api/bank/uploads/{u['id']}/explain?row={row}", headers=h2).status_code == 404


# ----------------------------------------------------------------------------- fairness

def test_fairness_view(env):  # noqa: F811
    c, _ = env
    admin = login(c, "admin", "admin123")
    rid = c.get("/api/runs", headers=admin).json()[0]["id"]
    assert c.get(f"/api/runs/{rid}/fairness", headers=admin).json()["available"] is False
    pd.DataFrame([
        {"model": "centralized", "rows": 400, "f1": 0.97, "precision": 0.9, "recall": 0.9, "pr_auc": 0.98},
        {"model": "bank_1 only", "rows": 150, "f1": 0.6, "precision": 0.5, "recall": 0.7, "pr_auc": 0.7},
        {"model": "bank_2 only", "rows": 250, "f1": 0.92, "precision": 0.9, "recall": 0.9, "pr_auc": 0.97},
    ]).to_csv(CONFIG.paths.results / "baseline_paysim_non_iid.csv", index=False)
    f = c.get(f"/api/runs/{rid}/fairness", headers=admin).json()
    assert f["available"] and f["pooled"]["pr_auc"] == 0.98 and f["biggest_winner"] == 1
    assert {b["bank_id"] for b in f["banks"]} == {1, 2} and f["all_gain"] is False   # 0.95 < 0.97 for bank 2
    mine = c.get("/api/bank/fairness", headers=login(c, "bank1", "bank123")).json()
    assert mine["mine"]["bank_id"] == 1 and "banks" not in mine     # a bank sees only its own line


# ----------------------------------------------------------------------------- alerts + email

def test_notifications_are_scoped(env):  # noqa: F811
    c, _ = env
    assert len(c.get("/api/notifications", headers=login(c, "admin", "admin123")).json()["items"]) == 1
    assert c.get("/api/notifications", headers=login(c, "bank2", "bank123")).json()["items"][0]["bank_id"] == 2
    assert c.get("/api/notifications", headers=login(c, "bank1", "bank123")).json()["items"] == []


def test_email_alert(monkeypatch):
    from api import notify

    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=None):
            sent.append(("connect", host, port))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def starttls(self):
            pass

        def login(self, user, pw):
            sent.append(("login", user))

        def send_message(self, msg):
            sent.append(("send", msg["To"], msg["Subject"]))

    monkeypatch.setattr(notify.smtplib, "SMTP", FakeSMTP)
    monkeypatch.delenv("FG_SMTP_HOST", raising=False)
    assert notify.send("x", "y") is False                       # off by default
    monkeypatch.setenv("FG_SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("FG_SMTP_USER", "me@example.com")
    monkeypatch.setenv("FG_ALERT_EMAIL_TO", "me@example.com")
    assert notify.send("possible attack from bank_2", "details", wait=True)
    assert ("send", "me@example.com", "[FedGuard] possible attack from bank_2") in sent
