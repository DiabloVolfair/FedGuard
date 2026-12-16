"""Starts a federated training run in the background from the dashboard.

The run is a normal `python -m fedguard.server.server_app` process with the
chosen settings passed as environment variables; it writes its rounds to the
database as it trains, which is what the dashboard shows live.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

from fedguard.config import CONFIG

_active: dict = {}


def active() -> dict:
    p = _active.get("process")
    if p is None:
        return {"running": False}
    code = p.poll()
    log = _active["log"]
    tail = log.read_text()[-3000:] if log.exists() else ""
    return {"running": code is None, "name": _active["name"], "exit_code": code, "log_tail": tail}


def start(req) -> dict:
    if active().get("running"):
        raise RuntimeError(f"Run '{_active['name']}' is still training. Wait for it to finish.")
    name = req.name or f"dash_{req.strategy}_{req.dataset}_{req.partition}_{time.strftime('%Y%m%d_%H%M%S')}"
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "FG_DB_LOGGING": "true",
        "FG_DP_ENABLED": str(req.dp_enabled).lower(),
        "FG_DP_TARGET_EPSILON": str(req.target_epsilon),
        "FG_SECURE_AGG_ENABLED": str(req.secure_agg).lower(),
        "FG_ATTACK_TYPE": req.attack,
        "FG_MALICIOUS_BANKS": req.malicious_banks if req.attack != "none" else "",
        "FG_DEFENSE": req.defense,
        "FG_START_FROM_ACTIVE": str(getattr(req, "start_from_active", False)).lower(),
    }
    runs_dir = CONFIG.paths.results / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    log = runs_dir / f"{name}.log"
    cmd = [sys.executable, "-m", "fedguard.server.server_app", "--strategy", req.strategy,
           "--dataset", req.dataset, "--scheme", req.partition, "--rounds", str(req.rounds), "--name", name]
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, cwd=CONFIG.paths.root, env=env, stdout=f, stderr=subprocess.STDOUT)
    _active.update(process=proc, name=name, log=log)
    return {"name": name, "started": True}
