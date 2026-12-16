"""Phase 8c: pause, resume and stop a training run from the dashboard.

The dashboard (API) writes the wanted state to a small file next to the run's logs:

    experiments/results/runs/<run>/control.json     {"state": "paused" | "running" | "stop"}

The server checks it before every round, so a run is paused or stopped *between* rounds
(a round that already started finishes first; nothing is lost). This works the same for the
dashboard's local runs and for the Docker run, because both the API and the fl-server
container see experiments/results/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

STATES = ("running", "paused", "stop")


def control_file(run_dir: Path) -> Path:
    return Path(run_dir) / "control.json"


def get_state(run_dir: Path) -> str:
    try:
        state = json.loads(control_file(run_dir).read_text()).get("state", "running")
    except (OSError, ValueError):
        return "running"
    return state if state in STATES else "running"


def set_state(run_dir: Path, state: str, by: str = "") -> dict:
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}")
    info = {"state": state, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "by": by}
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    control_file(run_dir).write_text(json.dumps(info))
    return info


def checkpoint(run_dir: Path, rnd: int, on_status=None, poll: float = 1.0) -> bool:
    """Call before a round. Waits while paused. Returns False if the run should stop."""
    state = get_state(run_dir)
    if state == "paused":
        print(f"   [server] paused before round {rnd} (resume or stop it from the dashboard)", flush=True)
        if on_status:
            on_status("paused")
        while state == "paused":
            time.sleep(poll)
            state = get_state(run_dir)
        if state == "running":
            print(f"   [server] resumed", flush=True)
            if on_status:
                on_status("running")
    if state == "stop":
        print(f"   [server] stopped from the dashboard before round {rnd}", flush=True)
        return False
    return True
