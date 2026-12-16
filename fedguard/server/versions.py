"""Phase 8b: global model versions.

After every round the new global model is saved as a version file with a SHA-256
checksum of its weights:

    experiments/results/runs/<run>/versions/round_000.pt   (initial model)
    experiments/results/runs/<run>/versions/round_001.pt   ...

* The checksum is sent to the banks with the model, and each bank recomputes it on what
  it received, so a bank can prove it trained on the exact model the server published.
* The admin can make any saved version the *active* model (rollback, e.g. after a poisoned
  round). The active model is used by Predict / the bank portal scans, and a new training run
  can start from it (FG_START_FROM_ACTIVE=true). It is stored in
  experiments/results/active_model.json.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch


def weights_sha256(weights) -> str:
    """Checksum of a list of weight arrays (shape + float32 values, in order)."""
    h = hashlib.sha256()
    for w in weights:
        a = np.ascontiguousarray(np.asarray(w, dtype=np.float32))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def weights_nbytes(weights) -> int:
    return int(sum(np.asarray(w).nbytes for w in weights))


def version_path(run_dir: Path, rnd: int) -> Path:
    return Path(run_dir) / "versions" / f"round_{rnd:03d}.pt"


def save_version(run_dir: Path, rnd: int, weights) -> tuple[str, str]:
    """Save one global model version. Returns (relative path, sha256)."""
    p = version_path(run_dir, rnd)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save([torch.as_tensor(np.asarray(w)) for w in weights], p)
    return f"runs/{Path(run_dir).name}/versions/{p.name}", weights_sha256(weights)


def load_weights(path: Path) -> list[np.ndarray]:
    return [t.numpy() for t in torch.load(path, weights_only=True)]


# ----------------------------------------------------------------------------- active model (rollback)

def active_file(results: Path) -> Path:
    return Path(results) / "active_model.json"


def get_active(results: Path) -> dict | None:
    f = active_file(results)
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def set_active(results: Path, run: str, rnd: int, rel_path: str, sha256: str, by: str = "") -> dict:
    """Make a saved version the active model, after checking its file is intact."""
    path = Path(results) / rel_path
    if not path.exists():
        raise FileNotFoundError(f"Model file {rel_path} is missing.")
    actual = weights_sha256(load_weights(path))
    if sha256 and actual != sha256:
        raise ValueError(f"Checksum mismatch for {rel_path}: the file was changed after it was saved "
                         f"(expected {sha256[:12]}..., found {actual[:12]}...).")
    info = {"run": run, "round": rnd, "path": rel_path, "sha256": actual,
            "set_at": time.strftime("%Y-%m-%d %H:%M:%S"), "set_by": by}
    active_file(results).write_text(json.dumps(info, indent=2))
    return info


def clear_active(results: Path) -> None:
    f = active_file(results)
    if f.exists():
        f.unlink()
