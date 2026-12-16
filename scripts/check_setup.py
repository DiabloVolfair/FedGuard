"""Phase 0 setup check: verifies Python, libraries, a tiny DP training step,
config loading and datasets. Run with:  python scripts/check_setup.py
"""

from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")  # hide library warnings (e.g. Opacus secure RNG notice)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OK, WARN, FAIL = "\033[92m[ OK ]\033[0m", "\033[93m[WARN]\033[0m", "\033[91m[FAIL]\033[0m"
failures = 0


def report(status: str, msg: str) -> None:
    global failures
    if status == FAIL:
        failures += 1
    print(f"{status} {msg}")


# 1. Python version
v = sys.version_info
report(OK if (3, 10) <= (v.major, v.minor) <= (3, 12) else FAIL, f"Python {v.major}.{v.minor}.{v.micro}")

# 2. Libraries
LIBS = [
    ("torch", "PyTorch"), ("flwr", "Flower"), ("opacus", "Opacus"),
    ("sklearn", "Scikit-learn"), ("imblearn", "imbalanced-learn"),
    ("pandas", "Pandas"), ("numpy", "NumPy"), ("matplotlib", "Matplotlib"),
    ("fastapi", "FastAPI"), ("sqlalchemy", "SQLAlchemy"), ("psycopg2", "psycopg2"),
    ("dotenv", "python-dotenv"),
]
for module, name in LIBS:
    try:
        m = importlib.import_module(module)
        report(OK, f"{name:<17} {getattr(m, '__version__', '')}")
    except Exception as exc:  # noqa: BLE001
        report(FAIL, f"{name:<17} not importable ({exc.__class__.__name__}: {exc})")

# 3. Compute device
try:
    import torch

    dev = "cuda (" + torch.cuda.get_device_name(0) + ")" if torch.cuda.is_available() else "cpu"
    report(OK, f"Torch device: {dev}")
except Exception:  # noqa: BLE001
    pass

# 4. Tiny differentially-private training step (proves PyTorch + Opacus work together)
try:
    import torch
    from opacus import PrivacyEngine
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(0)
    X, y = torch.randn(256, 10), torch.randint(0, 2, (256, 1)).float()
    model = nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loader = DataLoader(TensorDataset(X, y), batch_size=32)
    engine = PrivacyEngine()
    model, opt, loader = engine.make_private(
        module=model, optimizer=opt, data_loader=loader, noise_multiplier=1.0, max_grad_norm=1.0
    )
    loss_fn = nn.BCEWithLogitsLoss()
    for xb, yb in loader:
        opt.zero_grad()
        loss_fn(model(xb), yb).backward()
        opt.step()
    eps = engine.get_epsilon(delta=1e-5)
    report(OK, f"Opacus DP training step works (epsilon after 1 epoch = {eps:.2f})")
except Exception as exc:  # noqa: BLE001
    report(FAIL, f"Opacus DP training step failed: {exc}")

# 5. Flower core objects
try:
    from flwr.common import ndarrays_to_parameters
    from flwr.server.strategy import FedAvg, FedProx

    import numpy as np

    ndarrays_to_parameters([np.zeros(3)])
    FedAvg(), FedProx(proximal_mu=0.01)
    report(OK, "Flower strategies FedAvg / FedProx available")
except Exception as exc:  # noqa: BLE001
    report(FAIL, f"Flower check failed: {exc}")

# 6. Project config
try:
    from fedguard.config import CONFIG

    report(OK, f"Config loaded: {CONFIG.fl.num_banks} banks, {CONFIG.fl.num_rounds} rounds, "
               f"strategy={CONFIG.fl.strategy}, partition={CONFIG.fl.partition}")
    paths = CONFIG.paths
except Exception as exc:  # noqa: BLE001
    report(FAIL, f"Config failed to load: {exc}")
    paths = None

# 7. Datasets (warnings only; download with scripts/download_data.sh)
if paths is not None:
    datasets = {
        "PaySim (primary)": paths.data_raw / "paysim",
        "Kaggle Credit Card": paths.data_raw / "creditcard",
        "IEEE-CIS (optional)": paths.data_raw / "ieee",
    }
    for name, folder in datasets.items():
        csvs = list(folder.glob("*.csv")) if folder.exists() else []
        if csvs:
            size = sum(f.stat().st_size for f in csvs) / 1e6
            report(OK, f"{name}: {len(csvs)} CSV file(s), {size:.0f} MB")
        else:
            report(WARN, f"{name}: not downloaded yet ({folder.relative_to(paths.root)})")

print()
if failures:
    print(f"\033[91m{failures} check(s) failed.\033[0m See README > Troubleshooting.")
    sys.exit(1)
print("\033[92mSetup looks good.\033[0m Next: download datasets if any WARN above, then Phase 1.")
