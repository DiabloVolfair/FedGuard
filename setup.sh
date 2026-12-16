#!/usr/bin/env bash
# One-time setup for FedGuard: creates .venv, installs PyTorch + dependencies,
# creates .env, and runs the setup check.
#
# Usage:  bash setup.sh            (auto-detects GPU)
#         bash setup.sh --cpu      (force CPU-only PyTorch, smaller download)
set -euo pipefail
cd "$(dirname "$0")"

# Pick a supported Python (3.10-3.12): $PYTHON if set, else python3.12 / 3.11 / 3.10,
# else one installed by uv (`uv python install 3.11`), else python3.
if [ -z "${PYTHON:-}" ]; then
  for c in python3.12 python3.11 python3.10; do
    if command -v "$c" >/dev/null 2>&1; then PYTHON=$c; break; fi
  done
fi
if [ -z "${PYTHON:-}" ] && command -v uv >/dev/null 2>&1; then
  PYTHON=$(uv python find 3.11 2>/dev/null || uv python find 3.12 2>/dev/null || true)
fi
PY=${PYTHON:-python3}
echo ">> Using $($PY --version)"
$PY - <<'PYCHK'
import sys
if not ((3, 10) <= sys.version_info[:2] <= (3, 12)):
    sys.exit(f"FedGuard needs Python 3.10-3.12 (Opacus/Flower support). Found {sys.version.split()[0]}. "
             "Install one with:  curl -LsSf https://astral.sh/uv/install.sh | sh  then  uv python install 3.11  and rerun bash setup.sh")
PYCHK

if [ ! -d .venv ]; then
  echo ">> Creating virtual environment in .venv"
  $PY -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel

if [ "${1:-}" = "--cpu" ] || ! command -v nvidia-smi >/dev/null 2>&1; then
  echo ">> Installing CPU build of PyTorch"
  pip install "torch>=2.2,<2.7" --index-url https://download.pytorch.org/whl/cpu
else
  echo ">> NVIDIA GPU detected, installing CUDA build of PyTorch"
  pip install "torch>=2.2,<2.7"
fi

echo ">> Installing project dependencies"
pip install -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo ">> Created .env from .env.example"
fi

echo ">> Running setup check"
python scripts/check_setup.py
