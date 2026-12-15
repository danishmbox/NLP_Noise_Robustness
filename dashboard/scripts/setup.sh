#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DASHBOARD_DIR="$(dirname "$SCRIPTS_DIR")"
MODEL_SERVER_DIR="$DASHBOARD_DIR/model-server"
BACKEND_DIR="$DASHBOARD_DIR/backend"

echo "=== NLP_Noise_Robustness Dashboard Setup ==="

cd "$MODEL_SERVER_DIR"
if [ ! -d ".venv311" ]; then
  echo "[1/4] Creating Python virtual environment in .venv311..."
  if command -v python3.11 >/dev/null 2>&1; then
    python3.11 -m venv .venv311
  else
    python3 -m venv .venv311
  fi
fi
echo "[2/4] Installing FastAPI model-server CPU PyTorch & inference dependencies..."
.venv311/bin/python -m pip install --upgrade pip
.venv311/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0,<3.0.0"
.venv311/bin/python -m pip install -r requirements-dev.txt
[ -f ".env" ] || cp .env.example .env

cd "$BACKEND_DIR"
echo "[3/4] Installing Node.js Express backend dependencies..."
npm install
[ -f ".env" ] || cp .env.example .env

echo "[4/4] Setup complete!"
