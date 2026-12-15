#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DASHBOARD_DIR="$(dirname "$SCRIPTS_DIR")"
MODEL_SERVER_DIR="$DASHBOARD_DIR/model-server"
BACKEND_DIR="$DASHBOARD_DIR/backend"

PYTHON_BIN="$MODEL_SERVER_DIR/.venv311/bin/python"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="$MODEL_SERVER_DIR/.venv/bin/python"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="python3"

echo "Starting FastAPI model-server on http://localhost:8000 ..."
(cd "$MODEL_SERVER_DIR" && "$PYTHON_BIN" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1) &
PID_MS=$!

echo "Starting Express API gateway on http://localhost:4000 ..."
(cd "$BACKEND_DIR" && node src/server.js) &
PID_BE=$!

trap 'kill "$PID_MS" "$PID_BE" 2>/dev/null || true' EXIT INT TERM
wait
