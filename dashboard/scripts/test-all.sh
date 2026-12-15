#!/usr/bin/env bash
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DASHBOARD_DIR="$(dirname "$SCRIPTS_DIR")"
MODEL_SERVER_DIR="$DASHBOARD_DIR/model-server"
BACKEND_DIR="$DASHBOARD_DIR/backend"

PYTHON_BIN="$MODEL_SERVER_DIR/.venv311/bin/python"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="$MODEL_SERVER_DIR/.venv/bin/python"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="python3"

echo "=== Running Model Server Tests (pytest) ==="
(cd "$MODEL_SERVER_DIR" && "$PYTHON_BIN" -m pytest tests/ -v)

echo "=== Running Express Backend Tests (node --test) ==="
(cd "$BACKEND_DIR" && npm test)

echo "All automated backend & model-server tests passed!"
