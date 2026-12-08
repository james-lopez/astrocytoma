#!/bin/bash
# Stop the CellGemma web app and release the memory the model uses.
source "$(dirname "$0")/scripts/lib.sh"
if [ -x "$ROOT/.venv/bin/python" ]; then
  exec "$ROOT/.venv/bin/python" "$ROOT/scripts/cellgemma_app.py" stop
fi
launchctl bootout "gui/$(id -u)/local.cellgemma-mlx.app" 2>/dev/null || true
echo "CellGemma stopped."
