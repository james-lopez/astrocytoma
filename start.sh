#!/bin/bash
# Start the CellGemma web app and open it in your browser (http://127.0.0.1:18792).
# Runs setup first if anything is missing.
#
#   ./start.sh              start and open the browser
#   ./start.sh --no-open    start without opening the browser
source "$(dirname "$0")/scripts/lib.sh"
launcher start "$@"
