#!/bin/bash
# One-time setup: Python environment, model download (15.6 GB) and MLX conversion.
# It lists what it will do and how much disk it needs, then asks before starting.
# Safe to run again: it only does what is still missing.
#
#   ./setup.sh              ask before each install or download
#   ./setup.sh --yes        do not ask
#   ./setup.sh --bits 4     use the smaller 4-bit model (for Macs with 8 GB of memory)
source "$(dirname "$0")/scripts/lib.sh"
ensure_uv "$@"
launcher setup "$@"
