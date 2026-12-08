# Shared by setup.sh, start.sh, stop.sh and notebooks.sh. Source it; do not run it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# Where the uv installer and Homebrew put things, in case this shell has not picked them up yet.
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:$PATH"

if [ "$(uname -s)" != "Darwin" ] || [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" != "1" ]; then
  echo "CellGemma MLX needs a Mac with Apple silicon (M1 or later)." >&2
  exit 1
fi
# A terminal running under Rosetta would build an Intel environment that cannot use MLX.
if [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = "1" ]; then
  exec arch -arm64 /bin/bash "$0" "$@"
fi

has_flag() {  # has_flag --yes "$@"
  local flag="$1"; shift
  for arg in "$@"; do [ "$arg" = "$flag" ] && return 0; done
  return 1
}

ensure_uv() {
  command -v uv >/dev/null 2>&1 && return 0
  echo "CellGemma uses uv (https://docs.astral.sh/uv/) to install Python and its packages."
  echo "uv installs into your home folder (~/.local/bin) and does not need an administrator password."
  if ! has_flag --yes "$@"; then
    read -r -p "Install uv now with its official installer? [y/N] " answer
    case "$answer" in
      y|Y|yes|YES) ;;
      *) echo "Install uv yourself (see the link above), then run this again."; exit 1 ;;
    esac
  fi
  curl -LsSf https://astral.sh/uv/install.sh | sh
  if ! command -v uv >/dev/null 2>&1; then
    echo "uv was installed but this window cannot find it yet. Open a new Terminal window and run this again." >&2
    exit 1
  fi
}

# Run the launcher with this project's Python if setup has created it, otherwise with
# a Python that uv provides (uv downloads one if the Mac has none).
launcher() {
  if [ -x "$ROOT/.venv/bin/python" ]; then
    exec "$ROOT/.venv/bin/python" "$ROOT/scripts/cellgemma_app.py" "$@"
  fi
  ensure_uv "$@"
  exec uv run --no-project --python 3.12 "$ROOT/scripts/cellgemma_app.py" "$@"
}
