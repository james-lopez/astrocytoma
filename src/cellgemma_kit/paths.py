"""Find the model files that ``./setup.sh`` puts on disk.

Two folders matter:

* the **helper files** from ``google/cellgemma-e4b`` (decoders, example control cells,
  knowledge-graph sentences): ``models/cellgemma-e4b``
* the **converted MLX weights**: ``models/cellgemma-mlx-8bit`` (or ``-4bit``)

Each is resolved in this order: the environment variable, then ``models/`` in this
repository, then ``~/models``. Nothing here imports MLX.
"""

from __future__ import annotations

import os
from pathlib import Path

SOURCE_DIR = "cellgemma-e4b"
MLX_DIRS = ("cellgemma-mlx-8bit", "cellgemma-mlx-4bit")
LOCAL_SERVER_URL = "http://127.0.0.1:18790/v1"  # the web app's model server (loopback only)
LOCAL_APP_URL = "http://127.0.0.1:18792"  # the web app and its API


def _bases() -> list[Path]:
    # src/cellgemma_kit/paths.py -> repository root when installed with `pip install -e .`
    return [Path(__file__).resolve().parents[2] / "models", Path.home() / "models"]


def default_model_dir() -> str | None:
    """Folder holding the helper files, or None to fall back to the Hugging Face cache."""
    env = os.environ.get("CELLGEMMA_MODEL_DIR")
    if env:
        return str(Path(env).expanduser())
    for base in _bases():
        if (base / SOURCE_DIR / "controls_sample.json").is_file():
            return str(base / SOURCE_DIR)
    return None


def default_mlx_model() -> str | None:
    """Folder holding the converted MLX weights, or None if setup has not run yet."""
    env = os.environ.get("CELLGEMMA_MLX_MODEL")
    if env:
        return str(Path(env).expanduser())
    for name in MLX_DIRS:
        for base in _bases():
            if (base / name / "config.json").is_file():
                return str(base / name)
    return None
