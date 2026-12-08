"""Service settings, all from environment variables.

The defaults suit one person on their own Mac: the web app talks to the local MLX model
server over loopback, and jobs and control profiles are kept in ``./data``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from cellgemma_kit.paths import LOCAL_SERVER_URL

def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, str(default)).strip().lower()
    if value not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
        raise ValueError(f"Invalid boolean for {name}")
    return value in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # mlx-server: the local mlx_lm.server started by the launcher. mock: fake output for tests.
    backend: str = field(default_factory=lambda: os.environ.get("CELLGEMMA_BACKEND", "mlx-server"))
    server_url: str = field(default_factory=lambda: os.environ.get("CELLGEMMA_SERVER_URL", LOCAL_SERVER_URL))
    server_timeout_s: float = field(default_factory=lambda: float(os.environ.get("CELLGEMMA_SERVER_TIMEOUT_S", 3600)))

    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("CELLGEMMA_DATA_DIR", "data")))
    # Host names the app answers to. Loopback only: the app has no login.
    allowed_hosts: tuple[str, ...] = field(default_factory=lambda: tuple(
        h.strip() for h in os.environ.get("CELLGEMMA_ALLOWED_HOSTS", "127.0.0.1,localhost,::1").split(",") if h.strip()))

    # Limits. MLX generates one sample at a time, so these mostly bound how long a run takes.
    max_sync_replicates: int = field(default_factory=lambda: _int("CELLGEMMA_MAX_SYNC_REPLICATES", 5))
    max_sync_tokens: int = field(default_factory=lambda: _int("CELLGEMMA_MAX_SYNC_TOKENS", 8192))
    max_job_perturbations: int = field(default_factory=lambda: _int("CELLGEMMA_MAX_JOB_PERTURBATIONS", 5000))
    max_job_replicates: int = field(default_factory=lambda: _int("CELLGEMMA_MAX_JOB_REPLICATES", 20))
    max_active_jobs: int = field(default_factory=lambda: _int("CELLGEMMA_MAX_ACTIVE_JOBS", 5))
    job_chunk_size: int = field(default_factory=lambda: _int("CELLGEMMA_JOB_CHUNK_SIZE", 1))
    max_upload_mb: int = field(default_factory=lambda: _int("CELLGEMMA_MAX_UPLOAD_MB", 2048))
    preload_assets: bool = field(default_factory=lambda: _bool("CELLGEMMA_PRELOAD_ASSETS", True))

    @property
    def mock(self) -> bool:
        return self.backend == "mock"

    def ensure_dirs(self) -> None:
        if self.backend not in {"mock", "mlx-server"}:
            raise ValueError("CELLGEMMA_BACKEND must be mlx-server or mock.")
        for sub in ("jobs", "controls", "uploads"):
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)


settings = Settings()
