"""Generation backends. MLX loads only when a backend that needs it is created."""

from __future__ import annotations

from typing import Any

from .base import Backend, Generation, SamplingConfig
from .local import MLXBackend, MockBackend
from .mlx_server import MLXServerBackend

BACKENDS = {
    "mlx": MLXBackend,
    "mlx-server": MLXServerBackend,
    "mock": MockBackend,
}


def make_backend(kind: str = "auto", **kwargs: Any) -> Backend:
    """Create a backend by name.

    * ``mlx``: load the model into this process (Apple silicon).
    * ``mlx-server``: use the model server the web app started (``./start.sh``).
    * ``auto``: ``mlx-server`` if the web app is running, otherwise ``mlx``. This avoids
      holding two copies of the model in memory.
    * ``mock``: fake output for trying the code without a model. NOT predictions.
    """
    if kind == "auto":
        server = MLXServerBackend()
        if server.is_running():
            return server
        server.close()
        kind = "mlx"
    try:
        cls = BACKENDS[kind]
    except KeyError as exc:
        raise ValueError(f"Unknown backend {kind!r}. Choose from: auto, {', '.join(BACKENDS)}") from exc
    return cls(**kwargs)


__all__ = [
    "Backend",
    "Generation",
    "SamplingConfig",
    "MLXBackend",
    "MLXServerBackend",
    "MockBackend",
    "make_backend",
]
