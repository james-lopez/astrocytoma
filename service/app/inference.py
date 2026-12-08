"""Pick the generation backend for the web app."""

from cellgemma_kit import make_backend

from .config import Settings


def backend_for(settings: Settings):
    if settings.mock:
        return make_backend("mock")
    return make_backend("mlx-server", base_url=settings.server_url, timeout=settings.server_timeout_s)
