"""Call the local MLX model server (``mlx_lm.server``) that the CellGemma web app starts.

Use this backend from a notebook or script while the web app is running: it reuses the
copy of the model the app already holds in memory instead of loading a second one.

The server must have been started with ``service/cellgemma_chat_template.jinja`` (the
launcher does this), which renders one user message exactly as
``<bos><|turn>user\\n{prompt}<turn|>\\n<|turn>model\\n``.

``mlx_lm.server`` returns one completion per request, so replicates are requested one
after another, each with its own seed.
"""

from __future__ import annotations

import os
from importlib import metadata
from typing import Any

import httpx

from ..constants import EOT_TOKEN
from ..paths import LOCAL_SERVER_URL
from .base import Generation, SamplingConfig

SERVED_MODEL = "default_model"  # mlx_lm.server's name for the model it was started with


class MLXServerBackend:
    name = "mlx-server"

    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: float = 1800.0) -> None:
        self.base_url = (base_url or os.environ.get("CELLGEMMA_SERVER_URL") or LOCAL_SERVER_URL).rstrip("/")
        self.model = model or SERVED_MODEL
        self._client = httpx.Client(base_url=self.base_url, timeout=httpx.Timeout(timeout, connect=10.0))

    # ------------------------------------------------------------------ public
    def generate(self, prompts: list[str], n: int, sampling: SamplingConfig) -> list[list[Generation]]:
        results = []
        for i, prompt in enumerate(prompts):
            samples = []
            for j in range(n):
                # Same seed layout as the in-process MLX backend and run_screen: 1,000 per input.
                seed = None if sampling.seed is None else sampling.seed + i * 1000 + j
                samples.append(self._one(prompt, sampling, seed))
            results.append(samples)
        return results

    def is_running(self) -> bool:
        try:
            return self._client.get("/models", timeout=2.0).status_code == 200
        except httpx.HTTPError:
            return False

    def describe(self) -> dict[str, Any]:
        description = {"backend": self.name, "base_url": self.base_url, "model": self.model}
        for package in ("mlx", "mlx-lm"):
            try:
                description[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                pass
        return description

    def close(self) -> None:
        self._client.close()

    # ---------------------------------------------------------------- internals
    def _payload(self, prompt: str, s: SamplingConfig, seed: int | None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": s.temperature,
            "top_p": s.top_p,
            "top_k": s.top_k,
            "max_tokens": s.max_new_tokens,
            "stop": [EOT_TOKEN],
        }
        if seed is not None:
            body["seed"] = int(seed)
        return body

    def _one(self, prompt: str, sampling: SamplingConfig, seed: int | None) -> Generation:
        data = self._post("/chat/completions", self._payload(prompt, sampling, seed))
        choices = data.get("choices") or []
        if len(choices) != 1:
            raise RuntimeError(f"Expected one completion from the model server, got {len(choices)}.")
        choice = choices[0]
        usage = data.get("usage") or {}
        return Generation(text=(choice.get("message") or {}).get("content") or "",
                          completion_tokens=usage.get("completion_tokens"),
                          finish_reason=choice.get("finish_reason"), seed=seed)

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        # Never retried: a request that reached the server may already be generating.
        try:
            resp = self._client.post(path, json=body)
        except httpx.ConnectError as exc:
            raise RuntimeError(f"No model server at {self.base_url}. Start the web app with ./start.sh, "
                               "or use the in-process 'mlx' backend.") from exc
        except httpx.TransportError as exc:
            raise RuntimeError(f"The model server at {self.base_url} did not answer: {exc}") from exc
        if resp.status_code >= 400:
            raise RuntimeError(f"The model server returned HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()
