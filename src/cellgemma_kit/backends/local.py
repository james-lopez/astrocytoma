"""In-process backends: MLX on Apple silicon, and a mock backend for testing without
a model. ``mlx`` and ``mlx_lm`` are imported only when the MLX backend is created.
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any

from ..constants import EOT_TOKEN
from ..paths import default_mlx_model
from ..prompts import wrap_turn
from .base import Generation, SamplingConfig


# ----------------------------------------------------------------------- MLX
class MLXBackend:
    """Loads the model into this Python process with ``mlx-lm`` (>= 0.31.3 for Gemma 4 E4B).

    ``model_path`` is a local MLX conversion. Leave it out to use the copy that
    ``./setup.sh`` created (or ``CELLGEMMA_MLX_MODEL``). Samples run one at a time.

    The model takes several GB of memory. If the CellGemma web app is running it already
    holds a copy: use the ``mlx-server`` backend instead of loading a second one.
    """

    name = "mlx"

    def __init__(self, model_path: str | None = None) -> None:
        model_path = str(Path(model_path).expanduser()) if model_path else default_mlx_model()
        if not model_path:
            raise FileNotFoundError(
                "No converted MLX model found. Run ./setup.sh from the repository root, "
                "or set CELLGEMMA_MLX_MODEL to a converted model folder.")
        import warnings

        # In a notebook without ipywidgets, the progress-bar library warns on import. Harmless.
        warnings.filterwarnings("ignore", message="IProgress not found")
        import mlx_lm

        self._mlx_lm = mlx_lm
        self.model_path = model_path
        self.model, self.tokenizer = mlx_lm.load(model_path)
        # Stop on <turn|> as well as <eos>, as Google's reference code does.
        if hasattr(self.tokenizer, "add_eos_token"):
            self.tokenizer.add_eos_token(EOT_TOKEN)

    def generate(self, prompts: list[str], n: int, sampling: SamplingConfig) -> list[list[Generation]]:
        import mlx.core as mx
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(
            temp=sampling.temperature,
            top_p=sampling.top_p if sampling.temperature > 0 else 0.0,
            top_k=sampling.top_k if sampling.temperature > 0 else 0,
        )
        results = []
        for i, prompt in enumerate(prompts):
            ids = self.tokenizer.encode(wrap_turn(prompt), add_special_tokens=False)
            gens = []
            for r in range(n):
                seed = None if sampling.seed is None else sampling.seed + i * 1000 + r
                if seed is not None:
                    mx.random.seed(seed)
                chunks, last = [], None
                for resp in self._mlx_lm.stream_generate(
                    self.model, self.tokenizer, prompt=ids, max_tokens=sampling.max_new_tokens, sampler=sampler
                ):
                    chunks.append(resp.text)
                    last = resp
                gens.append(Generation(
                    text="".join(chunks).replace(EOT_TOKEN, "").strip(),
                    completion_tokens=getattr(last, "generation_tokens", None),
                    finish_reason=getattr(last, "finish_reason", None),
                    seed=seed,
                ))
            results.append(gens)
        return results

    def describe(self) -> dict[str, Any]:
        import mlx.core as mx

        return {"backend": self.name, "model": self.model_path,
                "mlx_version": getattr(mx, "__version__", "unknown"),
                "mlx_lm_version": getattr(self._mlx_lm, "__version__", "unknown")}


# ---------------------------------------------------------------------- mock
class MockBackend:
    """Produces fake, CellGemma-shaped output from genes in the prompt.

    For tests, CI and UI development on machines without the model. Results are
    labelled ``backend: mock`` everywhere; they are NOT predictions.
    """

    name = "mock"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def generate(self, prompts: list[str], n: int, sampling: SamplingConfig) -> list[list[Generation]]:
        results = []
        for i, prompt in enumerate(prompts):
            match = re.search(r"Source: (.*)\n", prompt)
            genes = match.group(1).split() if match else ["GAPDH", "ACTB"]
            gens = []
            for r in range(n):
                rng = random.Random(f"{self.seed}-{sampling.seed}-{prompt[-64:]}-{i}-{r}")
                k = min(len(genes), max(1, sampling.max_new_tokens // 2))
                picked = rng.sample(genes, k=min(k, len(genes)))
                tokens = [("+" if j % 2 == 0 else "-") + g for j, g in enumerate(picked)]
                gens.append(Generation(" ".join(tokens), 2 * len(tokens), "stop"))
            results.append(gens)
        return results

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "warning": "mock output - not real predictions"}
