"""Load CellGemma helper assets (decoders, control cells, knowledge-graph sentences).

The model repository ships ~100 MB of helper files next to the 15.5 GB of weights:

* ``decoders/<name>/{config.json, model.safetensors, mean_delta_global.json}``
* ``controls_sample.json``  - 100 example control cells each for ``tahoe`` and ``k562``
* ``kg_sentences.json``     - knowledge-graph sentences for 19,881 genes

``AssetStore`` resolves these from a local directory (``models/cellgemma-e4b`` after
``./setup.sh``) or, failing that, from the Hugging Face cache, downloading on first use.
Nothing here needs MLX or a GPU.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from .constants import MODEL_ID, decoder_info
from .paths import default_model_dir

_SNAPSHOT_RE = re.compile(r"/snapshots/([0-9a-f]{40})/")


@dataclass
class DecoderAssets:
    name: str
    config: dict[str, Any]
    weights: dict[str, np.ndarray]
    mean_deltas: dict[str, float]

    @cached_property
    def genes(self) -> list[str]:
        """Gene universe for this decoder (order of mean_delta_global.json)."""
        return list(self.mean_deltas.keys())


@dataclass
class AssetStore:
    """Resolve CellGemma helper files from a local copy or the Hugging Face Hub.

    Args:
        model_id: Hugging Face repo id.
        local_dir: Directory containing a full or partial copy of the repo. If a file
            is missing there, it is fetched from the Hub (unless ``HF_HUB_OFFLINE=1``).
        revision: Optional git revision (branch, tag or commit) to pin for provenance.
    """

    model_id: str = MODEL_ID
    local_dir: str | os.PathLike | None = None
    revision: str | None = None
    _json_cache: dict[str, Any] = field(default_factory=dict, repr=False)
    _decoder_cache: dict[str, DecoderAssets] = field(default_factory=dict, repr=False)
    resolved_revision: str | None = None

    @classmethod
    def from_env(cls) -> "AssetStore":
        """Build from CELLGEMMA_MODEL_DIR (or the folder ./setup.sh created),
        CELLGEMMA_MODEL_ID and CELLGEMMA_REVISION."""
        return cls(
            model_id=os.environ.get("CELLGEMMA_MODEL_ID", MODEL_ID),
            local_dir=default_model_dir(),
            revision=os.environ.get("CELLGEMMA_REVISION") or None,
        )

    # ------------------------------------------------------------------ files
    def path(self, filename: str) -> Path:
        if self.local_dir:
            candidate = Path(self.local_dir) / filename
            if candidate.exists():
                return candidate
        from huggingface_hub import hf_hub_download  # lazy: optional at import time

        resolved = hf_hub_download(self.model_id, filename, revision=self.provenance()["revision"])
        match = _SNAPSHOT_RE.search(Path(resolved).as_posix())
        if match and not self.resolved_revision:
            self.resolved_revision = match.group(1)
        return Path(resolved)

    def load_json(self, filename: str) -> Any:
        if filename not in self._json_cache:
            with open(self.path(filename), encoding="utf-8") as fh:
                self._json_cache[filename] = json.load(fh)
        return self._json_cache[filename]

    # ---------------------------------------------------------------- assets
    def decoder(self, name: str) -> DecoderAssets:
        decoder_info(name)  # validates the name
        if name not in self._decoder_cache:
            from safetensors.numpy import load_file

            config = self.load_json(f"decoders/{name}/config.json")
            weights = load_file(str(self.path(f"decoders/{name}/model.safetensors")))
            raw = self.load_json(f"decoders/{name}/mean_delta_global.json")
            mean_deltas = {k.upper(): float(v) for k, v in raw.items()}
            self._decoder_cache[name] = DecoderAssets(name, config, weights, mean_deltas)
        return self._decoder_cache[name]

    def controls(self) -> dict[str, Any]:
        """The bundled ``controls_sample.json`` (keys: ``tahoe``, ``k562``)."""
        return self.load_json("controls_sample.json")

    def kg_sentences(self) -> dict[str, str]:
        return self.load_json("kg_sentences.json")

    def kg_sentence(self, gene: str) -> str:
        kg = self.kg_sentences()
        symbol = gene.strip().upper()
        if symbol not in kg:
            raise KeyError(
                f"No knowledge-graph sentence for {symbol!r}. Use an uppercase HGNC "
                "protein-coding gene symbol (kg_sentences.json covers 19,881 genes)."
            )
        return kg[symbol].strip()

    def provenance(self) -> dict[str, Any]:
        revision = self.resolved_revision or self.revision
        if self.local_dir:
            # Written by scripts/download_model.py so local copies stay traceable.
            marker = Path(self.local_dir) / ".cellgemma_revision"
            if marker.exists():
                revision = marker.read_text().strip()
                if self.revision and self.revision != revision:
                    raise ValueError("Requested revision differs from the local model marker.")
        return {
            "model_id": self.model_id,
            "revision": revision,
            "local_dir": str(self.local_dir) if self.local_dir else None,
        }
