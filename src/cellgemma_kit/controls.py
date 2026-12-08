"""Control (unperturbed) cell profiles: the "Source:" side of a CellGemma prompt."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .constants import decoder_info
from .hub import AssetStore


@dataclass
class ControlProfile:
    """A log1p-normalized expression profile aligned to one decoder's gene list.

    Attributes:
        decoder: Decoder whose gene list and normalization this profile matches.
        genes: Gene symbols (uppercase HGNC), same order as ``expression``.
        expression: log1p(library-size-normalized counts), float32.
        cell_id: Identifier used in provenance records.
        source_sentence: Optional pre-computed ``Source:`` sentence. The bundled
            example cells carry the exact sentence used in training; for your own data
            leave this empty and it is computed from ``expression``.
        metadata: Free-form QC and origin information.
    """

    decoder: str
    genes: list[str]
    expression: np.ndarray
    cell_id: str = "control"
    source_sentence: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        decoder_info(self.decoder)
        self.genes = [g.upper() for g in self.genes]
        self.expression = np.asarray(self.expression, dtype=np.float32)
        if self.expression.shape != (len(self.genes),):
            raise ValueError(
                f"expression has shape {self.expression.shape}, expected ({len(self.genes)},)"
            )
        if np.any(self.expression < 0) or not np.all(np.isfinite(self.expression)):
            raise ValueError("expression must be finite and non-negative (log1p scale).")

    # ------------------------------------------------------------ serialization
    def to_dict(self, sparse: bool = True) -> dict[str, Any]:
        """JSON-friendly form. ``sparse=True`` keeps only non-zero genes (much smaller)."""
        payload: dict[str, Any] = {
            "decoder": self.decoder,
            "cell_id": self.cell_id,
            "metadata": self.metadata,
        }
        if self.source_sentence:
            payload["source_sentence"] = self.source_sentence
        if sparse:
            nz = np.flatnonzero(self.expression > 0)
            payload["expression"] = {self.genes[i]: round(float(self.expression[i]), 6) for i in nz}
        else:
            payload["genes"] = self.genes
            payload["expression"] = [round(float(v), 6) for v in self.expression]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any], store: AssetStore | None = None) -> "ControlProfile":
        """Inverse of :meth:`to_dict`. Sparse dicts are expanded onto the decoder gene list."""
        decoder = data["decoder"]
        expr = data["expression"]
        if isinstance(expr, dict):
            store = store or AssetStore.from_env()
            genes = store.decoder(decoder).genes
            lookup = {k.upper(): float(v) for k, v in expr.items()}
            unknown = lookup.keys() - set(genes)
            values = np.array([lookup.get(g, 0.0) for g in genes], dtype=np.float32)
            meta = dict(data.get("metadata") or {})
            if unknown:
                meta["dropped_unknown_genes"] = len(unknown)
        else:
            genes = data["genes"]
            values = np.asarray(expr, dtype=np.float32)
            meta = dict(data.get("metadata") or {})
        return cls(
            decoder=decoder,
            genes=list(genes),
            expression=values,
            cell_id=data.get("cell_id", "control"),
            source_sentence=data.get("source_sentence"),
            metadata=meta,
        )

    def save(self, path: str | Path, sparse: bool = True) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(sparse=sparse)), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path, store: AssetStore | None = None, *,
             decoder: str | None = None) -> "ControlProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if decoder is not None and decoder != data["decoder"]:
            raise ValueError(f"Requested decoder {decoder!r} does not match control decoder {data['decoder']!r}.")
        return cls.from_dict(data, store)


def bundled_control(store: AssetStore, decoder: str, cell_idx: int = 0) -> ControlProfile:
    """One of the 100 example control cells shipped for ``tahoe`` (A549) and ``k562``."""
    controls = store.controls()
    if decoder not in controls:
        raise ValueError(
            f"No bundled control cells for decoder {decoder!r} (bundled: "
            f"{', '.join(controls)}). Build a control profile from your own data with "
            "cellgemma_kit.preprocess."
        )
    block = controls[decoder]
    cells = block["cells"]
    if not 0 <= cell_idx < len(cells):
        raise IndexError(f"cell_idx must be between 0 and {len(cells) - 1}")
    cell = cells[cell_idx]
    return ControlProfile(
        decoder=decoder,
        genes=block["genes"],
        expression=np.asarray(cell["expression"], dtype=np.float32),
        cell_id=cell["cell_id"],
        source_sentence=cell.get("prompt_sentence"),
        metadata={
            "origin": "controls_sample.json",
            "cell_index": cell_idx,
            "cell_line": block.get("cell_line"),
            "cell_line_id": block.get("cell_line_id"),
        },
    )


def list_bundled_controls(store: AssetStore) -> dict[str, dict[str, Any]]:
    """Summary of bundled control cells, for menus and the web UI."""
    out = {}
    for name, block in store.controls().items():
        out[name] = {
            "cell_line": block.get("cell_line"),
            "cell_line_id": block.get("cell_line_id"),
            "n_cells": len(block["cells"]),
            "n_genes": len(block["genes"]),
            "cell_ids": [c["cell_id"] for c in block["cells"]],
        }
    return out
