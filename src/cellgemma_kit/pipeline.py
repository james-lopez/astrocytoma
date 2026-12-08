"""End-to-end CellGemma predictions: prompt -> generation -> parsing -> decoder.

Typical use::

    from cellgemma_kit import CellGemma, make_backend

    cg = CellGemma(make_backend("auto"))   # the running web app, or load MLX here
    control = cg.control("tahoe", cell_idx=0)
    pert = cg.drug("Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", 0.5)
    result = cg.predict(pert, control, replicates=3, max_new_tokens=1024)
    print(result.gene_table(top=20))
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import platform
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from . import __version__
from .backends.base import Backend, SamplingConfig
from .constants import PREAMBLE, decoder_info
from .controls import ControlProfile, bundled_control
from .decoder import ParsedOutput, Reconstruction, parse_output, reconstruct
from .hub import AssetStore
from .prompts import (
    activation_text,
    build_prompt,
    clinical_text,
    combine,
    cytokine_text,
    drug_text,
    gene_sentence,
    knockdown_text,
    mean_shift_baseline,
)

PROMPT_TEMPLATE_SHA256 = hashlib.sha256(PREAMBLE.encode()).hexdigest()[:16]


# ------------------------------------------------------------------ data types
@dataclass
class Perturbation:
    id: str
    kind: str  # drug | knockdown | activation | cytokine | clinical | raw (combos allowed)
    text: str  # exact text placed in the prompt
    label: str
    spec: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "label": self.label, "text": self.text, "spec": self.spec}


@dataclass
class PromptBundle:
    prompt: str
    genes: list[str]
    control_expression: np.ndarray
    baseline: np.ndarray
    source_sentence: str
    mean_global_sentence: str
    genes_missing_mean_delta: int


@dataclass
class Prediction:
    replicate: int
    text: str
    parsed: ParsedOutput
    reconstruction: Reconstruction
    completion_tokens: int | None = None
    finish_reason: str | None = None
    seed: int | None = None

    @property
    def up(self) -> list[str]:
        return self.parsed.up

    @property
    def down(self) -> list[str]:
        return self.parsed.down


@dataclass
class PredictionSet:
    """All replicates for one perturbation on one control profile."""

    perturbation: Perturbation
    decoder: str
    control_id: str
    genes: list[str]
    predictions: list[Prediction]
    sampling: SamplingConfig
    provenance: dict[str, Any]

    # ---------------------------------------------------------- aggregates
    @property
    def n(self) -> int:
        return len(self.predictions)

    @property
    def lfc_matrix(self) -> np.ndarray:
        return np.stack([p.reconstruction.predicted_lfc for p in self.predictions])

    @property
    def mean_lfc(self) -> np.ndarray:
        return self.lfc_matrix.mean(axis=0)

    @property
    def std_lfc(self) -> np.ndarray:
        return self.lfc_matrix.std(axis=0, ddof=1) if self.n > 1 else np.full(len(self.genes), np.nan, np.float32)

    @property
    def mean_residual(self) -> np.ndarray:
        return np.stack([p.reconstruction.residual for p in self.predictions]).mean(axis=0)

    def readout(self, gene: str) -> dict[str, float | bool | None]:
        """Mean/sd of the predicted LFC for one gene and the replicate-consistency t
        statistic used in the technical report's GPNMB screen: t = mean / max(sd/sqrt(M), 1e-3)."""
        idx = self.genes.index(gene.upper())
        vals = np.array([p.reconstruction.predicted_lfc[idx] for p in self.predictions], dtype=np.float64)
        mean = float(vals.mean())
        sd = float(vals.std(ddof=1)) if self.n > 1 else None
        t = float(mean / max(sd / np.sqrt(self.n), 1e-3)) if sd is not None else None
        called_up = sum(gene.upper() in p.up for p in self.predictions) / self.n
        called_down = sum(gene.upper() in p.down for p in self.predictions) / self.n
        return {"mean_lfc": mean, "sd_lfc": sd, "t": t,
                "mean_residual": float(np.mean([p.reconstruction.residual[idx] for p in self.predictions])),
                "baseline_only": called_up == called_down == 0,
                "frac_called_up": called_up, "frac_called_down": called_down}

    def gene_table(self, top: int = 50) -> list[dict[str, Any]]:
        """Consensus ranked genes across replicates.

        For each direction: how often a gene was called (``frequency``), its mean rank
        when called (0 = strongest), and the mean predicted LFC across replicates.
        Sorted by frequency, then rank.
        """
        idx = {g: i for i, g in enumerate(self.genes)}
        mean_lfc, sd_lfc, mean_res = self.mean_lfc, self.std_lfc, self.mean_residual
        rows: list[dict[str, Any]] = []
        for direction, attr in (("up", "up"), ("down", "down")):
            ranks: dict[str, list[int]] = {}
            for p in self.predictions:
                seen = set()
                for r, g in enumerate(getattr(p, attr)):
                    if g not in seen:
                        ranks.setdefault(g, []).append(r)
                        seen.add(g)
            scored = sorted(ranks.items(), key=lambda kv: (-len(kv[1]), float(np.mean(kv[1]))))
            for g, rs in scored[:top]:
                i = idx[g]
                rows.append({
                    "gene": g,
                    "direction": direction,
                    "frequency": round(len(rs) / self.n, 3),
                    "mean_rank": round(float(np.mean(rs)), 1),
                    "mean_lfc": round(float(mean_lfc[i]), 5),
                    "sd_lfc": round(float(sd_lfc[i]), 5) if self.n > 1 else None,
                    "mean_residual": round(float(mean_res[i]), 5),
                })
        return rows

    def replicate_overlap(self, k: int = 50) -> float | None:
        """Mean pairwise Jaccard overlap of the top-k up+down genes across replicates."""
        if self.n < 2:
            return None
        sets = [set(p.up[:k]) | {"-" + g for g in p.down[:k]} for p in self.predictions]
        vals = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:] if a | b]
        return round(float(np.mean(vals)), 4) if vals else None

    def to_dict(self, top: int = 50, include_vectors: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "perturbation": self.perturbation.to_dict(),
            "decoder": self.decoder,
            "control_id": self.control_id,
            "n_replicates": self.n,
            "sampling": self.sampling.to_dict(),
            "replicate_overlap_top50": self.replicate_overlap(50),
            "replicates": [
                {
                    "replicate": p.replicate,
                    "seed": p.seed,
                    "up": p.up,
                    "down": p.down,
                    "n_unknown_tokens": p.parsed.n_unknown,
                    "completion_tokens": p.completion_tokens,
                    "finish_reason": p.finish_reason,
                }
                for p in self.predictions
            ],
            "top_genes": self.gene_table(top),
            "provenance": self.provenance,
        }
        if include_vectors:
            out["genes"] = self.genes
            out["mean_lfc"] = [round(float(v), 6) for v in self.mean_lfc]
            out["sd_lfc"] = [round(float(v), 6) for v in self.std_lfc] if self.n > 1 else [None] * len(self.genes)
            out["mean_residual"] = [round(float(v), 6) for v in self.mean_residual]
        return out

    def to_dataframe(self, top: int = 50):
        import pandas as pd

        return pd.DataFrame(self.gene_table(top))


# ------------------------------------------------------------------ main class
class CellGemma:
    """Build prompts, call a backend, and decode results."""

    def __init__(self, backend: Backend, store: AssetStore | None = None) -> None:
        self.backend = backend
        self.store = store or AssetStore.from_env()

    # ------------------------------------------------------------ controls
    def control(self, decoder: str = "tahoe", cell_idx: int = 0) -> ControlProfile:
        return bundled_control(self.store, decoder, cell_idx)

    # ------------------------------------------------------- perturbations
    def drug(self, name: str, smiles: str, concentration: float | str, unit: str = "uM", id: str | None = None) -> Perturbation:
        text = drug_text(name, smiles, concentration, unit)
        conc = text.rsplit("Concentration: ", 1)[1]
        return Perturbation(id or _slug(f"{name}-{conc}"), "drug", text, f"{name} {conc}",
                            {"name": name, "smiles": smiles, "concentration": concentration, "unit": unit})

    def knockdown(self, *genes: str, id: str | None = None) -> Perturbation:
        return self._gene_pert("knockdown", knockdown_text, genes, id)

    def activation(self, *genes: str, id: str | None = None) -> Perturbation:
        return self._gene_pert("activation", activation_text, genes, id)

    def cytokine(self, *genes: str, id: str | None = None) -> Perturbation:
        return self._gene_pert("cytokine", cytokine_text, genes, id)

    def clinical(self, treatment: str, id: str | None = None) -> Perturbation:
        return Perturbation(id or _slug(treatment), "clinical", clinical_text(treatment), treatment, {"name": treatment})

    def raw(self, text: str, id: str | None = None, label: str | None = None) -> Perturbation:
        """Use pre-formatted perturbation text verbatim (advanced users)."""
        return Perturbation(id or _slug(text[:40]), "raw", text.strip(), label or text.strip()[:60], {"text": text})

    def _gene_pert(self, kind: str, fn, genes: Sequence[str], id: str | None) -> Perturbation:
        genes = [g.strip().upper() for g in genes if g and g.strip()]
        if not genes:
            raise ValueError(f"{kind} needs at least one gene symbol")
        kg = self.store.kg_sentences()
        parts = [fn(g, kg) for g in genes]
        text = parts[0] if len(parts) == 1 else combine(*parts)
        label = f"{kind}: " + " + ".join(genes)
        return Perturbation(id or _slug(f"{kind}-{'-'.join(genes)}"), kind, text, label, {"genes": genes})

    def from_spec(self, spec: dict[str, Any]) -> Perturbation:
        """Create a perturbation from a dict / CSV row.

        Keys: ``type`` (drug | knockdown | activation | cytokine | clinical | raw), ``id``,
        and ``name``/``smiles``/``concentration``/``unit`` (drug), ``gene`` or ``genes``
        (gene types; combinations separated by ``+`` or ``;``), ``text`` (raw).
        Drug combinations: separate name, smiles and concentration values with ``;``.
        """
        kind = str(spec.get("type") or spec.get("kind") or "").strip().lower()
        pid = (str(spec.get("id")).strip() or None) if spec.get("id") not in (None, "") else None
        if kind == "drug":
            # SMILES can contain "+" (charged atoms), so drug lists split on ";" only.
            names = _split(spec.get("name"), ";")
            smiles = _split(spec.get("smiles"), ";")
            concs = _split(spec.get("concentration"), ";")
            unit = str(spec.get("unit") or "uM").strip()
            if not (len(names) == len(smiles) == len(concs)) or not names:
                raise ValueError(f"Drug row needs matching name/smiles/concentration lists: {spec}")
            if len(names) == 1:
                return self.drug(names[0], smiles[0], concs[0], unit, id=pid)
            parts = [self.drug(n, s, c, unit) for n, s, c in zip(names, smiles, concs)]
            return Perturbation(pid or _slug("+".join(p.id for p in parts)), "drug",
                                combine(*(p.text for p in parts)), " + ".join(p.label for p in parts), dict(spec))
        if kind in {"knockdown", "activation", "cytokine"}:
            genes = _split(spec.get("genes") or spec.get("gene") or spec.get("name"))
            return getattr(self, kind)(*genes, id=pid)
        if kind == "clinical":
            return self.clinical(str(spec.get("name") or spec.get("text") or ""), id=pid)
        if kind == "raw":
            return self.raw(str(spec.get("text") or ""), id=pid, label=spec.get("label") or spec.get("name"))
        raise ValueError(f"Unknown perturbation type {kind!r} in {spec}")

    # -------------------------------------------------------------- prompts
    def prompt(self, perturbation: Perturbation, control: ControlProfile) -> PromptBundle:
        dec = self.store.decoder(control.decoder)
        genes = control.genes
        baseline, missing = mean_shift_baseline(control.expression, genes, dec.mean_deltas)
        source = control.source_sentence or gene_sentence(control.expression, genes)
        mean_global = gene_sentence(baseline, genes)
        if not source:
            raise ValueError("Control profile has no expressed genes.")
        return PromptBundle(
            prompt=build_prompt(perturbation.text, source, mean_global),
            genes=genes,
            control_expression=control.expression,
            baseline=baseline,
            source_sentence=source,
            mean_global_sentence=mean_global,
            genes_missing_mean_delta=missing,
        )

    # ---------------------------------------------------------- prediction
    def predict(
        self,
        perturbation: Perturbation,
        control: ControlProfile,
        replicates: int = 1,
        sampling: SamplingConfig | None = None,
        **sampling_overrides: Any,
    ) -> PredictionSet:
        return self.predict_many([perturbation], control, replicates, sampling, **sampling_overrides)[0]

    def predict_many(
        self,
        perturbations: Sequence[Perturbation],
        control: ControlProfile,
        replicates: int = 1,
        sampling: SamplingConfig | None = None,
        **sampling_overrides: Any,
    ) -> list[PredictionSet]:
        """Predict several perturbations in one backend call."""
        sampling = replace(sampling or SamplingConfig(), **sampling_overrides)
        if replicates < 1:
            raise ValueError("replicates must be >= 1")
        bundles = [self.prompt(p, control) for p in perturbations]
        generations = self.backend.generate([b.prompt for b in bundles], replicates, sampling)
        if len(generations) != len(bundles) or any(len(g) != replicates for g in generations):
            raise RuntimeError("Backend returned an incomplete or unexpected batch.")
        weights = self.store.decoder(control.decoder).weights
        prov = self._provenance(control, sampling)
        results = []
        for pert, bundle, gens in zip(perturbations, bundles, generations):
            valid = {g: i for i, g in enumerate(bundle.genes)}
            preds = []
            for r, gen in enumerate(gens):
                parsed = parse_output(gen.text, valid)
                if not parsed.n_genes:
                    raise RuntimeError("Backend returned no valid signed genes. Check the model, template and decoder.")
                recon = reconstruct(parsed, bundle.genes, bundle.control_expression, bundle.baseline, weights)
                preds.append(Prediction(r, gen.text, parsed, recon, gen.completion_tokens, gen.finish_reason, gen.seed))
            p = dict(prov)
            p["prompt_sha256"] = hashlib.sha256(bundle.prompt.encode()).hexdigest()
            p["genes_missing_mean_delta"] = bundle.genes_missing_mean_delta
            results.append(PredictionSet(pert, control.decoder, control.cell_id, bundle.genes, preds, sampling, p))
        return results

    def _provenance(self, control: ControlProfile, sampling: SamplingConfig) -> dict[str, Any]:
        info = decoder_info(control.decoder)
        return {
            "cellgemma_kit_version": __version__,
            "model": self.store.provenance(),
            "backend": self.backend.describe(),
            "decoder": control.decoder,
            "decoder_dataset": info.dataset,
            "control": {"cell_id": control.cell_id, **{k: v for k, v in control.metadata.items() if k != "expression"}},
            "sampling": sampling.to_dict(),
            "prompt_preamble_sha256": PROMPT_TEMPLATE_SHA256,
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "host": platform.node(),
            "research_use_only": True,
        }


# ------------------------------------------------------------------ helpers
def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", text).strip("_")[:80] or "perturbation"


def _split(value: Any, seps: str = ";+") -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [v.strip() for v in re.split(f"[{re.escape(seps)}]", str(value)) if v.strip()]


def iter_chunks(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]
