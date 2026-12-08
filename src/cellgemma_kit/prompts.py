"""Build CellGemma prompts exactly as the model was trained.

Section order and labels are fixed:

    {PREAMBLE}

    {perturbation text}

    Source: {top 1,000 control genes}

    Mean Global prediction: {top 1,000 genes of max(0, control + mean_delta_global)}
    Target:

The whole prompt is wrapped in the Gemma 4 turn format by :func:`wrap_turn`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .constants import PREAMBLE, TOP_K_GENES, TURN_TEMPLATE


# --------------------------------------------------------------- perturbations
def drug_text(name: str, smiles: str, concentration: float | str, unit: str = "uM") -> str:
    """Small molecule: ``Drug name:``, ``Drug SMILES:`` and ``Concentration:`` with units.

    Use a verified SMILES string (for example from PubChem), never one typed from memory.
    """
    if not name or not smiles:
        raise ValueError("Drug perturbations need both a name and a SMILES string.")
    if isinstance(concentration, str):
        conc = concentration.strip()
        if not any(ch.isalpha() for ch in conc):
            conc = f"{conc} {unit}"
    else:
        conc = f"{concentration:g} {unit}"
    return f"Drug name: {name.strip()}\nDrug SMILES: {smiles.strip()}\nConcentration: {conc}"


def knockdown_text(gene: str, kg: Mapping[str, str]) -> str:
    """CRISPRi knockdown: ``Gene knockdown:`` + the gene's knowledge-graph sentence."""
    return f"Gene knockdown: {_kg(gene, kg)}"


def activation_text(gene: str, kg: Mapping[str, str]) -> str:
    """CRISPRa activation (Norman dataset), per Table M.3 of the technical report.

    The model card only documents ``Gene knockdown:``; validate activation prompts
    against held-out Norman data before relying on them.
    """
    return f"Gene activation: {_kg(gene, kg)}"


def cytokine_text(gene: str, kg: Mapping[str, str]) -> str:
    """Cytokine: the encoding gene symbol followed by its knowledge-graph sentence.

    The KG sentence already starts with the gene symbol on its own line (for example
    ``IFNG\\nIFNG functional IFNGR1 ...``), which matches the model card's instruction
    "write IFN-gamma as IFNG plus its sentence". Google has not published a worked
    cytokine example, so treat this format as provisional.
    """
    return _kg(gene, kg)


def clinical_text(treatment: str) -> str:
    """Clinical treatment (TISCH decoder): the plain-text treatment name."""
    if not treatment.strip():
        raise ValueError("Clinical treatment name is empty.")
    return treatment.strip()


def combine(*texts: str) -> str:
    """Combinatorial perturbation: each component written in full, one after another."""
    parts = [t.strip() for t in texts if t and t.strip()]
    if len(parts) < 2:
        raise ValueError("A combination needs at least two perturbations.")
    return "\n".join(parts)


def _kg(gene: str, kg: Mapping[str, str]) -> str:
    symbol = gene.strip().upper()
    try:
        return kg[symbol].strip()
    except KeyError as exc:
        raise KeyError(
            f"{symbol!r} has no knowledge-graph sentence. Use an uppercase HGNC "
            "protein-coding symbol."
        ) from exc


# ------------------------------------------------------------- gene sentences
def rank_genes(values: np.ndarray, genes: Sequence[str], k: int = TOP_K_GENES) -> list[str]:
    """Top-k genes with value > 0, highest first (stable order for ties)."""
    values = np.asarray(values, dtype=np.float32)
    nonzero = np.flatnonzero(values > 0)
    order = nonzero[np.argsort(-values[nonzero], kind="stable")][:k]
    return [genes[i] for i in order]


def gene_sentence(values: np.ndarray, genes: Sequence[str], k: int = TOP_K_GENES) -> str:
    return " ".join(rank_genes(values, genes, k))


def mean_shift_baseline(
    control_expression: np.ndarray, genes: Sequence[str], mean_deltas: Mapping[str, float]
) -> tuple[np.ndarray, int]:
    """``max(0, control + mean_delta_global)`` aligned to ``genes``.

    Returns the baseline and the number of genes that had no mean delta (treated as 0).
    """
    mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
    missing = sum(1 for g in genes if g not in mean_deltas)
    baseline = np.maximum(0.0, np.asarray(control_expression, dtype=np.float32) + mean_vec)
    return baseline.astype(np.float32), missing


def build_prompt(perturbation: str, source_sentence: str, mean_global_sentence: str) -> str:
    """Assemble the user prompt (without the turn wrapper)."""
    if not perturbation.strip():
        raise ValueError("Perturbation text is empty.")
    return (
        f"{PREAMBLE}\n\n{perturbation.strip()}\n\n"
        f"Source: {source_sentence}\n\n"
        f"Mean Global prediction: {mean_global_sentence}\n"
        "Target: "
    )


def wrap_turn(prompt: str) -> str:
    """Wrap a prompt in the Gemma 4 turn format (tokenize with add_special_tokens=False)."""
    return TURN_TEMPLATE.format(prompt=prompt)
