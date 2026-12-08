"""Stage 2: parse CellGemma output and run the ExpressionDecoder in pure NumPy.

This is a line-for-line NumPy port of the ``ExpressionDecoder`` in the model card, so
the decoder runs anywhere (Mac, CPU-only service containers, HPC login nodes) without
PyTorch. ``tests/test_decoder.py`` checks it against the PyTorch reference.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .constants import DECODER_TASK_ONE_HOT

BN_EPS = 1e-5  # torch.nn.BatchNorm1d default
EPS = 1e-6
MAX_EXP_ARG = 88.0


@dataclass
class ParsedOutput:
    up: list[str]
    down: list[str]
    n_tokens: int
    n_unknown: int  # signed tokens that are not genes in this decoder's gene list

    @property
    def n_genes(self) -> int:
        return len(self.up) + len(self.down)


def parse_output(text: str, valid_genes: Iterable[str] | Mapping[str, int]) -> ParsedOutput:
    """Split model output into ranked up- and down-regulated genes.

    Tokens look like ``+GENE`` / ``-GENE``; order is meaningful (largest change first).
    Tokens that are not genes in the decoder's gene list are discarded, as the model
    card instructs.
    """
    valid = valid_genes if isinstance(valid_genes, (set, frozenset, dict)) else set(valid_genes)
    up: list[str] = []
    down: list[str] = []
    tokens = text.split()
    unknown = 0
    for tok in tokens:
        if len(tok) < 2 or tok[0] not in "+-":
            continue
        gene = tok[1:].upper()
        if gene not in valid:
            unknown += 1
            continue
        (up if tok[0] == "+" else down).append(gene)
    return ParsedOutput(up=up, down=down, n_tokens=len(tokens), n_unknown=unknown)


def decoder_forward(
    weights: Mapping[str, np.ndarray], features: np.ndarray, baseline_values: np.ndarray
) -> np.ndarray:
    """Forward pass of the ExpressionDecoder (eval mode). Returns one delta per row."""
    ctrl = np.asarray(baseline_values, dtype=np.float32).reshape(-1, 1)
    x = np.concatenate([np.asarray(features, dtype=np.float32), ctrl], axis=1)
    x = (x - weights["bn0.running_mean"]) / np.sqrt(weights["bn0.running_var"] + BN_EPS)
    x = x * weights["bn0.weight"] + weights["bn0.bias"]

    linear_idx = sorted(
        int(k.split(".")[1])
        for k, v in weights.items()
        if k.startswith("mlp.") and k.endswith(".weight") and np.ndim(v) == 2
    )
    for pos, idx in enumerate(linear_idx):
        x = x @ weights[f"mlp.{idx}.weight"].T + weights[f"mlp.{idx}.bias"]
        if pos < len(linear_idx) - 1:
            x = np.maximum(x, 0.0)

    ctrl_safe = ctrl - np.where(x >= 0, EPS, -EPS).astype(np.float32)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        exp_term = np.minimum(x / ctrl_safe, MAX_EXP_ARG)
        neg_delta = ctrl_safe * (np.exp(exp_term) - 1.0)
    out = np.where(x > 0, x, neg_delta) + EPS
    return out.astype(np.float32).reshape(-1)


@dataclass
class Reconstruction:
    predicted_expression: np.ndarray  # log1p-normalized expression for every gene
    predicted_lfc: np.ndarray  # predicted_expression - control (includes the mean shift)
    residual: np.ndarray  # decoder output only (perturbation-specific part)


def reconstruct(
    parsed: ParsedOutput,
    genes: Sequence[str],
    control_expression: np.ndarray,
    baseline: np.ndarray,
    weights: Mapping[str, np.ndarray],
) -> Reconstruction:
    """Turn ranked genes into expression and log-fold-change vectors for all genes."""
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    residual = np.zeros_like(baseline, dtype=np.float32)
    up, down = parsed.up, parsed.down
    if up or down:
        feats, base_vals, idxs = [], [], []
        for is_up, ranked in ((1.0, up), (0.0, down)):
            for rank, gene in enumerate(ranked):
                idx = gene_to_idx[gene]
                feats.append([is_up, float(rank), float(len(up)), float(len(down)), *DECODER_TASK_ONE_HOT])
                base_vals.append(baseline[idx])
                idxs.append(idx)
        deltas = decoder_forward(weights, np.array(feats, dtype=np.float32), np.array(base_vals))
        residual[idxs] = deltas  # if a gene repeats, the later (lower-ranked) entry wins, as in the reference
    predicted = baseline + residual
    return Reconstruction(
        predicted_expression=predicted,
        predicted_lfc=predicted - np.asarray(control_expression, dtype=np.float32),
        residual=residual,
    )
