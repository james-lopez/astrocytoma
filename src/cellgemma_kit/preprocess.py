"""Turn your own single-cell counts into CellGemma control profiles.

CellGemma expects the control ("Source:") profile to be processed exactly like its
training data (model card + technical report, Table M.4):

1. Start from **raw counts** of unperturbed control cells.
2. **Pseudobulk**: sum counts over groups of cells (the report used groups of k cells,
   k = 3 to 20 depending on the dataset).
3. **Subset** to the decoder's protein-coding gene list (uppercase HGNC symbols).
4. **Normalize** each profile to the dataset's target library size S.
5. Apply natural **log1p**.

We verified step 3 -> 4 ordering against the bundled control cells: their expm1 values
sum to exactly S over the decoder gene list (1,543 for Tahoe, 12,142 for K562).

The report built micro-pseudobulks with balanced k-means in PCA space. This module uses
random groups of k cells (``mode="micro"``) or one pooled profile (``mode="pool"``),
which is simpler and has no extra dependencies; the difference matters little for a
control population but is documented so you can reproduce it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .constants import decoder_info
from .controls import ControlProfile
from .hub import AssetStore

try:  # scipy is optional; only needed for sparse matrices
    import scipy.sparse as _sp
except ImportError:  # pragma: no cover
    _sp = None


def _is_sparse(m: Any) -> bool:
    return _sp is not None and _sp.issparse(m)


def check_raw_counts(matrix: Any, n_check: int = 20000) -> None:
    """Raise if the matrix does not look like raw integer counts."""
    if _is_sparse(matrix):
        values = np.asarray(matrix.data[:n_check])
    else:
        arr = np.asarray(matrix)
        values = arr[arr != 0].ravel()[:n_check]
    if values.size == 0:
        raise ValueError("The selected cells have no non-zero counts.")
    if np.any(values < 0):
        raise ValueError("Negative values found: this is not a raw count matrix (scaled data?).")
    if np.any(np.abs(values - np.round(values)) > 1e-3):
        raise ValueError(
            "Values are not integers, so this looks like normalized or log-transformed data. "
            "CellGemma preprocessing needs raw counts: pass the counts layer "
            "(for example layer='counts') or adata.raw."
        )


def _collapse_columns(matrix: Any, symbols: Sequence[str], target_genes: Sequence[str]) -> tuple[Any, dict[str, Any]]:
    """Map (cells x input genes) onto (cells x target genes), summing duplicate symbols."""
    target_index = {g: i for i, g in enumerate(target_genes)}
    cols, rows = [], []
    for j, sym in enumerate(symbols):
        idx = target_index.get(str(sym).strip().upper())
        if idx is not None:
            cols.append(j)
            rows.append(idx)
    if not cols:
        raise ValueError(
            "None of the input genes match the decoder gene list. CellGemma needs uppercase "
            "HGNC symbols; if your var_names are Ensembl IDs, pass gene_symbol_column."
        )
    n_in, n_out = len(symbols), len(target_genes)
    data = np.ones(len(cols), dtype=np.float32)
    if _sp is not None:
        mapper = _sp.csr_matrix((data, (cols, rows)), shape=(n_in, n_out))
        mapped = matrix @ mapper
    else:
        mapper = np.zeros((n_in, n_out), dtype=np.float32)
        mapper[cols, rows] = 1.0
        mapped = np.asarray(matrix) @ mapper
    qc = {
        "input_genes": n_in,
        "decoder_genes": n_out,
        "decoder_genes_matched": len(set(rows)),
        "decoder_gene_coverage": round(len(set(rows)) / n_out, 4),
    }
    return mapped, qc


def _row_sums(m: Any) -> np.ndarray:
    return np.asarray(m.sum(axis=1)).ravel()


def profiles_from_counts(
    counts: Any,
    gene_symbols: Sequence[str],
    decoder: str,
    *,
    mode: str = "pool",
    k: int | None = None,
    max_profiles: int | None = None,
    library_depth: float | None = None,
    seed: int = 0,
    store: AssetStore | None = None,
    id_prefix: str = "control",
    check_counts: bool = True,
) -> list[ControlProfile]:
    """Build control profiles from a raw count matrix (cells x genes).

    Args:
        counts: Dense array or scipy sparse matrix of raw counts for control cells only.
        gene_symbols: Gene symbol for each column.
        decoder: Decoder to match (sets gene list and default library depth).
        mode: ``"pool"`` = one profile from all cells; ``"micro"`` = random groups of k cells.
        k: Cells per micro-pseudobulk (default: the decoder's training k).
        max_profiles: Keep at most this many micro-pseudobulks.
        library_depth: Override the target library size S (required for l1000 / tisch).
        seed: Random seed for grouping cells.
    """
    info = decoder_info(decoder)
    store = store or AssetStore.from_env()
    genes = store.decoder(decoder).genes
    depth = library_depth or info.library_depth
    if depth is None:
        raise ValueError(
            f"Decoder {decoder!r} has no published single-cell library depth "
            f"({info.assay}). Pass library_depth=..., or build the profile yourself and use "
            "ControlProfile directly."
        )
    if check_counts:
        check_raw_counts(counts)

    mapped, qc = _collapse_columns(counts, gene_symbols, genes)
    raw_total = _row_sums(counts).sum()
    kept_total = _row_sums(mapped).sum()
    qc["fraction_counts_in_decoder_genes"] = round(float(kept_total / raw_total), 4) if raw_total else 0.0
    n_cells = mapped.shape[0]

    if mode == "pool":
        groups = [np.arange(n_cells)]
    elif mode == "micro":
        k = k or info.pseudobulk_k or 20
        if n_cells < k:
            raise ValueError(f"Need at least k={k} cells for micro-pseudobulks, got {n_cells}.")
        perm = np.random.default_rng(seed).permutation(n_cells)
        groups = [perm[i * k:(i + 1) * k] for i in range(n_cells // k)]
        if max_profiles:
            groups = groups[:max_profiles]
    else:
        raise ValueError("mode must be 'pool' or 'micro'")

    profiles = []
    for gi, idx in enumerate(groups):
        summed = np.asarray(mapped[idx].sum(axis=0)).ravel().astype(np.float64)
        lib = summed.sum()
        if lib <= 0:
            continue
        expr = np.log1p(summed / lib * depth).astype(np.float32)
        meta = dict(qc)
        meta.update(
            origin="cellgemma_kit.preprocess",
            mode=mode,
            n_cells=int(len(idx)),
            raw_library_size=float(lib),
            target_library_depth=float(depth),
            nonzero_genes=int(np.count_nonzero(expr)),
            seed=seed,
        )
        cell_id = id_prefix if mode == "pool" else f"{id_prefix}-pb{gi:03d}"
        profiles.append(ControlProfile(decoder, genes, expr, cell_id=cell_id, metadata=meta))
    if not profiles:
        raise ValueError("All pseudobulk groups had zero counts.")
    return profiles


def profiles_from_anndata(
    adata: Any,
    decoder: str,
    *,
    control_key: str | None = None,
    control_values: Sequence[str] | str | None = None,
    layer: str | None = None,
    use_raw: bool = False,
    gene_symbol_column: str | None = None,
    **kwargs: Any,
) -> list[ControlProfile]:
    """Build control profiles from an AnnData object or ``.h5ad`` path.

    Example:
        >>> profiles = profiles_from_anndata(
        ...     "screen.h5ad", "tahoe",
        ...     control_key="treatment", control_values=["DMSO"],
        ...     layer="counts", mode="micro", max_profiles=10)
    """
    if isinstance(adata, (str, bytes)) or hasattr(adata, "__fspath__"):
        import anndata as ad

        adata = ad.read_h5ad(adata)

    mask = np.ones(adata.n_obs, dtype=bool)
    if control_key is not None:
        if control_values is None:
            raise ValueError("control_values is required when control_key is set.")
        if isinstance(control_values, str):
            control_values = [control_values]
        mask = adata.obs[control_key].astype(str).isin([str(v) for v in control_values]).to_numpy()
        if not mask.any():
            raise ValueError(f"No cells where obs[{control_key!r}] is in {list(control_values)}.")

    if use_raw:
        if adata.raw is None:
            raise ValueError("use_raw=True but adata.raw is empty.")
        matrix = adata.raw.X[mask]
        var = adata.raw.var
        var_names = adata.raw.var_names
    else:
        matrix = adata.layers[layer][mask] if layer else adata.X[mask]
        var = adata.var
        var_names = adata.var_names
    symbols = list(var[gene_symbol_column].astype(str)) if gene_symbol_column else list(var_names)
    profiles = profiles_from_counts(matrix, symbols, decoder, **kwargs)
    for p in profiles:
        p.metadata.update(control_key=control_key, control_values=list(control_values or []))
    return profiles
