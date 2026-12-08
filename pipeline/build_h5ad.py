#!/usr/bin/env python3
"""
build_h5ad.py -- turn a public single-cell count matrix into a .h5ad with RAW COUNTS.

Written for CGGA / GEO single-cell downloads that ship as a plain text UMI count
matrix (or 10x mtx triplet) rather than AnnData.

WHY THE INTEGER CHECK MATTERS
    Many published glioma single-cell matrices are distributed as TPM or
    log2(TPM/10+1), not counts -- Smart-seq2 era datasets especially
    (e.g. GSE89567 / Venteicher). Loading those into a counts slot runs without
    error and silently produces garbage. This script refuses to write unless the
    matrix is integer-valued, and tells you when it looks pre-normalized.

USAGE
    # 1. Look before you leap -- reports shape, orientation, value type. Writes nothing.
    python3 build_h5ad.py --inspect matrix.txt

    # 2. Convert
    python3 build_h5ad.py matrix.txt -o out.h5ad

    # with clinical annotation joined onto obs
    python3 build_h5ad.py matrix.txt -o out.h5ad --clinical clinical.txt

    # 10x triplet directory (matrix.mtx + barcodes.tsv + features/genes.tsv)
    python3 build_h5ad.py path/to/filtered_matrix_dir/ -o out.h5ad

    # force orientation if auto-detection guesses wrong
    python3 build_h5ad.py matrix.txt -o out.h5ad --orient genes_x_cells

    # allow non-integer values through (you are on your own)
    python3 build_h5ad.py matrix.txt -o out.h5ad --allow-noninteger

REQUIREMENTS
    pip install anndata pandas numpy scipy
"""

import argparse
import gzip
import io
import os
import re
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

# ---------------------------------------------------------------- file sniffing

def _open_text(path):
    """Open plain or gzipped text transparently."""
    if str(path).endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def sniff_sep(path, n_lines=5):
    """Guess the column separator from the first few lines."""
    with _open_text(path) as fh:
        head = [fh.readline() for _ in range(n_lines)]
    head = [h for h in head if h]
    if not head:
        raise SystemExit(f"{path} appears to be empty.")
    counts = {sep: min(h.count(sep) for h in head) for sep in ("\t", ",", " ")}
    sep = max(counts, key=counts.get)
    if counts[sep] == 0:
        raise SystemExit(
            f"Could not find a column separator in {path}. "
            "Pass --sep explicitly (e.g. --sep $'\\t')."
        )
    return sep


# Gene symbols: HGNC-ish. Cell barcodes: long hex/ACGT runs, often with a -1 suffix.
_GENEISH = re.compile(r"^[A-Z][A-Z0-9orf.\-]{0,15}$")
_BARCODEISH = re.compile(r"^[ACGT]{12,}(-\d+)?$", re.IGNORECASE)


def _geneish_fraction(labels, n=400):
    s = [str(x) for x in labels[:n]]
    if not s:
        return 0.0
    hits = sum(1 for x in s if _GENEISH.match(x) and not _BARCODEISH.match(x))
    return hits / len(s)


def detect_orientation(index_labels, column_labels):
    """
    Return 'genes_x_cells' or 'cells_x_genes'.

    Decided by which axis looks more like gene symbols. Falls back to the
    assumption that there are more genes than cells, which holds for most
    plate-based data but NOT for large droplet datasets -- hence --orient.
    """
    idx_score = _geneish_fraction(index_labels)
    col_score = _geneish_fraction(column_labels)
    if abs(idx_score - col_score) >= 0.15:
        return "genes_x_cells" if idx_score > col_score else "cells_x_genes"
    # Ambiguous: fall back on shape.
    return "genes_x_cells" if len(index_labels) >= len(column_labels) else "cells_x_genes"


# ---------------------------------------------------------------- matrix readers

def read_dense(path, sep=None, orient=None):
    """Read a delimited text matrix. Returns (X_cells_x_genes, obs_names, var_names)."""
    sep = sep or sniff_sep(path)
    shown = {"\t": "tab", ",": "comma", " ": "space"}.get(sep, repr(sep))
    print(f"  separator: {shown}", file=sys.stderr)

    df = pd.read_csv(path, sep=sep, index_col=0, engine="c", low_memory=False)
    # Drop any all-NaN trailing column produced by a trailing separator.
    df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed: \d+$") | df.notna().any()]

    non_numeric = df.dtypes[~df.dtypes.apply(lambda d: np.issubdtype(d, np.number))]
    if len(non_numeric):
        bad = ", ".join(map(str, non_numeric.index[:5]))
        raise SystemExit(
            f"These columns are not numeric: {bad}\n"
            "An annotation column is probably mixed into the matrix. Remove it, or\n"
            "if the file is cells x genes with metadata columns, split it first."
        )

    orient = orient or detect_orientation(list(df.index), list(df.columns))
    print(f"  orientation: {orient}", file=sys.stderr)

    if orient == "genes_x_cells":
        df = df.T  # AnnData wants cells (obs) x genes (var)
    return df.to_numpy(), list(df.index.astype(str)), list(df.columns.astype(str))


def read_mtx_dir(path):
    """Read a 10x-style triplet directory. Returns (X_cells_x_genes, obs_names, var_names)."""
    from scipy.io import mmread

    files = os.listdir(path)

    def find(*cands):
        for c in cands:
            for f in files:
                if f.lower() == c or f.lower() == c + ".gz":
                    return os.path.join(path, f)
        return None

    mtx = find("matrix.mtx")
    bcs = find("barcodes.tsv", "barcodes.txt")
    fts = find("features.tsv", "genes.tsv", "features.txt", "genes.txt")
    missing = [n for n, v in [("matrix.mtx", mtx), ("barcodes", bcs), ("features/genes", fts)] if v is None]
    if missing:
        raise SystemExit(f"{path} is missing: {', '.join(missing)}")

    print(f"  reading {os.path.basename(mtx)}", file=sys.stderr)
    opener = gzip.open if mtx.endswith(".gz") else open
    with opener(mtx, "rb") as fh:
        X = mmread(fh)
    X = sp.csr_matrix(X)

    barcodes = pd.read_csv(bcs, sep="\t", header=None)[0].astype(str).tolist()
    feat = pd.read_csv(fts, sep="\t", header=None)
    genes = feat[1].astype(str).tolist() if feat.shape[1] > 1 else feat[0].astype(str).tolist()

    # 10x writes genes x cells.
    if X.shape == (len(genes), len(barcodes)):
        X = X.T.tocsr()
    elif X.shape != (len(barcodes), len(genes)):
        raise SystemExit(
            f"Shape mismatch: matrix is {X.shape}, "
            f"but found {len(barcodes)} barcodes and {len(genes)} genes."
        )
    return X, barcodes, genes


# ---------------------------------------------------------------- validation

def describe_values(X):
    """Summarize a matrix's values. Returns a dict used for the integer gate."""
    sub = X.data[:200_000] if sp.issparse(X) else np.asarray(X).ravel()[:200_000]
    sub = sub[np.isfinite(sub)]
    if sub.size == 0:
        return dict(integer=False, vmin=0.0, vmax=0.0, has_negative=False, looks_logged=False)
    frac = np.abs(sub - np.round(sub))
    integer = bool(np.all(frac < 1e-8))
    vmax = float(np.nanmax(sub))
    return dict(
        integer=integer,
        vmin=float(np.nanmin(sub)),
        vmax=vmax,
        has_negative=bool(np.nanmin(sub) < 0),
        # log1p-transformed data is non-integer and compressed into a small range
        looks_logged=(not integer) and vmax < 30,
    )


def find_knee(per_cell, lo=100, hi=60_000):
    """
    Locate the cell-calling knee: the rank where per-barcode counts fall off a
    cliff, separating real cells from empty droplets. Returns (rank, threshold).
    """
    s = np.sort(per_cell)[::-1]
    hi = min(hi, len(s) - 1)
    if hi <= lo:
        return None, None
    d = np.diff(np.log10(s[lo:hi] + 1))
    k = lo + int(np.argmin(d))
    return k, int(s[k])


def report(X, obs_names, var_names, stats):
    n_obs, n_var = X.shape
    dens = (X.nnz / (n_obs * n_var)) if sp.issparse(X) else float(np.mean(np.asarray(X) != 0))
    print(f"\n  cells (obs): {n_obs:,}")
    print(f"  genes (var): {n_var:,}")
    print(f"  nonzero:     {dens:.1%}")
    print(f"  value range: {stats['vmin']:g} to {stats['vmax']:g}")
    print(f"  integer:     {'YES' if stats['integer'] else 'NO'}")
    print(f"  first cells: {', '.join(map(str, obs_names[:3]))}")
    print(f"  first genes: {', '.join(map(str, var_names[:5]))}")

    if stats["integer"]:
        per_cell = np.asarray(X.sum(axis=1)).ravel() if sp.issparse(X) else np.asarray(X).sum(axis=1)
        print(f"  counts/cell: median {np.median(per_cell):,.0f}, "
              f"min {per_cell.min():,.0f}, max {per_cell.max():,.0f}")

        # An unfiltered Cell Ranger matrix holds every droplet barcode, almost all
        # of them empty. Loading those swamps the real cells with noise.
        if np.median(per_cell) < 100 and n_obs > 50_000:
            rank, thresh = find_knee(per_cell)
            print("\n  " + "=" * 68)
            print("  THIS LOOKS LIKE AN UNFILTERED MATRIX (every droplet barcode).")
            print(f"  Median counts per barcode is {np.median(per_cell):,.0f}, so most of these")
            print("  {:,} barcodes are empty droplets, not cells.".format(n_obs))
            if rank:
                n_pass = int((per_cell >= thresh).sum())
                frac = 100 * per_cell[per_cell >= thresh].sum() / max(per_cell.sum(), 1)
                print(f"\n  The count cliff sits near rank {rank:,} (about {thresh:,} counts).")
                print(f"  A floor of {thresh:,} keeps {n_pass:,} barcodes holding {frac:.0f}% of all reads.")
                print(f"\n  Filter with:  --min-counts {thresh} --min-genes 200")
            print("  " + "=" * 68)
        elif np.median(per_cell) < 200:
            print("\n  NOTE: median counts per cell is low. Check this is really a count matrix.")
    else:
        print("\n  " + "=" * 68)
        print("  THIS IS NOT A RAW COUNT MATRIX.")
        if stats["has_negative"]:
            print("  Negative values present: this is scaled/centered data.")
        elif stats["looks_logged"]:
            print("  Non-integer with a small max: this looks like log2(TPM/10+1) or log1p.")
        else:
            print("  Non-integer values: this looks like TPM, CPM, FPKM or RPKM.")
        print("  Normalized values cannot be turned back into counts. Loading this into")
        print("  a counts slot will run without error and produce meaningless results.")
        print("  Find a UMI count matrix, or realign the FASTQs.")
        print("  " + "=" * 68)


# ---------------------------------------------------------------- metadata

_WELLISH = re.compile(r"^[A-P]\d{1,2}$", re.IGNORECASE)   # plate wells: A01, H12
_PLATEISH = re.compile(r"^P\d{1,3}$", re.IGNORECASE)      # plate ids: P1, P12


def guess_sample_id(barcode, regex=None):
    """
    Pull a sample/patient id off a cell barcode.

    Strategy: split on _ . - then drop trailing tokens that are the per-cell part
    (an ACGT barcode, a plate id, a well position). What remains is the sample.

      CGGA_P01_R1_ACGTACGTACGTACGT -> CGGA_P01_R1
      MGH107neg_P1_A01             -> MGH107neg
      BT1234-ACGTACGTACGTAC-1      -> BT1234
      AAACCTGAGAAACCAT-1           -> unknown  (no sample in the barcode)

    Barcode conventions vary a lot between datasets, so check the printed
    summary. If it guesses wrong, pass --sample-regex with one capture group.
    """
    s = str(barcode)
    if regex is not None:
        m = re.search(regex, s)
        return m.group(1) if m and m.lastindex else "unknown"

    tokens = [t for t in re.split(r"[_.\-]", s) if t]
    while tokens and (
        _BARCODEISH.match(tokens[-1])
        or _WELLISH.match(tokens[-1])
        or _PLATEISH.match(tokens[-1])
        or tokens[-1].isdigit()
    ):
        tokens.pop()
    return "_".join(tokens) if tokens else "unknown"


def attach_cell_meta(adata, path, sep=None):
    """
    Join a PER-CELL metadata table onto obs, matching on the cell barcode.

    This is what seurat_to_mtx.R writes as cell_metadata.tsv: the author's own
    cell type calls, cluster labels and QC columns, which are usually the most
    valuable part of a published object.
    """
    sep = sep or sniff_sep(path)
    cm = pd.read_csv(path, sep=sep, low_memory=False)
    print(f"  cell metadata: {cm.shape[0]:,} rows x {cm.shape[1]} cols", file=sys.stderr)

    key = "cell" if "cell" in cm.columns else cm.columns[0]
    print(f"  matching barcodes on column: {key}", file=sys.stderr)
    cm[key] = cm[key].astype(str)
    cm = cm.drop_duplicates(subset=[key]).set_index(key)

    hit = adata.obs_names.isin(cm.index)
    print(f"  matched {int(hit.sum()):,} of {adata.n_obs:,} cells", file=sys.stderr)
    if not hit.any():
        print("  WARNING: no barcodes matched; leaving obs unchanged.", file=sys.stderr)
        print(f"  h5ad barcodes: {adata.obs_names[:3].tolist()}", file=sys.stderr)
        print(f"  table barcodes: {cm.index[:3].tolist()}", file=sys.stderr)
        return adata

    aligned = cm.reindex(adata.obs_names)
    for col in aligned.columns:
        name = str(col)
        if name in adata.obs.columns:
            name = f"{name}_meta"
        adata.obs[name] = aligned[col].values
    return adata


def attach_clinical(adata, path, sep=None, on=None):
    """Join a clinical table onto adata.obs, matching on a sample id column."""
    sep = sep or sniff_sep(path)
    cl = pd.read_csv(path, sep=sep, low_memory=False)
    print(f"  clinical table: {cl.shape[0]} rows x {cl.shape[1]} cols", file=sys.stderr)
    print(f"  columns: {', '.join(map(str, cl.columns[:12]))}", file=sys.stderr)

    if on is None:
        for cand in ("CGGA_ID", "sample", "Sample", "sample_id", "SampleID",
                     "patient", "Patient", "patient_id", "ID", "id", "case", "Case"):
            if cand in cl.columns:
                on = cand
                break
    if on is None:
        on = cl.columns[0]
        print(f"  no obvious id column; using the first one: {on}", file=sys.stderr)
    else:
        print(f"  joining on: {on}", file=sys.stderr)

    cl[on] = cl[on].astype(str)
    cl = cl.drop_duplicates(subset=[on]).set_index(on)

    joined = adata.obs["sample_id"].astype(str).map(lambda s: s if s in cl.index else None)
    n_hit = int(joined.notna().sum())
    print(f"  matched {n_hit:,} of {adata.n_obs:,} cells to a clinical row", file=sys.stderr)
    if n_hit == 0:
        print("  WARNING: no cells matched. Check --clinical-on, or the sample ids in the barcodes.",
              file=sys.stderr)
        print(f"  barcode-derived ids look like: {adata.obs['sample_id'].unique()[:5].tolist()}",
              file=sys.stderr)
        print(f"  clinical ids look like: {cl.index[:5].tolist()}", file=sys.stderr)
        return adata

    aligned = cl.reindex(joined.values)
    aligned.index = adata.obs_names
    for col in aligned.columns:
        adata.obs[str(col)] = aligned[col].values
    return adata


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(
        description="Build a .h5ad with raw counts from a public count matrix.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Run with --inspect first. It writes nothing and tells you what you have.",
    )
    p.add_argument("input", help="count matrix file, or a 10x triplet directory")
    p.add_argument("-o", "--output", help="output .h5ad path")
    p.add_argument("--inspect", action="store_true", help="report and exit without writing")
    p.add_argument("--sep", default=None, help="column separator (default: auto-detect)")
    p.add_argument("--orient", choices=["genes_x_cells", "cells_x_genes"], default=None,
                   help="override orientation auto-detection")
    p.add_argument("--cell-meta", default=None,
                   help="per-cell metadata table keyed on cell barcode "
                        "(e.g. cell_metadata.tsv from seurat_to_mtx.R)")
    p.add_argument("--cell-meta-sep", default=None, help="separator for the per-cell table")
    p.add_argument("--clinical", default=None, help="clinical annotation table to join onto obs")
    p.add_argument("--clinical-sep", default=None, help="separator for the clinical table")
    p.add_argument("--clinical-on", default=None, help="id column in the clinical table")
    p.add_argument("--label", default=None, help="value for obs['dataset'], e.g. CGGA_STRT")
    p.add_argument("--sample-regex", default=None,
                   help="regex with one capture group to pull the sample id out of each barcode, "
                        r"e.g. '^([^_]+_[^_]+)' -- overrides the built-in guess")
    p.add_argument("--min-counts", type=int, default=0,
                   help="drop barcodes with fewer than N total counts (cell calling). "
                        "Required for unfiltered Cell Ranger matrices; --inspect suggests a value")
    p.add_argument("--min-genes", type=int, default=0,
                   help="drop barcodes expressing fewer than N genes")
    p.add_argument("--min-cells", type=int, default=0,
                   help="drop genes detected in fewer than N cells")
    p.add_argument("--allow-noninteger", action="store_true",
                   help="write even if values are not raw counts (not recommended)")
    args = p.parse_args()

    if not args.inspect and not args.output:
        p.error("give -o/--output, or use --inspect")
    if not os.path.exists(args.input):
        raise SystemExit(f"not found: {args.input}")

    print(f"\nReading {args.input}", file=sys.stderr)
    if os.path.isdir(args.input):
        X, obs_names, var_names = read_mtx_dir(args.input)
    else:
        X, obs_names, var_names = read_dense(args.input, sep=args.sep, orient=args.orient)

    stats = describe_values(X)
    report(X, obs_names, var_names, stats)

    if args.inspect:
        print("\nInspect only; nothing written.")
        return 0 if stats["integer"] else 2

    if not stats["integer"] and not args.allow_noninteger:
        print("\nRefusing to write. Pass --allow-noninteger to override.")
        return 2

    # ---- cell calling / gene filtering, before anything else is built --------
    if args.min_counts or args.min_genes or args.min_cells:
        Xf = sp.csr_matrix(X) if not sp.issparse(X) else X.tocsr()
        n0, g0 = Xf.shape
        keep = np.ones(n0, dtype=bool)
        if args.min_counts:
            keep &= np.asarray(Xf.sum(axis=1)).ravel() >= args.min_counts
        if args.min_genes:
            keep &= np.asarray((Xf > 0).sum(axis=1)).ravel() >= args.min_genes
        if not keep.any():
            raise SystemExit("every barcode was filtered out; lower --min-counts/--min-genes.")
        Xf = Xf[keep]
        obs_names = [o for o, k in zip(obs_names, keep) if k]
        print(f"\n  cell filter: {n0:,} -> {int(keep.sum()):,} barcodes "
              f"({100 * keep.sum() / n0:.2f}% kept)", file=sys.stderr)

        if args.min_cells:
            gkeep = np.asarray((Xf > 0).sum(axis=0)).ravel() >= args.min_cells
            if not gkeep.any():
                raise SystemExit("every gene was filtered out; lower --min-cells.")
            Xf = Xf[:, gkeep]
            var_names = [v for v, k in zip(var_names, gkeep) if k]
            print(f"  gene filter: {g0:,} -> {int(gkeep.sum()):,} genes", file=sys.stderr)

        X = Xf
        per_cell = np.asarray(X.sum(axis=1)).ravel()
        print(f"  after filtering, counts/cell: median {np.median(per_cell):,.0f}, "
              f"min {per_cell.min():,.0f}, max {per_cell.max():,.0f}", file=sys.stderr)

    import anndata as ad

    # Densify only if it is actually sparse enough to be worth it.
    if not sp.issparse(X):
        frac_nonzero = float(np.mean(np.asarray(X) != 0))
        if frac_nonzero < 0.5:
            X = sp.csr_matrix(X)

    dtype = np.int32 if stats["integer"] and stats["vmax"] < 2**31 - 1 else np.float32
    X = X.astype(dtype)

    var = pd.DataFrame(index=pd.Index([str(v) for v in var_names], name=None))
    obs = pd.DataFrame(index=pd.Index([str(o) for o in obs_names], name=None))

    def make_unique(names):
        """anndata's convention: first occurrence kept as-is, repeats get -1, -2, ..."""
        seen, out, n_dup = {}, [], 0
        for nm in names:
            if nm in seen:
                seen[nm] += 1
                out.append(f"{nm}-{seen[nm]}")
                n_dup += 1
            else:
                seen[nm] = 0
                out.append(nm)
        return out, n_dup

    var.index, n_dup_var = (lambda t: (pd.Index(t[0]), t[1]))(make_unique(list(var.index)))
    obs.index, n_dup_obs = (lambda t: (pd.Index(t[0]), t[1]))(make_unique(list(obs.index)))
    if n_dup_var:
        print(f"  {n_dup_var} duplicate gene names; repeats suffixed -1, -2, ...", file=sys.stderr)
    if n_dup_obs:
        print(f"  {n_dup_obs} duplicate cell names; repeats suffixed -1, -2, ...", file=sys.stderr)

    obs["sample_id"] = [guess_sample_id(b, args.sample_regex) for b in obs.index]
    # Plain 10x barcodes (AAACCCAAGAAACTGT-1) carry no sample prefix, so the guess
    # is useless. Fall back to --label, which is the sample identity in that case.
    if args.label and (obs["sample_id"] == "unknown").all():
        obs["sample_id"] = args.label
        print(f"  barcodes carry no sample prefix; using --label for sample_id", file=sys.stderr)
    n_samples = obs["sample_id"].nunique()
    print(f"  sample ids from barcodes: {n_samples} distinct "
          f"({', '.join(obs['sample_id'].unique()[:5])}{'...' if n_samples > 5 else ''})",
          file=sys.stderr)
    if args.label:
        obs["dataset"] = args.label

    adata = ad.AnnData(X=X, obs=obs, var=var)

    # Keep an untouched copy of the counts so normalizing .X later cannot destroy them.
    adata.layers["counts"] = adata.X.copy()
    adata.uns["source_file"] = os.path.abspath(args.input)
    adata.uns["raw_counts"] = True

    if args.cell_meta:
        adata = attach_cell_meta(adata, args.cell_meta, sep=args.cell_meta_sep)
    if args.clinical:
        adata = attach_clinical(adata, args.clinical, sep=args.clinical_sep, on=args.clinical_on)

    for col in adata.obs.columns:
        if adata.obs[col].dtype == object:
            adata.obs[col] = adata.obs[col].astype(str).astype("category")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    adata.write_h5ad(args.output, compression="gzip")
    size_mb = os.path.getsize(args.output) / 1e6

    print(f"\nWrote {args.output}  ({size_mb:,.1f} MB)")
    print(f"  {adata.n_obs:,} cells x {adata.n_vars:,} genes, dtype {adata.X.dtype}")
    print(f"  raw counts in .X and in .layers['counts']")
    print(f"  obs columns: {', '.join(adata.obs.columns)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
