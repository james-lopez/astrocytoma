#!/usr/bin/env python3
"""
merge_h5ad.py -- combine several .h5ad files into one, keeping raw counts intact.

For stitching public datasets together: a grade 3 cohort from one study, grade 2
from another, normal brain as a baseline. Each input keeps its identity in
obs['batch'] so you can tell them apart (and correct for them) afterwards.

WHAT IT DOES
    - intersects genes across inputs (the only safe join: a gene missing from one
      dataset is not zero there, it is unmeasured, and filling zeros invents data)
    - refuses to merge anything that is not integer counts
    - prefixes cell names with the batch label so barcodes cannot collide
    - keeps counts in both .X and .layers['counts']

USAGE
    python3 merge_h5ad.py a.h5ad b.h5ad -o merged.h5ad
    python3 merge_h5ad.py a.h5ad b.h5ad -o merged.h5ad --labels cgga_g3 venteicher_g3
    python3 merge_h5ad.py data/*.h5ad -o merged.h5ad --inspect

    # keep the union of genes instead, filling the gaps with zeros.
    # only do this if you know the inputs used the same reference and you
    # understand that the zeros are fabricated:
    python3 merge_h5ad.py a.h5ad b.h5ad -o merged.h5ad --join outer
"""

import argparse
import os
import sys

import numpy as np
import scipy.sparse as sp


def main():
    p = argparse.ArgumentParser(description="Merge .h5ad files, preserving raw counts.")
    p.add_argument("inputs", nargs="+", help="input .h5ad files")
    p.add_argument("-o", "--output", help="output .h5ad path")
    p.add_argument("--labels", nargs="*", default=None,
                   help="batch label per input (default: the filename stem)")
    p.add_argument("--join", choices=["inner", "outer"], default="inner",
                   help="gene join: inner = shared genes only (default, safe); "
                        "outer = union, missing genes filled with fabricated zeros")
    p.add_argument("--inspect", action="store_true", help="report and exit without writing")
    p.add_argument("--allow-noninteger", action="store_true",
                   help="merge even if an input is not raw counts (not recommended)")
    args = p.parse_args()

    if not args.inspect and not args.output:
        p.error("give -o/--output, or use --inspect")
    if len(args.inputs) < 2:
        p.error("give at least two input files")

    import anndata as ad

    labels = args.labels or [os.path.splitext(os.path.basename(f))[0] for f in args.inputs]
    if len(labels) != len(args.inputs):
        p.error(f"{len(labels)} labels for {len(args.inputs)} inputs")
    if len(set(labels)) != len(labels):
        p.error("batch labels must be unique")

    adatas = []
    gene_sets = []
    problems = []

    for path, label in zip(args.inputs, labels):
        if not os.path.exists(path):
            raise SystemExit(f"not found: {path}")
        a = ad.read_h5ad(path)

        # Prefer the preserved counts layer over .X, which may have been normalized.
        if "counts" in a.layers:
            a.X = a.layers["counts"].copy()
            src = ".layers['counts']"
        else:
            src = ".X"

        sub = a.X.data[:200_000] if sp.issparse(a.X) else np.asarray(a.X).ravel()[:200_000]
        sub = sub[np.isfinite(sub)]
        integer = bool(sub.size and np.all(np.abs(sub - np.round(sub)) < 1e-8))

        print(f"\n{label}")
        print(f"  file:    {path}")
        print(f"  shape:   {a.n_obs:,} cells x {a.n_vars:,} genes   (counts from {src})")
        print(f"  integer: {'YES' if integer else 'NO'}")
        print(f"  obs:     {', '.join(map(str, a.obs.columns[:8]))}")
        if not integer:
            problems.append(label)

        a.obs["batch"] = label
        a.var_names_make_unique()
        a.obs_names_make_unique()
        # Prefix barcodes so identical barcodes from different studies stay distinct.
        a.obs_names = [f"{label}:{n}" for n in a.obs_names]
        a.layers.clear(keep_x=True)   # per-input layers are rebuilt once after concat
        a.obsm.clear()
        a.varm.clear()
        adatas.append(a)
        gene_sets.append(set(map(str, a.var_names)))

    # anndata's `join` aligns obs COLUMNS as well as genes, so an inner gene join
    # would silently drop any obs column missing from one input -- losing exactly
    # the annotation worth merging for (grade, histology, cell type). Give every
    # input the same column set first, with NA where a study did not report it.
    all_obs_cols = []
    for a in adatas:
        for c in a.obs.columns:
            if c not in all_obs_cols:
                all_obs_cols.append(c)
    for a in adatas:
        for c in all_obs_cols:
            if c not in a.obs.columns:
                a.obs[c] = np.nan
        a.obs = a.obs[all_obs_cols]

    shared = set.intersection(*gene_sets)
    union = set.union(*gene_sets)
    print(f"\ngenes: {len(shared):,} shared, {len(union):,} union")
    if len(shared) < 0.3 * min(len(g) for g in gene_sets):
        print("  WARNING: the overlap is small. The inputs probably use different gene")
        print("  identifier types (symbols vs Ensembl ids) or different references.")
        print("  Harmonize the identifiers before merging, or the result is meaningless.")
    if args.join == "inner" and len(shared) == 0:
        raise SystemExit("no shared genes; nothing to merge.")

    if problems:
        print(f"\nNot raw counts: {', '.join(problems)}")
        if not args.allow_noninteger:
            print("Refusing to merge. Pass --allow-noninteger to override.")
            return 2

    if args.inspect:
        total = sum(a.n_obs for a in adatas)
        n_genes = len(shared) if args.join == "inner" else len(union)
        print(f"\nwould produce: {total:,} cells x {n_genes:,} genes")
        print("Inspect only; nothing written.")
        return 0

    merged = ad.concat(adatas, join=args.join, label=None, index_unique=None, merge="same")

    if args.join == "outer":
        print("\nNOTE: --join outer filled unmeasured genes with zeros. Those zeros are")
        print("fabricated, not observed. Do not treat them as absence of expression.")

    if not sp.issparse(merged.X):
        merged.X = sp.csr_matrix(merged.X)
    if not problems:
        merged.X = merged.X.astype(np.int32)
    merged.layers["counts"] = merged.X.copy()
    merged.uns["merged_from"] = {l: os.path.abspath(f) for l, f in zip(labels, args.inputs)}
    merged.uns["gene_join"] = args.join
    merged.uns["raw_counts"] = not bool(problems)

    for col in merged.obs.columns:
        if merged.obs[col].dtype == object:
            merged.obs[col] = merged.obs[col].astype(str).astype("category")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    merged.write_h5ad(args.output, compression="gzip")

    print(f"\nWrote {args.output}  ({os.path.getsize(args.output) / 1e6:,.1f} MB)")
    print(f"  {merged.n_obs:,} cells x {merged.n_vars:,} genes, dtype {merged.X.dtype}")
    print(f"  cells per batch:")
    for lab, n in merged.obs["batch"].value_counts().items():
        print(f"    {lab}: {n:,}")
    print(f"  obs columns: {', '.join(map(str, merged.obs.columns))}")
    print("\n  Datasets from different studies carry batch effects that look like")
    print("  biology. Account for obs['batch'] in anything you conclude.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
