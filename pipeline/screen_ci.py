#!/usr/bin/env python3
"""Local CI pipeline and human-readable HTML report generator for CellGemma screens.

Commands:
    # 1. Pre-flight check BEFORE spending GPU time
    .venv/bin/python pipeline/screen_ci.py preflight \
        --control controls/g3_idh_donor24_wholecell.json \
        --panel panels/idh1_panel_0.5uM.csv

    # 2. End-to-end run: preflight -> resumable screen -> QC + report.html
    .venv/bin/python pipeline/screen_ci.py run \
        --control controls/g3_idh_donor24_wholecell.json \
        --panel panels/idh1_panel_0.5uM.csv \
        --out runs/idh1_run --replicates 3 --max-new-tokens 1024 --open

    # 3. Analyze ANY completed screen or web-app job and build report.html
    .venv/bin/python pipeline/screen_ci.py report \
        runs/idh1_run --open
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AXES = Path(__file__).resolve().parent / "idh1_axes.json"

# Housekeeping / assay-drift genes that commonly dominate generic or snRNA->whole-cell responses
GENERIC_EXACT = {
    "HSP90AB1", "HSP90AA1", "HSP90B1", "HSPA8", "HSPA5", "HSPD1",
    "EEF1A1", "EEF2", "EIF1", "EIF3A", "EIF4A1", "EIF4A2", "EIF4G1", "EIF4G2",
    "NCL", "NPM1", "SET", "TPT1", "TMSB10", "TMSB4X", "PTMA",
    "HNRNPA1", "HNRNPH1", "HNRNPU", "HNRNPA2B1", "PABPC1", "PABPN1",
    "ACTB", "ACTG1", "GAPDH", "FTL", "FTH1", "UBC", "RACK1", "NAP1L1",
}

NORMAL_BRAIN_MARKERS = {
    "neurons": ["NRXN1", "SYT1", "SNAP25", "RBFOX3", "NLGN1", "DLGAP1", "GRIA4"],
    "oligodendrocytes": ["MBP", "PLP1", "MOG", "MAG", "MOBP"],
    "microglia_immune": ["PTPRC", "C1QA", "C1QB", "CSF1R", "CD74", "TYROBP"],
    "glioma_malignant": ["SOX2", "OLIG1", "OLIG2", "PDGFRA", "EGFR", "PTPRZ1", "NES", "MKI67", "TOP2A"],
}


def is_generic_gene(gene: str) -> bool:
    g = gene.upper()
    return (
        g in GENERIC_EXACT
        or g.startswith("RPS")
        or g.startswith("RPL")
        or g.startswith("MT-")
    )


@dataclass
class GateResult:
    id: str
    stage: str          # "preflight" | "postflight"
    name: str
    status: str         # "PASS" | "WARN" | "FAIL"
    summary: str
    detail: str
    metrics: dict[str, Any]


# ------------------------------------------------------------------ loading helpers

def load_axes(path: Path = DEFAULT_AXES) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_control_path(spec: str | None, job_dir: Path | None = None) -> Path | None:
    if spec:
        p = Path(spec)
        if p.is_file():
            return p
        cand = ROOT / "data" / "controls" / (spec if spec.endswith(".json") else f"{spec}.json")
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"Control profile not found: {spec}")
    if job_dir:
        req_file = job_dir / "request.json"
        if req_file.is_file():
            req = json.loads(req_file.read_text(encoding="utf-8"))
            cid = (req.get("control") or {}).get("control_id")
            if cid:
                cand = ROOT / "data" / "controls" / f"{Path(cid).name}.json"
                if cand.is_file():
                    return cand
    return None


def load_control_profile(control_spec: str, store: Any = None):
    from cellgemma_kit.controls import ControlProfile, bundled_control
    from cellgemma_kit.hub import AssetStore

    store = store or AssetStore.from_env()
    if ":" in control_spec and not Path(control_spec).exists():
        dec, idx = control_spec.split(":", 1)
        return bundled_control(store, dec, int(idx))
    path = resolve_control_path(control_spec)
    assert path is not None
    return ControlProfile.load(path, store=store)


def load_panel_rows(panel_path: Path | None, job_dir: Path | None = None) -> list[dict[str, Any]]:
    if panel_path:
        from cellgemma_kit.screen import read_perturbation_csv
        return read_perturbation_csv(panel_path)
    if job_dir and (job_dir / "request.json").is_file():
        req = json.loads((job_dir / "request.json").read_text(encoding="utf-8"))
        return req.get("perturbations") or []
    return []


# ------------------------------------------------------------------ pre-flight gates

def run_preflight(
    control_profile: Any | None,
    panel_rows: list[dict[str, Any]],
    axes_cfg: dict[str, Any],
    store: Any = None,
) -> list[GateResult]:
    from cellgemma_kit.hub import AssetStore

    store = store or AssetStore.from_env()
    gates: list[GateResult] = []

    if control_profile is None:
        gates.append(GateResult(
            id="P0", stage="preflight", name="Control profile available",
            status="WARN",
            summary="Control JSON was not found; skipped baseline assay & expression checks.",
            detail="Pass --control <profile.json> to run baseline assay compatibility checks.",
            metrics={},
        ))
    else:
        genes = [g.upper() for g in control_profile.genes]
        expr = np.asarray(control_profile.expression, dtype=np.float32)
        order = np.argsort(expr)[::-1]
        ranks = {genes[idx]: rank + 1 for rank, idx in enumerate(order)}
        expr_map = {genes[i]: float(expr[i]) for i in range(len(genes))}
        top1000 = {genes[i] for i in order[:1000] if expr[i] > 0}
        meta = control_profile.metadata or {}

        # P1: Assay compatibility (whole-cell vs snRNA-seq check against decoder reference)
        ribo_ranks = [ranks[g] for g in genes if (g.startswith("RPS") or g.startswith("RPL")) and expr_map[g] > 0]
        mt_ranks = [ranks[g] for g in genes if g.startswith("MT-") and expr_map[g] > 0]
        med_ribo = float(np.median(ribo_ranks)) if ribo_ranks else float(len(genes))
        med_mt = float(np.median(mt_ranks)) if mt_ranks else float(len(genes))

        ref_overlap = None
        try:
            bundled = store.controls()
            if control_profile.decoder in bundled:
                b = bundled[control_profile.decoder]
                b_genes = [g.upper() for g in b["genes"]]
                b_expr = np.asarray(b["cells"][0]["expression"], dtype=np.float32)
                b_top1000 = {b_genes[i] for i in np.argsort(b_expr)[::-1][:1000] if b_expr[i] > 0}
                ref_overlap = len(top1000 & b_top1000)
        except Exception:
            ref_overlap = None

        if control_profile.decoder in ("tahoe", "sciplex", "emeraldbay"):
            if med_ribo > 2500 or med_mt > 3000:
                p1_status = "FAIL"
                p1_summary = (
                    f"Assay mismatch: control looks like single-nucleus (snRNA-seq) or cytoplasmic-depleted RNA, "
                    f"not whole-cell scRNA-seq required by '{control_profile.decoder}'."
                )
                p1_detail = (
                    f"Median ribosomal (RPS/RPL) rank is {med_ribo:,.0f} and mitochondrial (MT-) rank is {med_mt:,.0f} "
                    f"(whole-cell profiles sit under ~1,500). Top-1,000 overlap with the A549 reference is {ref_overlap}/1,000. "
                    f"CellGemma will spend its output budget pushing cytoplasmic genes UP and nuclear genes DOWN instead of modeling drug effects."
                )
            elif med_ribo > 1500 or med_mt > 1500:
                p1_status = "WARN"
                p1_summary = f"Cytoplasmic markers are somewhat depleted vs '{control_profile.decoder}' whole-cell reference."
                p1_detail = (
                    f"Median ribosomal rank {med_ribo:,.0f}, MT rank {med_mt:,.0f} (top-1,000 overlap with A549 lung ref: {ref_overlap}/1,000). "
                    f"Verify this control is whole-cell scRNA-seq and inspect background-subtracted genes."
                )
            else:
                p1_status = "PASS"
                p1_summary = f"Whole-cell cytoplasmic profile matches '{control_profile.decoder}' assay expectations."
                p1_detail = (
                    f"Median ribosomal (RPS/RPL) rank {med_ribo:,.0f}, mitochondrial (MT-) rank {med_mt:,.0f} "
                    f"(both strongly cytoplasmic; top-1,000 tissue overlap with A549 lung reference: {ref_overlap}/1,000)."
                )
        else:
            p1_status = "PASS"
            p1_summary = f"Control loaded for decoder '{control_profile.decoder}'."
            p1_detail = f"Median ribosomal rank {med_ribo:,.0f}, MT rank {med_mt:,.0f}."

        gates.append(GateResult(
            id="P1", stage="preflight", name="Assay & cytoplasmic match",
            status=p1_status, summary=p1_summary, detail=p1_detail,
            metrics={
                "decoder": control_profile.decoder,
                "median_ribo_rank": round(med_ribo, 1),
                "median_mt_rank": round(med_mt, 1),
                "top1000_overlap_with_ref": ref_overlap,
                "top10_genes": [genes[i] for i in order[:10]],
            },
        ))

        # P2: Brain tissue purity (normal neurons/oligos/immune vs malignant glioma)
        group_medians = {}
        for grp, glist in NORMAL_BRAIN_MARKERS.items():
            rs = [ranks[g] for g in glist if g in ranks and expr_map[g] > 0]
            group_medians[grp] = round(float(np.median(rs)), 1) if rs else None

        neuron_med = group_medians.get("neurons") or 99999
        glioma_med = group_medians.get("glioma_malignant") or 99999
        top20_neurons = [g for g in [genes[i] for i in order[:30]] if g in set(NORMAL_BRAIN_MARKERS["neurons"])]
        if neuron_med < 1000 and neuron_med < glioma_med:
            p2_status = "WARN"
            p2_summary = "Control pools normal brain tissue (neurons/glia) with tumor cells."
            p2_detail = (
                f"Neuronal markers sit much higher (median rank {neuron_med:,.0f}; e.g. {', '.join(top20_neurons) or 'SYT1/NRXN1'}) "
                f"than glioma stem/cycling markers (median rank {glioma_med:,.0f}). Subset to malignant tumor cells before building "
                f"the control profile so drug responses aren't diluted by normal brain."
            )
        else:
            p2_status = "PASS"
            p2_summary = "No heavy neuronal contamination detected in top expressed genes."
            p2_detail = f"Median marker ranks — glioma: {glioma_med:,.0f}, neurons: {neuron_med:,.0f}."

        gates.append(GateResult(
            id="P2", stage="preflight", name="Malignant cell purity",
            status=p2_status, summary=p2_summary, detail=p2_detail,
            metrics={"marker_median_ranks": group_medians, "n_cells": meta.get("n_cells")},
        ))

        # P3: Decoder gene coverage
        cov = meta.get("decoder_gene_coverage")
        if cov is None:
            cov = float(np.count_nonzero(expr) / max(len(expr), 1))
        if cov < 0.70:
            p3_status = "FAIL"
            p3_summary = f"Low decoder gene coverage ({cov:.1%}, want >= 70%)."
            p3_detail = "Usually indicates Ensembl IDs instead of HGNC symbols or a tiny targeted gene panel."
        else:
            p3_status = "PASS"
            p3_summary = f"Decoder gene coverage is {cov:.1%} ({meta.get('decoder_genes_matched', np.count_nonzero(expr)):,}/{len(genes):,} genes)."
            p3_detail = f"Non-zero genes in control: {int(np.count_nonzero(expr)):,}."
        gates.append(GateResult(
            id="P3", stage="preflight", name="Decoder gene coverage",
            status=p3_status, summary=p3_summary, detail=p3_detail,
            metrics={"coverage": round(float(cov), 4), "nonzero_genes": int(np.count_nonzero(expr))},
        ))

        # P5: Axis & target expressibility
        axis_cov: dict[str, Any] = {}
        missing_targets = []
        for ax in axes_cfg.get("axes", []):
            ax_genes = [g.upper() for g in ax["genes"]]
            in_dec = [g for g in ax_genes if g in expr_map]
            in_top3000 = [g for g in in_dec if ranks.get(g, 99999) <= 3000]
            expressed = [g for g in in_dec if expr_map[g] > 0]
            axis_cov[ax["id"]] = {
                "label": ax["label"],
                "total": len(ax_genes),
                "in_decoder": len(in_dec),
                "expressed": len(expressed),
                "in_top3000": len(in_top3000),
                "gene_ranks": {g: ranks.get(g) for g in in_dec},
            }
            if ax["id"] == "met_signaling" and ranks.get("MET", 99999) > 8000:
                missing_targets.append(f"MET (rank {ranks.get('MET', 'absent'):,})")
            if ax["id"] == "proliferation" and len(in_top3000) == 0:
                missing_targets.append("Proliferation markers (MKI67/TOP2A buried past rank 3,000)")

        if missing_targets:
            p5_status = "WARN"
            p5_summary = f"Some target pathways are barely expressed in this control: {'; '.join(missing_targets)}."
            p5_detail = (
                "If a gene is near-zero in the unperturbed control (like MET in a non-fusion tumor), a drug inhibiting it "
                "cannot show a pathway-specific drop. Focus interpretation on axes expressed in the control."
            )
        else:
            p5_status = "PASS"
            p5_summary = "Pre-registered readout axes are present and expressed in the control profile."
            p5_detail = f"Checked {len(axis_cov)} biological axes."
        gates.append(GateResult(
            id="P5", stage="preflight", name="Target & axis expressibility",
            status=p5_status, summary=p5_summary, detail=p5_detail,
            metrics={"axes": axis_cov},
        ))

    # P4: Panel & SMILES validation
    if panel_rows:
        bad_smiles = []
        non_canon = []
        seen_smiles: dict[str, list[str]] = {}
        drug_names_lower = set()
        concs = set()
        try:
            from rdkit import Chem
        except ImportError:
            Chem = None

        for row in panel_rows:
            rtype = (row.get("type") or "drug").lower()
            name = row.get("name") or row.get("id") or "?"
            drug_names_lower.add(name.lower())
            if rtype == "drug":
                smi = (row.get("smiles") or "").strip()
                concs.add(f"{row.get('concentration', '')} {row.get('unit', 'uM')}".strip())
                if not smi:
                    bad_smiles.append(f"{name}: missing SMILES")
                elif Chem is not None:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is None:
                        bad_smiles.append(f"{name}: invalid SMILES")
                    else:
                        canon = Chem.MolToSmiles(mol)
                        if canon != smi:
                            non_canon.append(name)
                        seen_smiles.setdefault(canon, []).append(name)
                else:
                    seen_smiles.setdefault(smi, []).append(name)

        dupes = [names for names in seen_smiles.values() if len(names) > 1]
        pos_hits = sorted(drug_names_lower & set(axes_cfg.get("positive_control_drugs", [])))
        neg_hits = sorted(drug_names_lower & set(axes_cfg.get("negative_control_drugs", [])))

        if bad_smiles:
            p4_status = "FAIL"
            p4_summary = f"{len(bad_smiles)} invalid/missing SMILES in panel."
            p4_detail = "; ".join(bad_smiles)
        elif not pos_hits or non_canon or dupes:
            p4_status = "WARN"
            notes = []
            if not pos_hits:
                notes.append("No positive calibration control (e.g. Panobinostat or Bortezomib) in panel to verify model responsiveness.")
            if not neg_hits:
                notes.append("No negative/off-target comparator in panel.")
            if non_canon:
                notes.append(f"Non-canonical RDKit SMILES: {', '.join(non_canon)}.")
            if dupes:
                notes.append(f"Duplicate molecules: {dupes}.")
            p4_summary = " ".join(notes)
            p4_detail = f"{len(panel_rows)} perturbations; concentrations: {', '.join(sorted(concs))}."
        else:
            p4_status = "PASS"
            p4_summary = f"All {len(panel_rows)} SMILES are valid RDKit-canonical; calibration controls present ({', '.join(pos_hits)})."
            p4_detail = f"Negative/off-target comparators: {', '.join(neg_hits) or 'none'}."

        gates.append(GateResult(
            id="P4", stage="preflight", name="Drug panel & SMILES check",
            status=p4_status, summary=p4_summary, detail=p4_detail,
            metrics={
                "n_perturbations": len(panel_rows),
                "positive_controls": pos_hits,
                "negative_controls": neg_hits,
                "concentrations": sorted(concs),
                "duplicate_molecules": dupes,
            },
        ))

    gates.sort(key=lambda g: g.id)
    return gates


# ------------------------------------------------------------------ post-flight QC + analysis

def analyze_screen(
    job_dir: Path,
    axes_cfg: dict[str, Any],
    control_path: Path | None = None,
) -> dict[str, Any]:
    from cellgemma_kit.hub import AssetStore
    from cellgemma_kit.screen import load_vectors

    job_dir = Path(job_dir).resolve()
    prov = json.loads((job_dir / "provenance.json").read_text(encoding="utf-8")) if (job_dir / "provenance.json").is_file() else {}
    req = json.loads((job_dir / "request.json").read_text(encoding="utf-8")) if (job_dir / "request.json").is_file() else {}

    rows = []
    if (job_dir / "rows.jsonl").is_file():
        rows = [json.loads(line) for line in (job_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    elif (job_dir / "summary.csv").is_file():
        with open(job_dir / "summary.csv", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    if not rows:
        raise FileNotFoundError(f"No rows.jsonl or summary.csv found in {job_dir}")

    reps = []
    if (job_dir / "replicates.jsonl").is_file():
        reps = [json.loads(line) for line in (job_dir / "replicates.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    # Resolve control for pre-flight diagnostics
    store = AssetStore.from_env()
    resolved_ctl = resolve_control_path(str(control_path) if control_path else None, job_dir=job_dir)
    control_profile = None
    if resolved_ctl is not None:
        from cellgemma_kit.controls import ControlProfile
        control_profile = ControlProfile.load(resolved_ctl, store=store)
    elif prov.get("decoder") in ("tahoe", "k562") and (req.get("control") or {}).get("control_id") is None:
        from cellgemma_kit.controls import bundled_control
        b_idx = int((req.get("control") or {}).get("bundled_cell") or 0)
        control_profile = bundled_control(store, prov["decoder"], b_idx)

    panel_rows = load_panel_rows(None, job_dir=job_dir)
    preflight_gates = run_preflight(control_profile, panel_rows, axes_cfg, store=store)

    # Load full 19,720-gene vectors if available
    has_vectors = (job_dir / "vectors").is_dir() and any((job_dir / "vectors").glob("chunk_*.npz"))
    vec_ids: list[str] = []
    vec_genes: list[str] = []
    mean_res: np.ndarray | None = None
    mean_lfc: np.ndarray | None = None
    sd_lfc: np.ndarray | None = None
    specific_res: np.ndarray | None = None
    pairwise_corr_median: float | None = None

    if has_vectors:
        vec_ids, vec_genes, mean_res = load_vectors(job_dir, field="mean_residual")
        _, _, mean_lfc = load_vectors(job_dir, field="mean_lfc")
        _, _, sd_lfc = load_vectors(job_dir, field="sd_lfc")
        vec_genes = [g.upper() for g in vec_genes]
        # Background-subtracted drug-specific residual: subtract the pan-screen median across drugs
        pan_drug_median = np.median(mean_res, axis=0, keepdims=True)
        specific_res = mean_res - pan_drug_median

        # Pairwise correlation of raw residuals across drugs (detects generic/shared drift)
        if mean_res.shape[0] >= 2:
            corrs = []
            for i in range(mean_res.shape[0]):
                vi = mean_res[i]
                ni = float(np.linalg.norm(vi))
                if ni == 0:
                    continue
                for j in range(i + 1, mean_res.shape[0]):
                    vj = mean_res[j]
                    nj = float(np.linalg.norm(vj))
                    if nj == 0:
                        continue
                    corrs.append(float(np.dot(vi, vj) / (ni * nj)))
            if corrs:
                pairwise_corr_median = float(np.median(corrs))

    # Post-flight QC gates
    postflight_gates: list[GateResult] = []
    overlaps = [float(r["replicate_overlap_top50"]) for r in rows if r.get("replicate_overlap_top50") not in (None, "")]
    truncs = [float(r["frac_truncated"]) for r in rows if r.get("frac_truncated") not in (None, "")]
    max_tokens = (prov.get("sampling") or {}).get("max_new_tokens") or (req.get("sampling") or {}).get("max_new_tokens")

    med_overlap = float(np.median(overlaps)) if overlaps else 0.0
    max_overlap = float(np.max(overlaps)) if overlaps else 0.0
    n_low_overlap = sum(1 for v in overlaps if v < 0.35)
    n_noise = sum(1 for v in overlaps if v < 0.15)

    # Q1: Replicate agreement (accounting for negative/inactive drugs in a mixed panel)
    pos_controls = set(axes_cfg.get("positive_control_drugs", []))
    pos_overlaps = [
        float(r.get("replicate_overlap_top50") or 0.0)
        for r in rows
        if r.get("replicate_overlap_top50") is not None
        and any(pc in (r.get("label") or r.get("id") or "").lower() for pc in pos_controls)
    ]
    med_pos_overlap = float(np.median(pos_overlaps)) if pos_overlaps else None
    n_consistent_25 = sum(1 for v in overlaps if v >= 0.25)

    if not overlaps:
        q1_status = "WARN"
        q1_summary = "Single replicate per drug; consistency could not be measured."
    elif (med_overlap >= 0.30) or (med_pos_overlap is not None and med_pos_overlap >= 0.30 and n_consistent_25 >= 2):
        q1_status = "PASS"
        if med_pos_overlap is not None and med_overlap < 0.30:
            q1_summary = (
                f"Active/calibration drugs agreed well (calibration median {med_pos_overlap:.2f}, max {max_overlap:.2f}; "
                f"overall panel median {med_overlap:.2f})."
            )
        else:
            q1_summary = f"Strong replicate agreement (median top-50 overlap {med_overlap:.2f}, max {max_overlap:.2f})."
    elif max_overlap >= 0.25 and n_consistent_25 >= 2 and med_overlap >= 0.15:
        q1_status = "WARN"
        q1_summary = (
            f"Mixed replicate agreement (median top-50 overlap {med_overlap:.2f}, max {max_overlap:.2f}; "
            f"{n_consistent_25}/{len(overlaps)} drugs >= 0.25)."
        )
    else:
        q1_status = "FAIL"
        q1_summary = f"Replicate agreement is too low (median top-50 overlap {med_overlap:.2f}, max {max_overlap:.2f})."

    postflight_gates.append(GateResult(
        id="Q1", stage="postflight", name="Replicate self-consistency",
        status=q1_status, summary=q1_summary,
        detail=(
            f"{n_consistent_25}/{len(overlaps)} drugs reached >= 0.25 top-50 overlap across repeats "
            f"({len(overlaps) - n_low_overlap} reached >= 0.35); {n_noise} drug(s) fell below 0.15 (inactive/noise)."
            + (f" Positive calibration controls median: {med_pos_overlap:.2f}." if med_pos_overlap is not None else "")
        ),
        metrics={
            "median_overlap": round(med_overlap, 4),
            "max_overlap": round(max_overlap, 4),
            "calibration_median_overlap": round(med_pos_overlap, 4) if med_pos_overlap is not None else None,
            "n_ge_025": n_consistent_25,
            "n_below_035": n_low_overlap,
            "n_below_015": n_noise,
        },
    ))

    # Q2: Generation quality & UP/DOWN balance
    # Note: CellGemma interleaves UP and DOWN gene pairs from strongest to weakest
    # (1024 tokens = top 256 UP + 256 DOWN; 2048 tokens = top 512 UP + 512 DOWN).
    # Hitting max_new_tokens >= 1024 with balanced UP/DOWN output is normal;
    # real failures are <1024-token caps, premature-EOS dud replicates, or broken UP/DOWN symmetry.
    reps_by_drug: dict[str, list[dict[str, Any]]] = {}
    for rep in reps:
        reps_by_drug.setdefault(rep["id"], []).append(rep)

    early_stop_drugs: set[str] = set()
    imbalanced_drugs: set[str] = set()
    n_early_stop_reps = 0
    n_imbalanced_reps = 0
    total_reps_seen = len(reps)

    for pid, rlist in reps_by_drug.items():
        totals = [len(x.get("up") or []) + len(x.get("down") or []) for x in rlist]
        max_tot = max(totals) if totals else 0
        for x, tot in zip(rlist, totals):
            nu = len(x.get("up") or [])
            nd = len(x.get("down") or [])
            if max_tot >= 200 and tot < 25:
                n_early_stop_reps += 1
                early_stop_drugs.add(pid)
            elif tot >= 100 and (min(nu, nd) / max(nu, nd, 1)) < 0.20:
                n_imbalanced_reps += 1
                imbalanced_drugs.add(pid)

    n_any_trunc = sum(1 for t in truncs if t > 0)
    n_all_trunc = sum(1 for t in truncs if t >= 0.999)
    mean_trunc = float(np.mean(truncs)) if truncs else 0.0
    low_cap = int(max_tokens or 0) < 1024
    defect_frac = (n_early_stop_reps + n_imbalanced_reps) / max(total_reps_seen, 1)

    if low_cap and (n_all_trunc >= max(1, len(truncs) // 4) or mean_trunc >= 0.5):
        q2_status = "FAIL"
        q2_summary = f"Token cap too low ({max_tokens}): {n_all_trunc}/{len(truncs)} drugs clipped at <=256 genes."
        q2_detail = "Raise --max-new-tokens to at least 1024 so each drug captures top 256 UP + 256 DOWN genes."
    elif defect_frac >= 0.25:
        q2_status = "FAIL"
        q2_summary = (
            f"Frequent replicate generation defects ({n_early_stop_reps} premature stop(s), "
            f"{n_imbalanced_reps} UP/DOWN-imbalanced out of {total_reps_seen} replicates)."
        )
        q2_detail = "Lower sampling temperature (e.g. 0.5) or inspect affected drugs for early-stop glitches."
    elif (n_early_stop_reps + n_imbalanced_reps) > 0:
        q2_status = "WARN"
        q2_summary = (
            f"Balanced UP/DOWN lists overall ({max_tokens}-token cap), with {n_early_stop_reps} premature-stop "
            f"and {n_imbalanced_reps} imbalanced replicate(s) out of {total_reps_seen}."
        )
        q2_detail = (
            f"CellGemma interleaves UP and DOWN genes (~{int(max_tokens or 0)//4} per side at {max_tokens} tokens). "
            f"Affected drugs: {', '.join(sorted(early_stop_drugs | imbalanced_drugs))}."
        )
    else:
        q2_status = "PASS"
        q2_summary = f"Clean, balanced UP/DOWN gene lists across all {total_reps_seen} replicates ({max_tokens}-token cap)."
        q2_detail = f"CellGemma interleaves UP and DOWN genes (~{int(max_tokens or 0)//4} per side at {max_tokens} tokens); 0 premature-stop or imbalanced replicates."

    postflight_gates.append(GateResult(
        id="Q2", stage="postflight", name="Generation quality & UP/DOWN balance",
        status=q2_status, summary=q2_summary, detail=q2_detail,
        metrics={
            "max_new_tokens": max_tokens,
            "mean_frac_truncated": round(mean_trunc, 3),
            "early_stop_replicates": n_early_stop_reps,
            "imbalanced_replicates": n_imbalanced_reps,
            "total_replicates": total_reps_seen,
        },
    ))

    # Q3: Generic / housekeeping / pan-drug shared drift
    top_up_tokens = []
    top_down_tokens = []
    for r in rows:
        top_up_tokens.extend((r.get("top_up") or "").split())
        top_down_tokens.extend((r.get("top_down") or "").split())
    n_up_generic = sum(1 for g in top_up_tokens if is_generic_gene(g))
    frac_up_generic = n_up_generic / max(len(top_up_tokens), 1)
    up_counts = Counter(top_up_tokens)
    shared_across_half = [g for g, c in up_counts.most_common(20) if c >= max(3, len(rows) // 3)]

    if frac_up_generic >= 0.45 or (pairwise_corr_median is not None and pairwise_corr_median >= 0.45):
        q3_status = "FAIL"
        q3_summary = f"Generic housekeeping/ribosomal drift dominates outputs ({frac_up_generic:.0%} of top-up calls are RPS/RPL/MT/housekeeping)."
    elif frac_up_generic >= 0.25 or (pairwise_corr_median is not None and pairwise_corr_median >= 0.30):
        q3_status = "WARN"
        q3_summary = f"Elevated shared housekeeping signature ({frac_up_generic:.0%} of top-up calls)."
    else:
        q3_status = "PASS"
        q3_summary = f"Outputs are drug-specific ({frac_up_generic:.0%} generic housekeeping in top-up calls)."

    postflight_gates.append(GateResult(
        id="Q3", stage="postflight", name="Drug specificity vs generic drift",
        status=q3_status, summary=q3_summary,
        detail=(
            f"Genes repeated across >=1/3 of all drugs: {', '.join(shared_across_half[:12]) or 'none'}. "
            + (f"Median pairwise residual cosine similarity across unrelated drugs: {pairwise_corr_median:.2f}." if pairwise_corr_median is not None else "")
        ),
        metrics={
            "frac_top_up_generic": round(frac_up_generic, 3),
            "median_pairwise_cosine": round(pairwise_corr_median, 3) if pairwise_corr_median is not None else None,
            "pan_drug_repeated_genes": shared_across_half[:15],
        },
    ))

    # Q4: Pre-registered readouts
    prereg = (prov.get("screen") or {}).get("readout_genes") or req.get("readout_genes") or []
    if not prereg:
        q4_status = "WARN"
        q4_summary = "No readout_genes were passed at run time; summary.csv had no z-score ranking."
        q4_detail = "This report reconstructed axis scores post-hoc from the saved 19,720-gene vectors. Next run should pass readout genes directly."
    else:
        q4_status = "PASS"
        q4_summary = f"{len(prereg)} pre-registered readout genes scored directly in summary.csv."
        q4_detail = ", ".join(prereg[:20])
    postflight_gates.append(GateResult(
        id="Q4", stage="postflight", name="Pre-registered readout genes",
        status=q4_status, summary=q4_summary, detail=q4_detail,
        metrics={"readout_genes": prereg},
    ))

    # Replicate gene call frequency map per drug
    rep_calls: dict[str, dict[str, dict[str, int]]] = {}
    for rep in reps:
        pid = rep["id"]
        bucket = rep_calls.setdefault(pid, {"up": Counter(), "down": Counter(), "n": 0})
        bucket["n"] += 1
        for g in set(rep.get("up") or []):
            bucket["up"][g.upper()] += 1
        for g in set(rep.get("down") or []):
            bucket["down"][g.upper()] += 1

    # Score every drug across the IDH1 axes + compute background-subtracted specific genes
    gene_to_idx = {g: i for i, g in enumerate(vec_genes)}
    row_by_id = {r["id"]: r for r in rows}
    axes_list = axes_cfg.get("axes", [])

    # Check which axes are "active/interpretable" in this control
    p5_gate = next((g for g in preflight_gates if g.id == "P5"), None)
    axis_cov_map = (p5_gate.metrics.get("axes") if p5_gate else {}) or {}

    drug_results = []
    for idx_i, pid in enumerate(vec_ids if has_vectors else [r["id"] for r in rows]):
        r = row_by_id.get(pid, {})
        ov = float(r.get("replicate_overlap_top50") or 0.0)
        tr = float(r.get("frac_truncated") or 0.0)
        n_rep = int(r.get("n_replicates") or 1)
        flags = []
        if ov < 0.15:
            flags.append("NOISE")
        elif ov < 0.25:
            flags.append("LOW_AGREE")
        if pid in early_stop_drugs:
            flags.append("EARLY_STOP")
        if pid in imbalanced_drugs:
            flags.append("IMBALANCED")
        if low_cap and tr >= 0.999:
            flags.append("ALL_TRUNC")
        elif low_cap and tr > 0:
            flags.append("TRUNC")

        axis_scores = {}
        composite_terms = []
        if has_vectors and mean_res is not None and specific_res is not None and mean_lfc is not None:
            res_vec = mean_res[idx_i]
            spec_vec = specific_res[idx_i]
            lfc_vec = mean_lfc[idx_i]

            for ax in axes_list:
                sign = 1.0 if ax["desired_direction"] == "up" else -1.0
                g_idxs = [gene_to_idx[g.upper()] for g in ax["genes"] if g.upper() in gene_to_idx]
                g_names = [g.upper() for g in ax["genes"] if g.upper() in gene_to_idx]
                if not g_idxs:
                    axis_scores[ax["id"]] = {"raw": 0.0, "specific": 0.0, "called": 0, "total": len(ax["genes"]), "hits": []}
                    continue
                vals_raw = res_vec[g_idxs] * sign
                vals_spec = spec_vec[g_idxs] * sign
                called_mask = np.abs(res_vec[g_idxs]) > 1e-6
                n_called = int(called_mask.sum())
                hits = []
                for gname, gi in zip(g_names, g_idxs):
                    rv = float(res_vec[gi])
                    if abs(rv) > 1e-6:
                        hits.append({
                            "gene": gname,
                            "residual": round(rv, 4),
                            "specific": round(float(spec_vec[gi]), 4),
                            "lfc": round(float(lfc_vec[gi]), 4),
                            "desired": (rv * sign) > 0,
                        })
                hits.sort(key=lambda h: abs(h["residual"]), reverse=True)
                raw_score = float(np.mean(vals_raw))
                spec_score = float(np.mean(vals_spec))
                axis_scores[ax["id"]] = {
                    "raw": round(raw_score, 4),
                    "specific": round(spec_score, 4),
                    "called": n_called,
                    "total": len(g_idxs),
                    "hits": hits[:5],
                }
                if ax.get("include_in_idh1_composite"):
                    composite_terms.append(spec_score)

            # Top drug-specific (background-subtracted, non-generic) up & down genes
            spec_order_up = np.argsort(spec_vec)[::-1]
            spec_order_down = np.argsort(spec_vec)
            spec_up = [
                {"gene": vec_genes[j], "val": round(float(spec_vec[j]), 3)}
                for j in spec_order_up[:80]
                if spec_vec[j] > 0.02 and not is_generic_gene(vec_genes[j])
            ][:10]
            spec_down = [
                {"gene": vec_genes[j], "val": round(float(spec_vec[j]), 3)}
                for j in spec_order_down[:80]
                if spec_vec[j] < -0.02 and not is_generic_gene(vec_genes[j])
            ][:10]
        else:
            spec_up, spec_down = [], []

        composite = round(float(np.mean(composite_terms)), 4) if composite_terms else 0.0
        drug_results.append({
            "id": pid,
            "label": r.get("label") or pid,
            "n_replicates": n_rep,
            "mean_genes_called": float(r.get("mean_genes_called") or 0.0),
            "frac_truncated": tr,
            "replicate_overlap_top50": ov,
            "seconds": float(r.get("seconds_per_perturbation") or 0.0),
            "flags": flags,
            "idh1_composite_specific": composite,
            "axes": axis_scores,
            "specific_up": spec_up,
            "specific_down": spec_down,
            "raw_top_up": (r.get("top_up") or "").split()[:12],
            "raw_top_down": (r.get("top_down") or "").split()[:12],
        })

    # Overall verdict (plain-English blurb + simple PASS / WARN / FAIL)
    all_gates = preflight_gates + postflight_gates
    gate_by_id = {g.id: g for g in all_gates}
    n_fail = sum(1 for g in all_gates if g.status == "FAIL")
    n_warn = sum(1 for g in all_gates if g.status == "WARN")
    failed_ids = [g.id for g in all_gates if g.status == "FAIL"]

    if n_fail > 0:
        overall_status = "FAIL"
        reasons = []
        if "P1" in failed_ids:
            reasons.append("the cell sample was nuclei-only instead of whole cells")
        if "P2" in failed_ids:
            reasons.append("normal brain cells diluted the tumor sample")
        if "Q3" in failed_ids:
            reasons.append("most drugs returned the same generic background noise")
        if "Q2" in failed_ids:
            reasons.append("the model ran out of room mid-answer on many drugs")
        if "Q1" in failed_ids:
            reasons.append("repeated runs of the same drug did not agree closely enough")
        good_parts = []
        if gate_by_id.get("P1") and gate_by_id["P1"].status == "PASS" and gate_by_id.get("Q3") and gate_by_id["Q3"].status == "PASS":
            good_parts.append("The tumor sample matched the model and real drug-specific patterns appeared")
        elif gate_by_id.get("P1") and gate_by_id["P1"].status == "PASS":
            good_parts.append("The tumor sample matched the model")
        overall_headline = "FAIL"
        reason_txt = "; ".join(reasons) if reasons else f"{n_fail} quality check(s) failed"
        if good_parts:
            overall_explanation = f"{good_parts[0]}, but this run failed {n_fail} check(s) because {reason_txt}."
        else:
            overall_explanation = f"This run failed {n_fail} check(s) because {reason_txt}."
    elif n_warn > 0:
        overall_status = "WARN"
        overall_headline = "PASS (with caveats)"
        overall_explanation = (
            f"Core quality checks passed ({n_warn} minor caveat(s) noted below). "
            "Drug patterns look usable as early research hypotheses."
        )
    else:
        overall_status = "PASS"
        overall_headline = "PASS"
        overall_explanation = (
            "All quality checks passed: clean whole-cell tumor sample, distinct drug responses, "
            "complete answers, and consistent repeats. Results are early computer hypotheses."
        )

    # Sort drugs: if FAIL, sort by replicate overlap (technical readability); otherwise by IDH1 composite
    if overall_status == "FAIL":
        drug_results.sort(key=lambda d: (-d["replicate_overlap_top50"], -d["idh1_composite_specific"]))
    else:
        drug_results.sort(key=lambda d: (1 if "NOISE" in d["flags"] else 0, -d["idh1_composite_specific"]))

    try:
        display_job_dir = str(job_dir.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        display_job_dir = job_dir.name

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "job_dir": display_job_dir,
        "screen_name": req.get("name") or job_dir.name,
        "overall": {
            "status": overall_status,
            "headline": overall_headline,
            "explanation": overall_explanation,
            "n_fail": n_fail,
            "n_warn": n_warn,
            "n_pass": sum(1 for g in all_gates if g.status == "PASS"),
        },
        "provenance": {
            "model_id": (prov.get("model") or {}).get("model_id", "google/cellgemma-e4b"),
            "backend": (prov.get("backend") or {}).get("backend", "mlx-server"),
            "host": "Apple Silicon (local)",
            "timestamp_utc": prov.get("timestamp_utc", ""),
            "decoder": prov.get("decoder", ""),
            "control_cell_id": (prov.get("control") or {}).get("cell_id", ""),
            "control_n_cells": (prov.get("control") or {}).get("n_cells", ""),
            "control_coverage": (prov.get("control") or {}).get("decoder_gene_coverage", ""),
            "replicates": (prov.get("screen") or {}).get("replicates", ""),
            "max_new_tokens": max_tokens,
            "temperature": (prov.get("sampling") or {}).get("temperature", ""),
            "seed": (prov.get("sampling") or {}).get("seed", None),
        },
        "axes": axes_list,
        "axis_coverage": axis_cov_map,
        "gates": [asdict(g) for g in all_gates],
        "drugs": drug_results,
    }


# ------------------------------------------------------------------ HTML report renderer

def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _badge(status: str) -> str:
    cls = {"PASS": "badge-pass", "WARN": "badge-warn", "FAIL": "badge-fail"}.get(status, "badge-muted")
    return f'<span class="badge {cls}">{_esc(status)}</span>'


def _heat_color(val: float, vmax: float) -> str:
    """Diverging teal (positive / desired) vs terracotta (negative / undesired) on light ground."""
    if vmax <= 1e-9 or abs(val) < 1e-6:
        return "#f5f4f0"
    t = max(-1.0, min(1.0, val / vmax))
    if t > 0:
        # #f5f4f0 -> #0f766e
        r = int(245 + (15 - 245) * (0.2 + 0.75 * t))
        g = int(244 + (118 - 244) * (0.2 + 0.75 * t))
        b = int(240 + (110 - 240) * (0.2 + 0.75 * t))
        return f"rgb({r},{g},{b})"
    t = -t
    # #f5f4f0 -> #b91c1c
    r = int(245 + (185 - 245) * (0.2 + 0.75 * t))
    g = int(244 + (28 - 244) * (0.2 + 0.75 * t))
    b = int(240 + (28 - 240) * (0.2 + 0.75 * t))
    return f"rgb({r},{g},{b})"


def _plain_gate_meaning(gate_id: str) -> str:
    return {
        "P1": "Checks that the cell sample matches how this AI model was trained (whole cells vs nuclei-only).",
        "P2": "Checks that the sample is mostly tumor cells rather than normal brain or immune cells.",
        "P3": "Checks how many of the model's tracked genes were actually measured in this sample.",
        "P4": "Checks that every drug's chemical structure is valid and benchmark drugs are included.",
        "P5": "Checks whether the tumor sample actually turns on the pathways these drugs target.",
        "Q1": "Checks whether repeating the same drug gives consistent answers.",
        "Q2": "Checks whether the model finished its full answer or got cut off by the length limit.",
        "Q3": "Checks whether drugs produced unique responses instead of repeating generic background genes.",
        "Q4": "Checks whether our pre-selected tumor readout genes were scored directly.",
    }.get(gate_id, "")


def _build_layperson_takeaways(report: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return list of (status_cls, title, plain_english_body) for the top executive summary."""
    gates = {g["id"]: g for g in report["gates"]}
    prov = report["provenance"]
    drugs = report["drugs"]
    items: list[tuple[str, str, str]] = []

    # 1. Tumor sample
    p1 = gates.get("P1")
    p2 = gates.get("P2")
    n_cells = prov.get("control_n_cells")
    cells_str = f"{int(n_cells):,} cells" if str(n_cells).isdigit() else "public tumor profile"
    if p1 and p1["status"] == "FAIL":
        items.append((
            "fail", "Tumor sample mismatch",
            f"This run used cell nuclei instead of whole cells ({cells_str}). Because the model expects whole cells, "
            "it spends most of its effort trying to 'fix' missing cell-body genes rather than modeling the drugs."
        ))
    elif p2 and p2["status"] == "FAIL":
        items.append((
            "fail", "Tumor sample diluted",
            f"Normal brain cells were heavily mixed into this sample ({cells_str}), which blurs the tumor response."
        ))
    else:
        cov = prov.get("control_coverage")
        cov_txt = f" covering {float(cov)*100:.1f}% of the model's genes" if cov not in ("", None) else ""
        items.append((
            "pass", "Right kind of tumor cells",
            f"Used clean whole tumor cells ({cells_str}{cov_txt}) without normal brain tissue diluting the signal."
        ))

    # 2. Real drug signal vs generic noise
    q3 = gates.get("Q3")
    if q3 and q3["status"] == "PASS":
        pct = q3.get("metrics", {}).get("frac_top_up_generic")
        pct_txt = f" ({pct*100:.0f}% generic background)" if isinstance(pct, (int, float)) else ""
        items.append((
            "pass", "Drugs behaved differently from each other",
            f"Each drug produced its own distinct response{pct_txt} instead of repeating the same generic background noise."
        ))
    elif q3 and q3["status"] == "WARN":
        items.append((
            "warn", "Some shared background noise",
            "Drugs showed distinct patterns, though a moderate amount of generic background genes still appeared across the panel."
        ))
    elif q3:
        items.append((
            "fail", "Mostly generic background noise",
            "Most drugs produced nearly the same generic housekeeping changes, making it hard to separate one drug from another."
        ))

    # 3. Repeatability & completeness
    q1 = gates.get("Q1")
    q2 = gates.get("Q2")
    max_tok = prov.get("max_new_tokens") or 512
    q1_bad = q1 and q1["status"] == "FAIL"
    q2_bad = q2 and q2["status"] == "FAIL"
    if q1_bad and q2_bad:
        n_all = q2.get("metrics", {}).get("drugs_all_truncated", 0)
        items.append((
            "fail", "Answers cut off & repeats varied",
            f"{n_all} of {len(drugs)} drugs hit the {max_tok}-token answer limit before finishing, and repeated runs of the same drug didn't agree closely. "
            "Treat the table below as early clues rather than a final ranking."
        ))
    elif q2_bad:
        items.append((
            "fail", "Answers got cut off early",
            f"Many drugs hit the {max_tok}-token answer cap before the model finished listing downregulated genes. Raising the cap will give complete answers."
        ))
    elif q1_bad:
        items.append((
            "fail", "Low agreement across repeats",
            "Repeating the same drug gave noticeably different gene lists, usually because the dose is weak or the cell state is quiet."
        ))
    elif (q1 and q1["status"] == "WARN") or (q2 and q2["status"] == "WARN"):
        items.append((
            "warn", "Active drugs agreed; minor repeat glitches",
            "Active benchmark drugs repeated well and produced balanced up/down gene lists, with a few isolated early-stop or inactive-drug rows flagged below."
        ))
    else:
        items.append((
            "pass", "Consistent, balanced answers",
            "Repeated runs of active drugs agreed well and produced balanced up- and down-regulated gene lists."
        ))

    # 4. Notable early signals (plain English)
    if q3 and q3["status"] != "FAIL" and drugs:
        axis_plain = {
            "proliferation": "slowing cell growth",
            "idh_stem_opc": "reducing stem-like tumor state",
            "glial_diff": "pushing cells toward mature glial state",
            "immune_visibility": "increasing immune visibility",
            "stress_cytostasis": "triggering cell-stress / growth arrest",
        }
        highlights = []
        for ax_id, phrase in axis_plain.items():
            best = max(drugs, key=lambda d: d["axes"].get(ax_id, {}).get("specific", 0.0))
            val = best["axes"].get(ax_id, {}).get("specific", 0.0)
            if val >= 0.015:
                highlights.append(f"<b>{_esc(best['label'])}</b> ({phrase})")
        if highlights:
            items.append((
                "info", "Standout early signals to watch",
                "Strongest movement on individual goals: " + "; ".join(highlights[:4]) + ". "
                "These are computer predictions only and need rerun confirmation and lab validation."
            ))
        else:
            items.append((
                "info", "Subtle overall movement",
                "No single drug strongly moved the core tumor pathways at this dose — testing a higher dose or a more actively dividing cell control may sharpen the signal."
            ))
    else:
        items.append((
            "warn", "Hold off on picking winners",
            "Because the underlying sample or background noise failed checks, individual drug scores from this run are not reliable yet."
        ))

    return items


def render_html(report: dict[str, Any]) -> str:
    ov = report["overall"]
    prov = report["provenance"]
    axes = report["axes"]
    drugs = report["drugs"]
    gates = report["gates"]

    # Determine scale for heatmap
    all_spec_vals = [
        abs(d["axes"].get(ax["id"], {}).get("specific", 0.0))
        for d in drugs for ax in axes
    ]
    vmax = max(all_spec_vals) if all_spec_vals else 0.1
    vmax = max(vmax, 0.05)

    # Plain-English top takeaways
    takeaways = _build_layperson_takeaways(report)
    takeaway_cards = "".join(
        f"""
        <div class="takeaway-card tk-{cls}">
          <div class="tk-title">{title}</div>
          <div class="tk-body">{body}</div>
        </div>"""
        for cls, title, body in takeaways
    )

    # Actionable next steps (plain English, auto-derived from failing/warning gates)
    max_tok = int(prov.get("max_new_tokens") or 512)
    next_tok = 2048 if max_tok >= 1024 else 1024
    fixes = []
    for g in gates:
        if g["status"] == "PASS":
            continue
        if g["id"] == "P1":
            fixes.append("Switch from a nuclei-only dataset to a <b>whole-cell</b> Grade 3 IDH-mutant astrocytoma control (<code>controls/g3_idh_donor24_wholecell.json</code>).")
        elif g["id"] == "P2":
            fixes.append("Keep only <b>malignant tumor cells</b> in the control profile so normal brain cells do not dilute drug responses.")
        elif g["id"] == "P4":
            fixes.append("Include a known benchmark drug (<code>Panobinostat</code> or <code>Bortezomib</code>) in the panel to confirm the model responds.")
        elif g["id"] == "Q2":
            if max_tok < 1024:
                fixes.append("Raise <code>--max-new-tokens</code> to at least <code>1024</code> so each drug captures top 256 up and 256 down genes.")
            else:
                fixes.append("Inspect any rows badged <code>EARLY STOP</code> or <code>IMBALANCED</code>; lowering <code>--temperature</code> to <code>0.5</code> or adding replicates smooths isolated early stops.")
        elif g["id"] == "Q1":
            fixes.append("Test on the actively dividing tumor control (<code>controls/g3_idh_donor24_cycling.json</code>) and/or a stronger dose (e.g. <code>5.0 µM</code>) so repeated runs agree more tightly.")
        elif g["id"] == "Q4":
            fixes.append("Run through <code>pipeline/screen_ci.py run</code> so pre-registered tumor genes are scored automatically.")

    fixes_html = ""
    if fixes:
        items = "".join(f"<li>{f}</li>" for f in fixes)
        fixes_html = f"""
        <section class="card fix-box">
          <h2>Recommended Next Adjustments</h2>
          <ol>{items}</ol>
        </section>"""

    # Gates cards HTML (moved to bottom Technical Details section)
    gate_cards = []
    for g in gates:
        stage_lbl = "Pre-flight" if g["stage"] == "preflight" else "Post-flight"
        meaning = _plain_gate_meaning(g["id"])
        meaning_html = f'<div class="gate-meaning">{_esc(meaning)}</div>' if meaning else ""
        gate_cards.append(f"""
        <div class="gate-card gate-{g['status'].lower()}">
          <div class="gate-top">
            <span class="gate-id">{_esc(g['id'])} · {stage_lbl}</span>
            {_badge(g['status'])}
          </div>
          <div class="gate-name">{_esc(g['name'])}</div>
          {meaning_html}
          <div class="gate-summary">{_esc(g['summary'])}</div>
          <div class="gate-detail">{_esc(g['detail'])}</div>
        </div>""")

    # Heatmap table header & rows
    ax_headers = "".join(
        f'<th title="{_esc(ax["rationale"])}">{_esc(ax["label"])}<br><span class="th-sub">want {_esc(ax["desired_direction"].upper())}</span></th>'
        for ax in axes
    )

    drug_rows_html = []
    for d in drugs:
        flag_pills = "".join(
            f'<span class="pill pill-{f.lower()}">{_esc(f.replace("_", " "))}</span>'
            for f in d["flags"]
        ) or '<span class="pill pill-ok">OK</span>'

        cells = []
        for ax in axes:
            sc = d["axes"].get(ax["id"], {})
            val = sc.get("specific", 0.0)
            called = sc.get("called", 0)
            total = sc.get("total", 0)
            bg = _heat_color(val, vmax)
            txt_col = "#ffffff" if abs(val) / vmax > 0.6 else "#1f2937"
            hits_tip = ", ".join(f"{h['gene']} ({h['residual']:+.2f})" for h in sc.get("hits", [])) or "no genes called (baseline only)"
            cells.append(
                f'<td class="heat-cell" style="background:{bg};color:{txt_col}" title="{_esc(hits_tip)}">'
                f'<div class="heat-val">{val:+.3f}</div>'
                f'<div class="heat-sub">{called}/{total} called</div>'
                f'</td>'
            )

        spec_up_html = " ".join(f'<span class="gene-up">+{_esc(x["gene"])}</span>' for x in d["specific_up"][:6]) or '<span class="muted">none</span>'
        spec_dn_html = " ".join(f'<span class="gene-dn">-{_esc(x["gene"])}</span>' for x in d["specific_down"][:6]) or '<span class="muted">none</span>'

        drug_rows_html.append(f"""
        <tr data-overlap="{d['replicate_overlap_top50']}" data-composite="{d['idh1_composite_specific']}">
          <td class="drug-col">
            <div class="drug-name">{_esc(d['label'])}</div>
            <div class="drug-flags">{flag_pills}</div>
          </td>
          <td class="num">{d['replicate_overlap_top50']:.2f}</td>
          <td class="num">{int(round(d['frac_truncated'] * d['n_replicates']))}/{d['n_replicates']}</td>
          <td class="num comp-val">{d['idh1_composite_specific']:+.3f}</td>
          {''.join(cells)}
          <td class="genes-col">
            <div><span class="dir-tag">↑</span> {spec_up_html}</div>
            <div><span class="dir-tag">↓</span> {spec_dn_html}</div>
          </td>
        </tr>""")

    # Axis guide table
    axis_guide_rows = []
    ax_cov = report.get("axis_coverage") or {}
    for ax in axes:
        c = ax_cov.get(ax["id"], {})
        in_top = c.get("in_top3000", "—")
        expr_n = c.get("expressed", "—")
        tot = len(ax["genes"])
        axis_guide_rows.append(f"""
        <tr>
          <td><b>{_esc(ax['label'])}</b>{' <span class="pill pill-core">IDH1 core</span>' if ax.get('include_in_idh1_composite') else ' <span class="pill pill-sec">secondary</span>'}</td>
          <td><b>{_esc(ax['desired_direction'].upper())}</b></td>
          <td class="num">{expr_n}/{tot} ({in_top} in top 3k)</td>
          <td>{_esc(ax['rationale'])}</td>
          <td class="mono-small">{_esc(', '.join(ax['genes']))}</td>
        </tr>""")

    banner_cls = f"banner-{ov['status'].lower()}"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Astrocytoma Screen Report — {_esc(report['screen_name'])}</title>
<style>
  :root {{
    --bg: #f8f7f4;
    --card: #ffffff;
    --ink: #18181b;
    --muted: #52525b;
    --border: #e4e4e7;
    --pass-bg: #ecfdf5; --pass-ink: #065f46; --pass-bd: #a7f3d0;
    --warn-bg: #fffbeb; --warn-ink: #92400e; --warn-bd: #fde68a;
    --fail-bg: #fef2f2; --fail-ink: #991b1b; --fail-bd: #fecaca;
    --info-bg: #f0f9ff; --info-ink: #075985; --info-bd: #bae6fd;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 24px 60px;
    background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Helvetica, Arial, sans-serif;
    line-height: 1.5; font-size: 14px;
  }}
  .wrap {{ max-width: 1380px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 12px; margin-bottom: 14px; }}
  h1 {{ margin: 0; font-size: 24px; letter-spacing: -0.02em; }}
  h2 {{ margin: 0 0 12px; font-size: 16px; letter-spacing: -0.01em; }}
  .sub {{ color: var(--muted); font-size: 13px; }}
  .disclaimer {{
    background: #f4f4f5; border: 1px solid var(--border); border-radius: 8px;
    padding: 9px 14px; font-size: 12.5px; color: #3f3f46; margin-bottom: 16px;
  }}
  .banner {{
    border-radius: 12px; padding: 16px 20px; margin-bottom: 18px; border: 1px solid;
  }}
  .banner-pass {{ background: var(--pass-bg); border-color: var(--pass-bd); color: var(--pass-ink); }}
  .banner-warn {{ background: var(--warn-bg); border-color: var(--warn-bd); color: var(--warn-ink); }}
  .banner-fail {{ background: var(--fail-bg); border-color: var(--fail-bd); color: var(--fail-ink); }}
  .banner-head {{ display: flex; align-items: center; gap: 10px; font-size: 17px; font-weight: 700; margin-bottom: 5px; }}
  .banner-sub {{ font-size: 14.5px; opacity: 0.94; }}
  .badge {{
    display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 11px;
    font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase;
  }}
  .badge-pass {{ background: #10b981; color: #fff; }}
  .badge-warn {{ background: #f59e0b; color: #fff; }}
  .badge-fail {{ background: #dc2626; color: #fff; }}
  .badge-muted {{ background: #71717a; color: #fff; }}
  .takeaways-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
    gap: 12px; margin-bottom: 20px;
  }}
  .takeaway-card {{
    background: var(--card); border: 1px solid var(--border); border-top: 3px solid var(--border);
    border-radius: 10px; padding: 14px 16px;
  }}
  .tk-pass {{ border-top-color: #10b981; }}
  .tk-warn {{ border-top-color: #f59e0b; }}
  .tk-fail {{ border-top-color: #dc2626; }}
  .tk-info {{ border-top-color: #0284c7; }}
  .tk-title {{ font-weight: 700; font-size: 14px; margin-bottom: 5px; }}
  .tk-body {{ font-size: 13px; color: #3f3f46; }}
  .meta-strip {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 10px; margin-bottom: 18px;
  }}
  .meta-item {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 11px 14px; }}
  .meta-k {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
  .meta-v {{ font-size: 14px; font-weight: 600; margin-top: 2px; word-break: break-word; }}
  .gates-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 12px; margin-bottom: 22px;
  }}
  .gate-card {{
    background: var(--card); border: 1px solid var(--border); border-left-width: 4px;
    border-radius: 10px; padding: 13px 15px;
  }}
  .gate-pass {{ border-left-color: #10b981; }}
  .gate-warn {{ border-left-color: #f59e0b; }}
  .gate-fail {{ border-left-color: #dc2626; }}
  .gate-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
  .gate-id {{ font-size: 11px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .gate-name {{ font-weight: 700; font-size: 14.5px; margin-bottom: 3px; }}
  .gate-meaning {{ font-size: 12px; color: #0369a1; margin-bottom: 6px; }}
  .gate-summary {{ font-size: 13px; color: var(--ink); margin-bottom: 5px; }}
  .gate-detail {{ font-size: 12px; color: var(--muted); }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px 20px; margin-bottom: 22px;
  }}
  .fix-box {{ border-color: #fcd34d; background: #fffdf5; }}
  .fix-box ol {{ margin: 0; padding-left: 20px; }}
  .fix-box li {{ margin-bottom: 6px; }}
  .tech-divider {{
    margin: 34px 0 18px; padding-top: 22px; border-top: 2px solid var(--border);
  }}
  .tech-divider h2 {{ font-size: 18px; margin-bottom: 4px; }}
  code {{ background: #f4f4f5; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 9px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
  th {{ font-weight: 600; color: #3f3f46; background: #fafaf9; position: sticky; top: 0; }}
  .th-sub {{ font-weight: 400; font-size: 10.5px; color: var(--muted); }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .drug-col {{ min-width: 155px; }}
  .drug-name {{ font-weight: 700; color: var(--ink); }}
  .drug-flags {{ margin-top: 3px; display: flex; flex-wrap: wrap; gap: 4px; }}
  .pill {{ display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; letter-spacing: 0.03em; }}
  .pill-ok {{ background: var(--pass-bg); color: var(--pass-ink); }}
  .pill-noise, .pill-all_trunc, .pill-early_stop, .pill-imbalanced {{ background: var(--fail-bg); color: var(--fail-ink); }}
  .pill-low_agree, .pill-trunc {{ background: var(--warn-bg); color: var(--warn-ink); }}
  .pill-core {{ background: #e0f2fe; color: #075985; }}
  .pill-sec {{ background: #f4f4f5; color: #52525b; }}
  .heat-cell {{ text-align: center; min-width: 88px; border-left: 1px solid #fff; }}
  .heat-val {{ font-weight: 700; font-variant-numeric: tabular-nums; }}
  .heat-sub {{ font-size: 10px; opacity: 0.85; }}
  .comp-val {{ font-weight: 700; }}
  .genes-col {{ min-width: 240px; font-size: 11.5px; line-height: 1.7; }}
  .dir-tag {{ font-weight: 700; color: var(--muted); margin-right: 3px; }}
  .gene-up {{ display: inline-block; background: #ecfdf5; color: #065f46; padding: 0 5px; border-radius: 4px; margin: 1px 2px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .gene-dn {{ display: inline-block; background: #fef2f2; color: #991b1b; padding: 0 5px; border-radius: 4px; margin: 1px 2px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .muted {{ color: var(--muted); }}
  .mono-small {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: var(--muted); }}
  .legend {{ display: flex; gap: 18px; flex-wrap: wrap; font-size: 12px; color: var(--muted); margin-bottom: 10px; }}
  .swatch {{ display: inline-block; width: 12px; height: 12px; border-radius: 3px; vertical-align: -2px; margin-right: 5px; }}
  .controls-bar {{ display: flex; gap: 10px; align-items: center; margin-bottom: 12px; flex-wrap: wrap; }}
  .btn {{ border: 1px solid var(--border); background: #fff; padding: 5px 10px; border-radius: 6px; font-size: 12px; cursor: pointer; }}
  .btn:hover {{ background: #f4f4f5; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Astrocytoma Screen · {_esc(report['screen_name'])}</h1>
      <div class="sub">Generated {_esc(report['generated_at_utc'])} · <code>{_esc(report['job_dir'])}</code></div>
    </div>
    <div>{_badge(ov['status'])}</div>
  </header>

  <div class="disclaimer">
    <b>Research hypotheses only.</b> Statistical predictions from public single-cell data — not patient tissue measurements and not medical advice.
  </div>

  <div class="banner {banner_cls}">
    <div class="banner-head">{_badge(ov['status'])} Run Quality: {_esc(ov['headline'])}</div>
    <div class="banner-sub">{_esc(ov['explanation'])}</div>
  </div>

  <h2>What to Make of This Run</h2>
  <div class="takeaways-grid">
    {takeaway_cards}
  </div>

  {fixes_html}

  <section class="card">
    <h2>Drug Results by Tumor Goal</h2>
    <div class="legend">
      <span><span class="swatch" style="background:#0f766e"></span><b>Teal (+):</b> moved in desired direction compared to the rest of this panel</span>
      <span><span class="swatch" style="background:#b91c1c"></span><b>Red (−):</b> moved opposite to desired direction</span>
      <span><b>Specific genes:</b> shared generic background genes removed</span>
    </div>
    <div class="controls-bar">
      <button class="btn" onclick="sortTable('composite')">Sort by overall score</button>
      <button class="btn" onclick="sortTable('overlap')">Sort by repeat agreement</button>
      <label class="sub"><input type="checkbox" id="hideNoise" onchange="toggleNoise()"> Hide low-agreement rows (&lt; 0.15)</label>
    </div>
    <div class="table-wrap">
      <table id="drugTable">
        <thead>
          <tr>
            <th>Drug</th>
            <th class="num" title="How often repeats agreed on the top 50 genes (0 to 1)">Repeat agreement</th>
            <th class="num" title="Repeats cut off by the token limit">Cut off</th>
            <th class="num" title="Average score across the 5 core IDH1 tumor goals">Overall score</th>
            {ax_headers}
            <th>Top drug-specific genes<br><span class="th-sub">background noise removed</span></th>
          </tr>
        </thead>
        <tbody>
          {''.join(drug_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <div class="tech-divider">
    <h2>Technical Details &amp; Quality Gates (For Researchers)</h2>
    <div class="sub">Full run settings, automated pre-flight/post-flight CI diagnostics ({ov['n_pass']} PASS · {ov['n_warn']} WARN · {ov['n_fail']} FAIL), and tracked gene lists.</div>
  </div>

  <div class="meta-strip">
    <div class="meta-item"><div class="meta-k">Control cell</div><div class="meta-v">{_esc(prov['control_cell_id'])} ({_esc(prov['control_n_cells'])} cells)</div></div>
    <div class="meta-item"><div class="meta-k">Decoder</div><div class="meta-v">{_esc(prov['decoder'])}</div></div>
    <div class="meta-item"><div class="meta-k">Drugs × Replicates</div><div class="meta-v">{len(drugs)} × {_esc(prov['replicates'])}</div></div>
    <div class="meta-item"><div class="meta-k">Token ceiling</div><div class="meta-v">{_esc(prov['max_new_tokens'])} tokens</div></div>
    <div class="meta-item"><div class="meta-k">Execution</div><div class="meta-v">{_esc(prov['backend'])} · {_esc(prov['host'])}</div></div>
    <div class="meta-item"><div class="meta-k">Quality gates</div><div class="meta-v">{ov['n_pass']} PASS · {ov['n_warn']} WARN · {ov['n_fail']} FAIL</div></div>
  </div>

  <div class="gates-grid">
    {''.join(gate_cards)}
  </div>

  <section class="card">
    <h2>Tracked Biological Axes &amp; Gene Lists</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Axis</th><th>Desired</th><th class="num">Control expression</th><th>Biological rationale</th><th>Tracked genes</th></tr>
        </thead>
        <tbody>
          {''.join(axis_guide_rows)}
        </tbody>
      </table>
    </div>
  </section>
</div>
<script>
function sortTable(mode) {{
  const tbody = document.querySelector("#drugTable tbody");
  const rows = Array.from(tbody.querySelectorAll("tr"));
  rows.sort((a, b) => Number(b.dataset[mode]) - Number(a.dataset[mode]));
  rows.forEach(r => tbody.appendChild(r));
}}
function toggleNoise() {{
  const hide = document.getElementById("hideNoise").checked;
  document.querySelectorAll("#drugTable tbody tr").forEach(r => {{
    r.style.display = (hide && Number(r.dataset.overlap) < 0.15) ? "none" : "";
  }});
}}
</script>
</body>
</html>
"""


# ------------------------------------------------------------------ CLI commands

def _open_in_browser(target: str | Path) -> None:
    browser = os.environ.get("ASTROCYTOMA_BROWSER", "").strip()
    if not browser:
        env_local = ROOT / ".env.local"
        if env_local.is_file():
            for line in env_local.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("ASTROCYTOMA_BROWSER="):
                    browser = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    cmd = ["open", "-a", browser, str(target)] if browser else ["open", str(target)]
    subprocess.run(cmd, check=False)


def print_gates(gates: list[GateResult] | list[dict[str, Any]]) -> None:
    print(f"\n{'ID':<4} {'STAGE':<10} {'STATUS':<6} {'GATE':<34} SUMMARY")
    print("-" * 110)
    for g in gates:
        d = g if isinstance(g, dict) else asdict(g)
        print(f"{d['id']:<4} {d['stage']:<10} {d['status']:<6} {d['name']:<34} {d['summary']}")


def cmd_preflight(args: argparse.Namespace) -> int:
    axes_cfg = load_axes(Path(args.axes))
    control = load_control_profile(args.control)
    panel = load_panel_rows(Path(args.panel)) if args.panel else []
    gates = run_preflight(control, panel, axes_cfg)
    print_gates(gates)
    n_fail = sum(1 for g in gates if g.status == "FAIL")
    print(f"\nPre-flight result: {'FAIL' if n_fail else 'PASS/WARN'} ({n_fail} failure(s))")
    return 2 if n_fail and not args.allow_fail else 0


def cmd_report(args: argparse.Namespace) -> int:
    axes_cfg = load_axes(Path(args.axes))
    job_dir = Path(args.job_dir).resolve()
    control_path = Path(args.control) if args.control else None
    report = analyze_screen(job_dir, axes_cfg, control_path=control_path)

    out_html = Path(args.out) if args.out else job_dir / "report.html"
    out_json = out_html.with_suffix(".ci.json")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_html.write_text(render_html(report), encoding="utf-8")

    print_gates(report["gates"])
    print(f"\nOVERALL: {report['overall']['status']} — {report['overall']['explanation']}")
    print(f"Report HTML: {out_html}")
    print(f"Report JSON: {out_json}")

    if args.open:
        _open_in_browser(out_html)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from cellgemma_kit import CellGemma, SamplingConfig, make_backend
    from cellgemma_kit.screen import run_screen

    axes_cfg = load_axes(Path(args.axes))
    control = load_control_profile(args.control)
    panel_rows = load_panel_rows(Path(args.panel))
    gates = run_preflight(control, panel_rows, axes_cfg)
    print_gates(gates)
    n_fail = sum(1 for g in gates if g.status == "FAIL")
    if n_fail and not args.force:
        print("\nPre-flight FAILED. Refusing to spend GPU time. Fix the failing gate(s) or pass --force.", file=sys.stderr)
        return 2

    # Flatten pre-registered readout genes that exist in the control's decoder gene list
    gene_set = set(control.genes)
    readout_genes = []
    seen = set()
    for ax in axes_cfg.get("axes", []):
        for g in ax["genes"]:
            gu = g.upper()
            if gu in gene_set and gu not in seen:
                seen.add(gu)
                readout_genes.append(gu)

    cg = CellGemma(make_backend(os.environ.get("CELLGEMMA_BACKEND", "auto")))
    if cg.backend.name == "mock":
        raise SystemExit("No live CellGemma backend found. Start the app with ./start.sh first.")

    perts = [cg.from_spec(r) for r in panel_rows]
    out_dir = Path(args.out).resolve()
    t0 = time.monotonic()

    print(
        f"\nRunning {len(perts)} perturbations × {args.replicates} replicates × {args.max_new_tokens} tokens "
        f"on {control.decoder}:{control.cell_id} (backend={cg.backend.name})",
        flush=True,
    )

    def _progress(done: int, total: int) -> None:
        elapsed = time.monotonic() - t0
        rate = elapsed / max(done, 1)
        eta = rate * (total - done)
        print(f"  [{done}/{total}] elapsed {elapsed/60:.1f}m | ETA {eta/60:.1f}m", flush=True)

    run_screen(
        cg, perts, control, out_dir,
        replicates=args.replicates,
        sampling=SamplingConfig(max_new_tokens=args.max_new_tokens, temperature=args.temperature, seed=args.seed),
        readout_genes=readout_genes,
        chunk_size=1,
        save_vectors=True,
        progress=_progress,
    )

    # Save control path copy inside run dir so report always finds it
    control.save(out_dir / "control_profile.json")
    report = analyze_screen(out_dir, axes_cfg, control_path=out_dir / "control_profile.json")
    out_html = out_dir / "report.html"
    (out_dir / "report.ci.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_html.write_text(render_html(report), encoding="utf-8")

    print_gates(report["gates"])
    print(f"\nOVERALL: {report['overall']['status']} — {report['overall']['explanation']}")
    print(f"Report HTML: {out_html}")
    if args.open:
        _open_in_browser(out_html)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight", help="Run pre-flight quality gates before spending GPU time")
    p_pre.add_argument("--control", required=True, help="Control profile JSON, control_id, or decoder:idx")
    p_pre.add_argument("--panel", help="Drug panel CSV")
    p_pre.add_argument("--axes", default=str(DEFAULT_AXES))
    p_pre.add_argument("--allow-fail", action="store_true")
    p_pre.set_defaults(func=cmd_preflight)

    p_rep = sub.add_parser("report", help="Audit a completed job/run folder and generate report.html")
    p_rep.add_argument("job_dir", help="Path to data/jobs/<job_id> or CLI screen output folder")
    p_rep.add_argument("--control", help="Optional control JSON override")
    p_rep.add_argument("--axes", default=str(DEFAULT_AXES))
    p_rep.add_argument("--out", help="Output HTML path (default: <job_dir>/report.html)")
    p_rep.add_argument("--open", action="store_true", help="Open report.html in default browser")
    p_rep.set_defaults(func=cmd_report)

    p_run = sub.add_parser("run", help="Preflight -> resumable screen -> QC + report.html")
    p_run.add_argument("--control", required=True, help="Control profile JSON, control_id, or decoder:idx")
    p_run.add_argument("--panel", required=True, help="Drug panel CSV")
    p_run.add_argument("--out", required=True, help="Output directory for screen + report.html")
    p_run.add_argument("--axes", default=str(DEFAULT_AXES))
    p_run.add_argument("--replicates", type=int, default=3)
    p_run.add_argument("--max-new-tokens", type=int, default=1024)
    p_run.add_argument("--temperature", type=float, default=0.7)
    p_run.add_argument("--seed", type=int, default=2026)
    p_run.add_argument("--force", action="store_true", help="Run even if pre-flight gates FAIL")
    p_run.add_argument("--open", action="store_true", help="Open report.html when done")
    p_run.set_defaults(func=cmd_run)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
