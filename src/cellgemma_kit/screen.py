"""Virtual screens: many perturbations x replicates on one control profile.

Results are written incrementally so a long run (for example one interrupted when the
laptop sleeps or is closed) can be resumed: perturbations already in ``rows.jsonl`` are
skipped.

Output directory layout::

    provenance.json      model, decoder, control, sampling, backend, software versions
    rows.jsonl           one summary row per perturbation (appended as chunks finish)
    replicates.jsonl     raw model output and parsed genes for every replicate
    vectors/chunk_*.npz  mean / sd predicted LFC for every gene (optional)
    summary.csv          final table incl. readout-gene z-scores (written at the end)
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .backends.base import SamplingConfig
from .controls import ControlProfile
from .pipeline import CellGemma, Perturbation, PredictionSet, iter_chunks


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _settings(prov: dict) -> dict:
    settings = {k: v for k, v in prov.items() if k not in ("timestamp_utc", "host", "screen", "command")}
    settings["screen"] = {k: v for k, v in prov["screen"].items()
                          if k not in ("n_perturbations", "resumed_with_completed", "inputs_sha256")}
    return settings


def _check_files(out: Path, screen: dict) -> list[str]:
    """Refuse a torn chunk instead of appending duplicate replicates or vectors."""
    rows = out / "rows.jsonl"
    ids = [json.loads(line)["id"] for line in rows.read_text().splitlines()] if rows.exists() else []
    expected = ((rid, i) for rid in ids for i in range(screen["replicates"]))
    reps = out / "replicates.jsonl"
    if reps.exists():
        with reps.open() as fh:
            for line in fh:
                rep = json.loads(line)
                if (rep["id"], rep["replicate"]) != next(expected, None):
                    raise ValueError(f"Inconsistent replicate file in {out}. Use a new output directory.")
    if next(expected, None) is not None:
        raise ValueError(f"Missing replicates in {out}.")
    vector_ids = []
    for i, f in enumerate(sorted((out / "vectors").glob("chunk_*.npz"))):
        if f.name != f"chunk_{i:05d}.npz":
            raise ValueError(f"Unexpected vector chunk {f}")
        with np.load(f) as z:
            vector_ids.extend(z["ids"].tolist())
    if vector_ids != (ids if screen["save_vectors"] else []):
        raise ValueError(f"Inconsistent vector files in {out}.")
    return ids


def read_perturbation_csv(path: str | Path) -> list[dict[str, str]]:
    """Read a screen definition CSV (columns: id, type, name, smiles, concentration, unit, gene(s), text)."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = [{k.strip().lower(): (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(fh)]
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


def run_screen(
    cg: CellGemma,
    perturbations: Sequence[Perturbation],
    control: ControlProfile,
    out_dir: str | Path,
    replicates: int = 5,
    sampling: SamplingConfig | None = None,
    readout_genes: Sequence[str] = (),
    chunk_size: int = 1,
    save_vectors: bool = True,
    top: int = 25,
    progress: Callable[[int, int], None] | None = None,
    extra_provenance: dict[str, Any] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Path:
    """Run (or resume) a screen and return the path to ``summary.csv``."""
    out = Path(out_dir)
    (out / "vectors").mkdir(parents=True, exist_ok=True)
    sampling = sampling or SamplingConfig()
    readout_genes = [g.upper() for g in readout_genes]
    gene_set = set(control.genes)
    unknown = [g for g in readout_genes if g not in gene_set]
    if unknown:
        raise ValueError(f"Readout genes not in the {control.decoder} gene list: {unknown}")
    ids = [p.id for p in perturbations]
    dupes = {i for i, count in Counter(ids).items() if count > 1}
    if dupes:
        raise ValueError(f"Duplicate perturbation ids: {sorted(dupes)[:10]}")

    if not ids or replicates < 1 or chunk_size < 1:
        raise ValueError("A screen needs inputs, positive replicates and a positive chunk size.")
    specs = [p.to_dict() for p in perturbations]

    prov = {
        "screen": {
            "n_perturbations": len(perturbations),
            "replicates": replicates,
            "readout_genes": readout_genes,
            "chunk_size": chunk_size,
            "save_vectors": save_vectors,
            "top": top,
            "control_sha256": _digest([control.genes, control.source_sentence,
                                       hashlib.sha256(control.expression.tobytes()).hexdigest()]),
            "inputs_sha256": _digest(specs),
        },
        **cg._provenance(control, sampling),
        **(extra_provenance or {}),
    }
    path = out / "provenance.json"
    done = []
    if path.exists():
        old = json.loads(path.read_text())
        previous = old.get("screen", {})
        if (previous.get("inputs_sha256") != _digest(specs[:previous.get("n_perturbations")])
                or _digest(_settings(old)) != _digest(_settings(prov))):
            raise ValueError("Incompatible screen inputs or settings. Use a new output directory.")
        done = _check_files(out, previous)
        if len(done) > previous["n_perturbations"] or done != ids[:len(done)]:
            raise ValueError("Saved rows do not match input order.")
    elif any((out / f).exists() for f in ("rows.jsonl", "replicates.jsonl", "summary.csv")) or any((out / "vectors").iterdir()):
        raise ValueError("Existing results have no provenance. Use a new output directory.")
    todo = perturbations[len(done):]
    prov["screen"]["resumed_with_completed"] = len(done)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(prov, indent=2, default=str))
    tmp.replace(path)

    total, finished = len(perturbations), len(done)
    if progress:
        progress(finished, total)
    chunk_no = len(list((out / "vectors").glob("chunk_*.npz")))
    for chunk in iter_chunks(todo, chunk_size):
        if should_stop and should_stop():
            break
        # Seed each chunk differently but reproducibly.
        chunk_sampling = sampling if sampling.seed is None else replace(sampling, seed=sampling.seed + finished * 1000)
        t0 = time.time()
        results = cg.predict_many(chunk, control, replicates, chunk_sampling)
        elapsed = time.time() - t0
        _write_chunk(out, chunk_no, results, readout_genes, save_vectors, top, elapsed)
        chunk_no += 1
        finished += len(chunk)
        if progress:
            progress(finished, total)

    return write_summary(out, readout_genes)


def _write_chunk(out: Path, chunk_no: int, results: list[PredictionSet], readout_genes: Sequence[str],
                 save_vectors: bool, top: int, elapsed: float) -> None:
    with open(out / "replicates.jsonl", "a", encoding="utf-8") as rep_fh:
        for res in results:
            for p in res.predictions:
                rep_fh.write(json.dumps({
                    "id": res.perturbation.id, "replicate": p.replicate, "text": p.text,
                    "prompt_sha256": res.provenance["prompt_sha256"],
                    "seed": p.seed,
                    "up": p.up, "down": p.down, "n_unknown_tokens": p.parsed.n_unknown,
                    "completion_tokens": p.completion_tokens, "finish_reason": p.finish_reason,
                }) + "\n")
    if save_vectors:
        np.savez_compressed(
            out / "vectors" / f"chunk_{chunk_no:05d}.npz",
            ids=np.array([r.perturbation.id for r in results]),
            genes=np.array(results[0].genes),
            mean_lfc=np.stack([r.mean_lfc for r in results]).astype(np.float32),
            sd_lfc=np.stack([r.std_lfc for r in results]).astype(np.float32),
            mean_residual=np.stack([r.mean_residual for r in results]).astype(np.float32),
        )
    with open(out / "rows.jsonl", "a", encoding="utf-8") as fh:
        for res in results:
            table = res.gene_table(top)
            row: dict[str, Any] = {
                "id": res.perturbation.id,
                "label": res.perturbation.label,
                "kind": res.perturbation.kind,
                "backend": res.provenance["backend"]["backend"],
                "n_replicates": res.n,
                "mean_genes_called": round(float(np.mean([p.parsed.n_genes for p in res.predictions])), 1),
                "frac_truncated": round(sum(p.finish_reason == "length" for p in res.predictions) / res.n, 3),
                "replicate_overlap_top50": res.replicate_overlap(50),
                "top_up": " ".join(r["gene"] for r in table if r["direction"] == "up"),
                "top_down": " ".join(r["gene"] for r in table if r["direction"] == "down"),
                "seconds_per_perturbation": round(elapsed / max(1, len(results)), 2),
            }
            for g in readout_genes:
                ro = res.readout(g)
                row.update({f"{g}_mean_lfc": round(ro["mean_lfc"], 6),
                            f"{g}_mean_residual": round(ro["mean_residual"], 6),
                            f"{g}_baseline_only": ro["baseline_only"],
                            f"{g}_sd_lfc": round(ro["sd_lfc"], 6) if res.n > 1 else None,
                            f"{g}_t": round(ro["t"], 4) if res.n > 1 else None,
                            f"{g}_frac_up": ro["frac_called_up"],
                            f"{g}_frac_down": ro["frac_called_down"]})
            fh.write(json.dumps(row) + "\n")


def write_summary(out_dir: str | Path, readout_genes: Sequence[str] = ()) -> Path:
    """Build summary.csv from rows.jsonl, adding screen-wide z-scores for readout genes."""
    out = Path(out_dir)
    rows_path = out / "rows.jsonl"
    if not rows_path.exists():  # stopped before the first chunk finished
        (out / "summary.csv").write_text("id\n")
        return out / "summary.csv"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    for g in readout_genes:
        for r in rows:
            # Older checkpoints carry call fractions but may lack residuals.
            r[f"{g}_baseline_only"] = r[f"{g}_frac_up"] == r[f"{g}_frac_down"] == 0
            r.setdefault(f"{g}_mean_residual", 0.0 if r[f"{g}_baseline_only"] else None)
        if not rows or rows[0]["n_replicates"] == 1:
            for r in rows:
                r[f"{g}_sd_lfc"] = r[f"{g}_t"] = r[f"{g}_reference_z"] = r[f"{g}_z"] = None
            continue
        # Keep the original screen-wide distribution for reproducibility.
        t = np.array([r[f"{g}_t"] for r in rows], dtype=np.float64)
        sd = t.std() if np.ptp(t) else 0.0
        z = (t - t.mean()) / sd if sd > 0 else np.zeros_like(t)
        for r, zi in zip(rows, z):
            r[f"{g}_reference_z"] = round(float(zi), 4)
            r[f"{g}_z"] = None if r[f"{g}_baseline_only"] else r[f"{g}_reference_z"]
    if readout_genes:
        field = f"{readout_genes[0]}_z"
        rows.sort(key=lambda r: (r[field] is None, -(r[field] or 0.0)))
    fields: list[str] = []
    for r in rows:
        fields.extend(k for k in r if k not in fields)
    path = out / "summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def load_vectors(out_dir: str | Path, field: str = "mean_lfc") -> tuple[list[str], list[str], np.ndarray]:
    """Load (ids, genes, matrix) for a finished screen. Matrix is perturbations x genes."""
    files = sorted((Path(out_dir) / "vectors").glob("chunk_*.npz"))
    if not files:
        raise FileNotFoundError("No vector chunks saved for this screen.")
    ids, mats, genes = [], [], None
    for f in files:
        with np.load(f) as z:
            ids.extend(z["ids"].tolist())
            mats.append(z[field])
            genes = z["genes"].tolist()
    return ids, genes, np.concatenate(mats)
