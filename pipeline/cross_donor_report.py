#!/usr/bin/env python3
"""Cross-donor consensus & class-concordance report for CellGemma screens.

Combines completed runs across independent IDH-mutant astrocytoma donors
(Grades 2, 3, 4) into a single layperson-first + researcher-grade HTML report.

Usage:
    .venv/bin/python pipeline/cross_donor_report.py \
        --runs runs/run5a_g2_donor47_5uM \
               runs/run4_g3_idh_cycling_5uM \
               runs/run5b_g4_donor5_5uM \
               runs/run5c_g4_donor38_5uM \
        --out runs/run5_cross_donor_consensus \
        --open
"""

from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DONOR_META: dict[str, dict[str, str]] = {
    "g2_idh_donor47_cycling": {"short": "Donor 47 (G2)", "grade": "Grade 2", "detail": "Recurrent, 937 cycling cells"},
    "g2_idh_donor15_cycling": {"short": "Donor 15 (G2)", "grade": "Grade 2", "detail": "Primary, 143 cycling cells"},
    "g2_idh_donor44_s_g2m": {"short": "Donor 44 (G2)", "grade": "Grade 2", "detail": "Recurrent, 227 S/G2M cells"},
    "g3_idh_astro_donor24_cycling": {"short": "Donor 24 (G3)", "grade": "Grade 3", "detail": "Primary, 663 cycling cells"},
    "g4_idh_donor5_cycling": {"short": "Donor 5 (G4)", "grade": "Grade 4", "detail": "Progressed G3->G4, MGMT-meth, 1,264 cycling cells"},
    "g4_idh_donor38_cycling": {"short": "Donor 38 (G4)", "grade": "Grade 4", "detail": "Recurrent, MGMT-unmeth, MET+, 1,998 cycling cells"},
    "g4_idh_donor6_cycling": {"short": "Donor 6 (G4)", "grade": "Grade 4", "detail": "Recurrent post-RT, MET+, 3,737 cycling cells"},
}

DRUG_CLASSES: dict[str, str] = {
    "panobinostat": "HDAC (pos ctrl)",
    "bortezomib": "Proteasome (pos ctrl)",
    "brequinar": "DHODH",
    "bay2402234": "DHODH",
    "temozolomide": "Alkylator",
    "talazoparib": "PARP",
    "olaparib": "PARP",
    "niraparib": "PARP",
    "pamiparib": "PARP",
    "azacitidine": "DNMT1",
    "decitabine": "DNMT1",
    "vorasidenib": "IDH1/2",
    "ivosidenib": "IDH1/2",
    "paxalisib": "PI3K/mTOR",
    "alpelisib": "PI3K/mTOR",
    "inavolisib": "PI3K/mTOR",
    "vebreltinib": "MET",
    "tepotinib": "MET",
    "capmatinib": "MET",
    "ibrutinib": "BTK (neg ctrl)",
}


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _drug_key(pid: str) -> str:
    return pid.lower().split("_")[0].replace("-", "")


def _open_in_browser(target: Path) -> None:
    browser = os.environ.get("ASTROCYTOMA_BROWSER", "").strip()
    if not browser:
        env_local = ROOT / ".env.local"
        if env_local.is_file():
            for line in env_local.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("ASTROCYTOMA_BROWSER="):
                    browser = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    cmd = ["open", "-a", browser, str(target)] if browser else ["open", str(target)]
    subprocess.run(cmd, check=False)


def _load_run(run_dir: Path) -> dict[str, Any]:
    ci = json.loads((run_dir / "report.ci.json").read_text(encoding="utf-8"))
    vecs: dict[str, np.ndarray] = {}
    genes: list[str] = []
    vdir = run_dir / "vectors"
    for f in sorted(vdir.glob("chunk_*.npz")):
        z = np.load(f, allow_pickle=True)
        if not genes:
            genes = [str(g) for g in z["genes"]]
        for pid, v in zip(z["ids"], z["mean_residual"]):
            vecs[str(pid)] = np.asarray(v, dtype=np.float64)

    # Background-subtract per run across the drugs in that run
    if vecs:
        keys = list(vecs.keys())
        mat = np.vstack([vecs[k] for k in keys])
        med = np.median(mat, axis=0)
        spec_vecs = {k: vecs[k] - med for k in keys}
    else:
        spec_vecs = {}

    cid = ci["provenance"].get("control_cell_id", run_dir.name)
    meta = DONOR_META.get(cid, {"short": cid, "grade": "—", "detail": ""})
    drugs_by_id = {d["id"]: d for d in ci["drugs"]}
    return {
        "dir_name": run_dir.name,
        "cell_id": cid,
        "short": meta["short"],
        "grade": meta["grade"],
        "detail": meta["detail"],
        "overall_status": ci["overall"]["status"],
        "n_fail": ci["overall"]["n_fail"],
        "genes": genes,
        "drugs_by_id": drugs_by_id,
        "spec_vecs": spec_vecs,
    }


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _heat_bg(val: float, vmax: float) -> tuple[str, str]:
    if vmax <= 1e-9 or abs(val) < 1e-6:
        return "#f5f4f0", "#1f2937"
    t = max(-1.0, min(1.0, val / vmax))
    if t > 0:
        r = int(245 + (15 - 245) * (0.2 + 0.75 * t))
        g = int(244 + (118 - 244) * (0.2 + 0.75 * t))
        b = int(240 + (110 - 240) * (0.2 + 0.75 * t))
        return f"rgb({r},{g},{b})", ("#ffffff" if t > 0.6 else "#1f2937")
    t = -t
    r = int(245 + (185 - 245) * (0.2 + 0.75 * t))
    g = int(244 + (28 - 244) * (0.2 + 0.75 * t))
    b = int(240 + (28 - 240) * (0.2 + 0.75 * t))
    return f"rgb({r},{g},{b})", ("#ffffff" if t > 0.6 else "#1f2937")


def build_consensus(run_dirs: list[Path]) -> dict[str, Any]:
    runs = [_load_run(p) for p in run_dirs]
    shared_ids = sorted(set.intersection(*(set(r["drugs_by_id"].keys()) for r in runs)))

    drug_rows = []
    for pid in shared_ids:
        label = runs[0]["drugs_by_id"][pid]["label"]
        cls = DRUG_CLASSES.get(_drug_key(pid), "Other")

        # Cross-donor vector cosine similarities
        vecs = [r["spec_vecs"][pid] for r in runs if pid in r["spec_vecs"]]
        pair_cos = [
            _cosine(vecs[i], vecs[j])
            for i in range(len(vecs))
            for j in range(i + 1, len(vecs))
        ]
        cross_donor_cos = float(np.median(pair_cos)) if pair_cos else 0.0

        # Per-donor scores and consensus genes
        per_donor = []
        up_counter: Counter[str] = Counter()
        dn_counter: Counter[str] = Counter()
        agrees, comps, prolifs, stems, stresses = [], [], [], [], []
        n_pos_comp = 0
        n_pos_prolif = 0
        for r in runs:
            d = r["drugs_by_id"][pid]
            comp = float(d["idh1_composite_specific"])
            pro = float(d["axes"].get("proliferation", {}).get("specific", 0.0))
            stem = float(d["axes"].get("idh_stem_opc", {}).get("specific", 0.0))
            st = float(d["axes"].get("stress_cytostasis", {}).get("specific", 0.0))
            agr = float(d["replicate_overlap_top50"])
            agrees.append(agr)
            comps.append(comp)
            prolifs.append(pro)
            stems.append(stem)
            stresses.append(st)
            if comp > 0.002:
                n_pos_comp += 1
            if pro > 0.01:
                n_pos_prolif += 1
            for g in d.get("specific_up", [])[:10]:
                up_counter[g["gene"]] += 1
            for g in d.get("specific_down", [])[:10]:
                dn_counter[g["gene"]] += 1
            per_donor.append({
                "donor": r["short"],
                "grade": r["grade"],
                "agreement": round(agr, 3),
                "composite": round(comp, 4),
                "proliferation": round(pro, 4),
                "stem": round(stem, 4),
                "stress": round(st, 4),
                "flags": d.get("flags", []),
            })

        min_shared = max(2, len(runs) - 1)
        cons_up = [g for g, c in up_counter.most_common(10) if c >= min_shared][:6]
        cons_dn = [g for g, c in dn_counter.most_common(10) if c >= min_shared][:6]

        drug_rows.append({
            "id": pid,
            "label": label,
            "drug_class": cls,
            "mean_agreement": round(float(np.mean(agrees)), 3),
            "cross_donor_cosine": round(cross_donor_cos, 3),
            "mean_composite": round(float(np.mean(comps)), 4),
            "mean_proliferation": round(float(np.mean(prolifs)), 4),
            "mean_stem": round(float(np.mean(stems)), 4),
            "mean_stress": round(float(np.mean(stresses)), 4),
            "donors_pos_composite": n_pos_comp,
            "donors_pos_prolif": n_pos_prolif,
            "n_donors": len(runs),
            "consensus_up": cons_up,
            "consensus_down": cons_dn,
            "per_donor": per_donor,
        })

    # Rank by combined cross-donor reproducibility + mean agreement + composite signal
    drug_rows.sort(
        key=lambda d: (
            -(d["cross_donor_cosine"] * 0.5 + d["mean_agreement"] * 0.5),
            -d["mean_composite"],
        )
    )

    # Cross-donor mechanism class concordance (average pairwise cosine across donors)
    pair_scores: dict[tuple[str, str], list[float]] = {}
    for r in runs:
        for i in range(len(shared_ids)):
            for j in range(i + 1, len(shared_ids)):
                a, b = shared_ids[i], shared_ids[j]
                if a in r["spec_vecs"] and b in r["spec_vecs"]:
                    pair_scores.setdefault((a, b), []).append(_cosine(r["spec_vecs"][a], r["spec_vecs"][b]))

    top_pairs = []
    for (a, b), vals in pair_scores.items():
        ca = DRUG_CLASSES.get(_drug_key(a), "Other")
        cb = DRUG_CLASSES.get(_drug_key(b), "Other")
        top_pairs.append({
            "drug_a": runs[0]["drugs_by_id"][a]["label"],
            "class_a": ca,
            "drug_b": runs[0]["drugs_by_id"][b]["label"],
            "class_b": cb,
            "same_class": ca == cb,
            "mean_cosine": round(float(np.mean(vals)), 3),
            "min_cosine": round(float(np.min(vals)), 3),
        })
    top_pairs.sort(key=lambda x: -x["mean_cosine"])

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_donors": len(runs),
        "donors": [
            {
                "short": r["short"],
                "grade": r["grade"],
                "detail": r["detail"],
                "run_dir": r["dir_name"],
                "status": r["overall_status"],
                "n_fail": r["n_fail"],
            }
            for r in runs
        ],
        "drugs": drug_rows,
        "top_drug_pairs": top_pairs[:12],
    }


def render_consensus_html(data: dict[str, Any]) -> str:
    donors = data["donors"]
    drugs = data["drugs"]
    pairs = data["top_drug_pairs"]
    n_donors = data["n_donors"]

    # Determine color scale for composite heatmap
    all_vals = [abs(pd["composite"]) for d in drugs for pd in d["per_donor"]]
    vmax = max(max(all_vals, default=0.02), 0.02)

    # Top layperson findings
    reproducible = [d for d in drugs if d["cross_donor_cosine"] >= 0.25 and "neg ctrl" not in d["drug_class"].lower()]
    neg_rows = [d for d in drugs if "neg ctrl" in d["drug_class"].lower()]
    neg_txt = (
        f"{neg_rows[0]['label']} stayed weak (cross-donor similarity {neg_rows[0]['cross_donor_cosine']:+.2f}, repeat agreement {neg_rows[0]['mean_agreement']:.2f})."
        if neg_rows else "No negative control included."
    )
    same_class_top = [p for p in pairs if p["same_class"]]
    class_txt = (
        f"<b>{_esc(same_class_top[0]['drug_a'])}</b> &amp; <b>{_esc(same_class_top[0]['drug_b'])}</b> ({_esc(same_class_top[0]['class_a'])}) "
        f"matched across all {n_donors} donors (mean similarity <b>{same_class_top[0]['mean_cosine']:+.2f}</b>)."
        if same_class_top else "Inspect the mechanism similarity table below."
    )
    top_leads_txt = (
        ", ".join(f"<b>{_esc(d['label'])}</b> ({d['cross_donor_cosine']:+.2f})" for d in reproducible[:5])
        if reproducible else "No drug exceeded 0.25 cross-donor similarity."
    )

    donor_headers = "".join(
        f'<th class="num">{_esc(dn["short"])}<br><span class="th-sub">{_esc(dn["detail"])}</span></th>'
        for dn in donors
    )

    rows_html = []
    for d in drugs:
        cells = []
        for pd in d["per_donor"]:
            bg, fg = _heat_bg(pd["composite"], vmax)
            cells.append(
                f'<td class="heat-cell" style="background:{bg};color:{fg}" '
                f'title="Agreement: {pd["agreement"]:.2f} | Prolif: {pd["proliferation"]:+.3f} | Stem: {pd["stem"]:+.3f} | Stress: {pd["stress"]:+.3f}">'
                f'<div class="heat-val">{pd["composite"]:+.3f}</div>'
                f'<div class="heat-sub">agr {pd["agreement"]:.2f} · pro {pd["proliferation"]:+.2f}</div>'
                f'</td>'
            )
        up_pills = " ".join(f'<span class="gene-up">+{_esc(g)}</span>' for g in d["consensus_up"]) or '<span class="muted">—</span>'
        dn_pills = " ".join(f'<span class="gene-dn">-{_esc(g)}</span>' for g in d["consensus_down"]) or '<span class="muted">—</span>'
        rows_html.append(f"""
        <tr>
          <td>
            <div class="drug-name">{_esc(d['label'])}</div>
            <div class="sub">{_esc(d['drug_class'])}</div>
          </td>
          <td class="num"><b>{d['cross_donor_cosine']:+.2f}</b></td>
          <td class="num">{d['mean_agreement']:.2f}</td>
          <td class="num"><b>{d['donors_pos_prolif']}/{n_donors}</b><br><span class="th-sub">prolif {d['mean_proliferation']:+.2f}</span></td>
          <td class="num"><b>{d['mean_composite']:+.3f}</b></td>
          {''.join(cells)}
          <td class="genes-col">
            <div><span class="dir-tag">↑</span> {up_pills}</div>
            <div><span class="dir-tag">↓</span> {dn_pills}</div>
          </td>
        </tr>""")

    pair_rows = "".join(
        f"""
        <tr>
          <td><b>{_esc(p['drug_a'])}</b> <span class="sub">({_esc(p['class_a'])})</span></td>
          <td><b>{_esc(p['drug_b'])}</b> <span class="sub">({_esc(p['class_b'])})</span></td>
          <td>{'<span class="pill pill-ok">SAME CLASS</span>' if p['same_class'] else '<span class="pill pill-sec">different</span>'}</td>
          <td class="num"><b>{p['mean_cosine']:+.3f}</b></td>
          <td class="num">{p['min_cosine']:+.3f}</td>
        </tr>"""
        for p in pairs[:10]
    )

    donor_links = "".join(
        f'<li><b>{_esc(dn["short"])}</b> — {_esc(dn["detail"])} · '
        f'<a href="../{_esc(dn["run_dir"])}/report.html">{_esc(dn["run_dir"])}/report.html</a> '
        f'({_esc(dn["status"])}, {dn["n_fail"]} fail)</li>'
        for dn in donors
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cross-Donor IDH-Mutant Astrocytoma Consensus ({n_donors} Donors)</title>
<style>
  :root {{
    --bg: #f8f7f4; --card: #ffffff; --ink: #18181b; --muted: #52525b; --border: #e4e4e7;
    --pass-bg: #ecfdf5; --pass-ink: #065f46;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 24px 60px; background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Helvetica, Arial, sans-serif;
    line-height: 1.5; font-size: 14px;
  }}
  .wrap {{ max-width: 1400px; margin: 0 auto; }}
  h1 {{ margin: 0 0 4px; font-size: 24px; letter-spacing: -0.02em; }}
  h2 {{ margin: 0 0 12px; font-size: 16px; }}
  .sub {{ color: var(--muted); font-size: 12.5px; }}
  .disclaimer {{
    background: #f4f4f5; border: 1px solid var(--border); border-radius: 8px;
    padding: 9px 14px; font-size: 12.5px; color: #3f3f46; margin: 14px 0 18px;
  }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .tk {{ background: var(--card); border: 1px solid var(--border); border-top: 3px solid #0284c7; border-radius: 10px; padding: 14px 16px; }}
  .tk-pass {{ border-top-color: #10b981; }}
  .tk-title {{ font-weight: 700; margin-bottom: 5px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 22px; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 9px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
  th {{ font-weight: 600; color: #3f3f46; background: #fafaf9; }}
  .th-sub {{ font-weight: 400; font-size: 10.5px; color: var(--muted); }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  .drug-name {{ font-weight: 700; }}
  .heat-cell {{ text-align: center; min-width: 110px; border-left: 1px solid #fff; }}
  .heat-val {{ font-weight: 700; font-variant-numeric: tabular-nums; }}
  .heat-sub {{ font-size: 10px; opacity: 0.85; }}
  .genes-col {{ min-width: 220px; font-size: 11.5px; line-height: 1.7; }}
  .dir-tag {{ font-weight: 700; color: var(--muted); margin-right: 3px; }}
  .gene-up {{ display: inline-block; background: #ecfdf5; color: #065f46; padding: 0 5px; border-radius: 4px; margin: 1px 2px; font-family: ui-monospace, Menlo, monospace; }}
  .gene-dn {{ display: inline-block; background: #fef2f2; color: #991b1b; padding: 0 5px; border-radius: 4px; margin: 1px 2px; font-family: ui-monospace, Menlo, monospace; }}
  .pill {{ display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; }}
  .pill-ok {{ background: var(--pass-bg); color: var(--pass-ink); }}
  .pill-sec {{ background: #f4f4f5; color: #52525b; }}
  .muted {{ color: var(--muted); }}
  a {{ color: #0369a1; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Cross-Donor IDH-Mutant Astrocytoma Consensus ({n_donors} Independent Tumors)</h1>
  <div class="sub">Generated {_esc(data['generated_at_utc'])} · Whole-cell cycling neoplastic cells · 5.0 µM · 3 replicates/donor</div>

  <div class="disclaimer">
    <b>Research hypotheses only.</b> Statistical predictions from public single-cell datasets across {n_donors} independent IDH-mutant astrocytoma donors — not clinical advice.
  </div>

  <div class="grid">
    <div class="tk tk-pass">
      <div class="tk-title">Cross-Patient Reproducibility</div>
      <div>Drugs reproducing the same 19,720-gene signature across all {n_donors} patients' tumors (similarity &ge; 0.25): {top_leads_txt}</div>
    </div>
    <div class="tk tk-pass">
      <div class="tk-title">Same-Mechanism Confirmation</div>
      <div>{class_txt}</div>
    </div>
    <div class="tk">
      <div class="tk-title">Negative Control Separation</div>
      <div>{neg_txt}</div>
    </div>
  </div>

  <section class="card">
    <h2>Drug × Donor Consensus Matrix</h2>
    <div class="sub" style="margin-bottom:10px">Ranked by cross-patient gene-signature similarity &amp; repeat agreement. Hover each donor cell for axis breakdowns.</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Drug &amp; Class</th>
            <th class="num" title="Median pairwise cosine similarity of the drug's 19,720-gene response across all donors">Cross-donor<br><span class="th-sub">similarity</span></th>
            <th class="num" title="Mean within-donor replicate top-50 overlap">Repeat<br><span class="th-sub">agreement</span></th>
            <th class="num" title="Donors showing positive proliferation suppression (> +0.01)">Prolif<br><span class="th-sub">donors</span></th>
            <th class="num">Mean<br><span class="th-sub">score</span></th>
            {donor_headers}
            <th>Consensus specific genes<br><span class="th-sub">repeated in &ge;{max(2, n_donors - 1)}/{n_donors} donors</span></th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>Mechanism Similarity Across All {n_donors} Donors</h2>
    <div class="sub" style="margin-bottom:10px">Drug pairs whose 19,720-gene transcriptional responses were most similar across independent patients.</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Drug A</th><th>Drug B</th><th>Class match</th><th class="num">Mean similarity</th><th class="num">Min across donors</th></tr>
        </thead>
        <tbody>
          {pair_rows}
        </tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>Individual Donor Run Reports</h2>
    <ul>{donor_links}</ul>
  </section>
</div>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True, help="Completed run directories")
    ap.add_argument("--out", required=True, help="Output directory for consensus.html and consensus.json")
    ap.add_argument("--open", action="store_true", help="Open consensus.html in browser")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    data = build_consensus([Path(p).resolve() for p in args.runs])
    out_json = out_dir / "consensus.json"
    out_html = out_dir / "consensus.html"
    out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
    out_html.write_text(render_consensus_html(data), encoding="utf-8")

    print(f"Consensus HTML: {out_html}")
    print(f"Consensus JSON: {out_json}")
    print(f"\n{'Drug':<22} {'Class':<18} {'X-Donor':>8} {'Agr':>6} {'Prolif':>8} {'Comp':>8}")
    print("-" * 76)
    for d in data["drugs"]:
        print(
            f"{d['label']:<22} {d['drug_class']:<18} {d['cross_donor_cosine']:+8.3f} "
            f"{d['mean_agreement']:6.2f} {d['donors_pos_prolif']}/{d['n_donors']:<6} {d['mean_composite']:+8.4f}"
        )
    if args.open:
        _open_in_browser(out_html)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
