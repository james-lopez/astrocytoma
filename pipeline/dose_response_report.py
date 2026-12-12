#!/usr/bin/env python3
"""Dose-response summary & HTML report for Run 7 (0.05 -> 0.5 -> 5.0 uM)."""

from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DOSES = [("0.05uM", "0.05 µM"), ("0.5uM", "0.5 µM"), ("5uM", "5.0 µM")]
DRUGS = [
    ("temozolomide", "Temozolomide", "Alkylator"),
    ("azacitidine", "Azacitidine", "DNMT1"),
    ("talazoparib", "Talazoparib", "PARP"),
    ("vorasidenib", "Vorasidenib", "IDH1/2"),
    ("ibrutinib", "Ibrutinib", "BTK (neg ctrl)"),
]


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()

    ci = json.loads((args.run_dir / "report.ci.json").read_text(encoding="utf-8"))
    by_id: dict[str, dict[str, Any]] = {d["id"]: d for d in ci.get("drugs", [])}

    rows_out = []
    print(f"\n{'Drug':16s} {'Class':16s} | {'0.05uM (Agr/Comp/Prolif)':25s} | {'0.5uM (Agr/Comp/Prolif)':25s} | {'5.0uM (Agr/Comp/Prolif)':25s} | Trend")
    print("-" * 124)

    tr_html = []
    for key, label, cls in DRUGS:
        pts = []
        cells = []
        for suffix, dlabel in DOSES:
            d = by_id.get(f"{key}_{suffix}", {})
            agr = float(d.get("replicate_overlap_top50", 0.0))
            comp = float(d.get("idh1_composite_specific", 0.0))
            axes = d.get("axes", {})
            prol = float(axes.get("proliferation", {}).get("specific", 0.0))
            stress = float(axes.get("stress_cytostasis", {}).get("specific", 0.0))
            pts.append({"dose": dlabel, "agr": round(agr, 3), "comp": round(comp, 4), "prolif": round(prol, 4), "stress": round(stress, 4)})
            cells.append(f"{agr:.2f} / {comp:+.4f} / {prol:+.4f}")

        # Monotonic check on agreement & composite/stress
        mono_agr = pts[0]["agr"] <= pts[1]["agr"] <= pts[2]["agr"] and (pts[2]["agr"] - pts[0]["agr"]) >= 0.05
        mono_comp = pts[0]["comp"] <= pts[1]["comp"] <= pts[2]["comp"] and (pts[2]["comp"] - pts[0]["comp"]) >= 0.002
        trend = "MONOTONIC ↑" if (mono_agr or mono_comp) else ("STEP-UP @5µM" if pts[2]["agr"] > pts[0]["agr"] + 0.08 else "FLAT / NOISE")
        rows_out.append({"drug": label, "class": cls, "points": pts, "trend": trend})
        print(f"{label:16s} {cls:16s} | {cells[0]:25s} | {cells[1]:25s} | {cells[2]:25s} | {trend}")

        badge_cls = "ok" if "MONOTONIC" in trend else ("mid" if "STEP" in trend else "flat")
        td_cells = "".join(
            f"<td><b>{p['agr']:.2f}</b> agr<br>comp {p['comp']:+.4f}<br>prolif {p['prolif']:+.4f} · stress {p['stress']:+.4f}</td>"
            for p in pts
        )
        tr_html.append(
            f"<tr><td><b>{html.escape(label)}</b><br><span class='sub'>{html.escape(cls)}</span></td>"
            f"{td_cells}<td><span class='badge {badge_cls}'>{html.escape(trend)}</span></td></tr>"
        )

    donor_id = ci.get("provenance", {}).get("control_cell_id", "unknown")
    overall_str = ci.get("overall", {}).get("headline", str(ci.get("overall")))
    out_json = args.run_dir / "dose_response.json"
    out_json.write_text(json.dumps({"donor": donor_id, "overall": ci.get("overall"), "drugs": rows_out}, indent=2), encoding="utf-8")

    out_html = args.run_dir / "dose_response.html"
    out_html.write_text(
        f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Run 7 Dose-Response</title>
<style>
body{{font:14px/1.5 system-ui,-apple-system,sans-serif;background:#0b1018;color:#e8f0f8;max-width:1050px;margin:32px auto;padding:0 18px}}
h1{{margin:0 0 6px;font-size:24px}} .sub{{color:#8da2b8;font-size:12px}}
table{{width:100%;border-collapse:collapse;margin-top:20px;background:#121a26;border-radius:10px;overflow:hidden}}
th,td{{padding:12px 14px;border-bottom:1px solid #1e2a3b;text-align:left;vertical-align:top}}
th{{background:#162233;color:#9cc2e6;font-size:12px;text-transform:uppercase;letter-spacing:.05em}}
.badge{{display:inline-block;padding:4px 9px;border-radius:999px;font-weight:700;font-size:11px}}
.badge.ok{{background:#0f3a29;color:#5eeaa8}} .badge.mid{{background:#3b2d0f;color:#ffd066}} .badge.flat{{background:#2b2330;color:#c2a8cc}}
</style></head><body>
<h1>Run 7 — Dose-Response Curve (0.05 → 0.5 → 5.0 µM)</h1>
<p class="sub">Control: {html.escape(str(donor_id))} · Overall CI status: <b>{html.escape(str(overall_str))}</b></p>
<table><thead><tr><th>Drug</th><th>0.05 µM</th><th>0.5 µM</th><th>5.0 µM</th><th>Dose Trend</th></tr></thead>
<tbody>{''.join(tr_html)}</tbody></table>
</body></html>""",
        encoding="utf-8",
    )
    print(f"\nDose-response HTML: {out_html}")
    if args.open:
        _open_in_browser(out_html)


if __name__ == "__main__":
    main()
