# Historical Screen Runs

Each folder stores the archived report (`report.html`), machine-readable CI audit (`report.ci.json`), and drug table (`summary.csv`). Large per-replicate gene vectors stay gitignored locally.

| Run | Date | Control | Panel & Settings | Status | Key Takeaway |
| --- | --- | --- | --- | --- | --- |
| [`run1_113R1_snrna`](run1_113R1_snrna/report.html) | 2026-12-07 | `113_R1` (snRNA-seq, pooled nuclei, Grade 2) | 14 drugs, `0.5 µM`, 512 tokens | `FAIL` | Nuclei-only input caused 58% generic housekeeping drift (`P1`, `Q2`, `Q3` failed). Motivated switching to whole-cell Grade 3 neoplastic cells. |
| [`run2_g3_idh_wholecell`](run2_g3_idh_wholecell/report.html) | 2026-12-07 | `donor24` (whole-cell 10x, 20,060 neoplastic cells, Grade 3) | 20 drugs, `0.5 µM`, 3 reps, 1,024 tokens, `T=0.7` | `FAIL` | Fixed assay match (`P1`–`P3` pass) and cut housekeeping drift to 22% (`Q3` pass) with real pharmacology (Bortezomib heat-shock, Decitabine `B2M`, Brequinar `SOX2`), but `0.5 µM` + `T=0.7` on quiescent cells had low repeat agreement (`Q1` failed, median 0.07). |
| [`run3_pilot_cycling_5uM`](run3_pilot_cycling_5uM/report.html) | 2026-12-07 | `donor24` cycling (whole-cell 10x, 663 cycling neoplastic cells, Grade 3) | 5-drug calibration pilot, `5.0 µM`, 3 reps, 2,048 tokens, `T=0.5` | `WARN` (`0` fails) | All core gates passed (`P1`–`P3`, `Q1`, `Q3`, `Q4`): housekeeping drift dropped to 14%, active drugs repeated well (Decitabine 0.47, Bortezomib 0.36, Panobinostat 0.28) while negative control Ibrutinib stayed low (0.12). Confirmed 1,024 tokens captures balanced top 256 up + 256 down genes. |
