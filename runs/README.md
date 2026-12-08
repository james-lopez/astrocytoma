# Historical Screen Runs

Each folder stores the archived report (`report.html`), machine-readable CI audit (`report.ci.json`), and drug table (`summary.csv`). Large per-replicate gene vectors stay gitignored locally.

| Run | Date | Control | Panel & Settings | Status | Key Takeaway |
| --- | --- | --- | --- | --- | --- |
| [`run1_113R1_snrna`](run1_113R1_snrna/report.html) | 2026-12-07 | `113_R1` (snRNA-seq, pooled nuclei, Grade 2) | 14 drugs, `0.5 µM`, 512 tokens | `FAIL` | Nuclei-only input caused 58% generic housekeeping drift (`P1`, `Q1`, `Q2`, `Q3` failed). Motivated switching to whole-cell Grade 3 neoplastic cells. |
| [`run2_g3_idh_wholecell`](run2_g3_idh_wholecell/report.html) | 2026-12-07 | `donor24` (whole-cell 10x, 20,060 neoplastic cells, Grade 3) | 20 drugs, `0.5 µM`, 3 reps, 1,024 tokens | `FAIL` | Fixed assay match (`P1`–`P3` pass) and cut housekeeping drift to 22% (`Q3` pass) with real pharmacology (Bortezomib heat-shock, Decitabine `B2M`, Brequinar `SOX2`), but 10/20 drugs clipped at 1,024 tokens (`Q2`) and repeats varied (`Q1`). |
