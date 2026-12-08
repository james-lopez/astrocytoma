# astrocytoma

Local Apple Silicon in-silico drug screening and QC pipeline for **IDH1-mutant grade 3 astrocytoma**, running Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) via MLX.

> Research use only — statistical predictions from public single-cell data, not medical advice.

## Requirements

- Apple Silicon Mac (16 GB+ unified memory; 24 GB recommended)
- ~25 GB free disk for model download + MLX 8-bit conversion

## Quick Start

```bash
git clone https://github.com/james-lopez/astrocytoma.git
cd astrocytoma

# 1. Install deps, download google/cellgemma-e4b, convert to MLX 8-bit
./setup.sh --yes

# 2. Start local MLX server (:18790) and web UI (:18792)
./start.sh --no-open --yes

# 3. Pre-flight check (no GPU)
.venv/bin/python pipeline/screen_ci.py preflight \
  --control controls/g3_idh_donor24_wholecell.json \
  --panel panels/idh1_panel_0.5uM.csv

# 4. Run 20-drug screen + open report.html
.venv/bin/python pipeline/screen_ci.py run \
  --control controls/g3_idh_donor24_wholecell.json \
  --panel panels/idh1_panel_0.5uM.csv \
  --out runs/g3_donor24_screen \
  --replicates 3 \
  --max-new-tokens 1024 \
  --open
```

- **Web UI:** `http://127.0.0.1:18792/`
- **Stop servers:** `./stop.sh`
- **Audit an existing run:** `.venv/bin/python pipeline/screen_ci.py report runs/g3_donor24_screen --open`

## Repo Layout

- `controls/` — whole-cell 10x raw-UMI Grade 3 IDH-mutant astrocytoma neoplastic controls (`donor24`, CZ CELLxGENE CC-BY 4.0: `wholecell` 20,060 cells, `cycling` 663 cells)
- `panels/idh1_panel_0.5uM.csv` — 20-drug panel (PubChem RDKit-canonical SMILES + calibration controls)
- `runs/` — archived historical screen reports (`report.html`, `report.ci.json`, `summary.csv`)
- `pipeline/screen_ci.py` — pre-flight (`P1`–`P5`), post-flight (`Q1`–`Q4`), background-subtracted axis scoring, HTML report
- `pipeline/idh1_axes.json` — pre-registered readout gene axes
- `pipeline/build_h5ad.py`, `merge_h5ad.py` — raw-count `.h5ad` prep utilities
- `scripts/convert_8bit_safe.py` — incremental Metal-safe MLX quantization (wired into `setup.sh`)
- `src/cellgemma_kit/`, `service/` — MLX runtime and FastAPI web app

## Credits & License

- Model: [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b)
- MLX runtime & app adapted from [`robert-mcdermott/cellgemma-mlx`](https://github.com/robert-mcdermott/cellgemma-mlx) (Apache-2.0)
- Public single-cell control: CZ CELLxGENE Adult-Type Diffuse Glioma Atlas (CC-BY 4.0)
- License: Apache-2.0 (`LICENSE`)
