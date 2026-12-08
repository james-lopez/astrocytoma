# Astrocytoma — Local CellGemma Screening & CI Pipeline

Local Apple Silicon in-silico drug perturbation screening and quality-control pipeline for **IDH1-mutant grade 3 astrocytoma**, built on Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) running via MLX.

> **Research use only.** CellGemma outputs are statistical predictions from public single-cell datasets, not measurements on patient tissue and not clinical or medical advice. Every candidate requires experimental validation.

---

## Why This Pipeline Exists

Running CellGemma naively on public glioma datasets produces convincing-looking rankings that are often pure artifact:

1. **Assay mismatch (`snRNA-seq` vs whole-cell `scRNA-seq`):** The Tahoe drug decoder expects whole-cell 10x expression where ribosomal (`RPS`/`RPL`) and mitochondrial (`MT-`) genes sit near the top. Feeding single-nucleus RNA-seq (`snRNA-seq`, which strips cytoplasmic RNA) causes the model to spend most of its output pushing generic housekeeping genes UP and nuclear brain genes DOWN.
2. **Normal cell dilution:** Unfiltered tumor biopsies mix malignant astrocytoma cells with normal neurons, oligodendrocytes, and microglia.
3. **Silent failure modes:** Short token limits (`max_new_tokens=512`) truncate gene lists, generic pan-drug drift dominates top-changed genes unless background-subtracted, and unverified SMILES or missing calibration controls hide broken runs.

This repository packages a **whole-cell Grade 3 IDH-mutant neoplastic control** together with a **pre-flight + post-flight CI auditor** (`pipeline/screen_ci.py`) that blocks bad inputs before spending GPU time and flags drift, truncation, or low replicate agreement in a standalone HTML report.

---

## Requirements

- **Apple Silicon Mac** (M1/M2/M3/M4, **16 GB+ unified memory**; 24 GB recommended for 8-bit weights)
- **macOS** with Python 3.12+ (installed automatically via `uv` if needed)
- **~25 GB free disk** during setup (`google/cellgemma-e4b` download + MLX 8-bit conversion)

---

## Quick Start

```bash
git clone https://github.com/james-lopez/astrocytoma.git
cd astrocytoma

# 1. Create .venv, download google/cellgemma-e4b, and convert to MLX 8-bit
#    (uses tensor-by-tensor GPU realization to avoid Metal timeouts on 16-24 GB Macs)
./setup.sh --yes

# 2. Start the local MLX model server (:18790) and web app (:18792)
./start.sh --no-open --yes

# 3. Verify the control profile and drug panel pass pre-flight checks (no GPU needed)
.venv/bin/python pipeline/screen_ci.py preflight \
  --control controls/g3_idh_donor24_wholecell.json \
  --panel panels/idh1_panel_0.5uM.csv

# 4. Run the full 20-drug IDH1 astrocytoma screen and open report.html
.venv/bin/python pipeline/screen_ci.py run \
  --control controls/g3_idh_donor24_wholecell.json \
  --panel panels/idh1_panel_0.5uM.csv \
  --out runs/g3_donor24_screen \
  --replicates 3 \
  --max-new-tokens 1024 \
  --open
```

Stop the background servers anytime with `./stop.sh`, or open the local web UI at `http://127.0.0.1:18792/`.

---

## What's Included

| Path | Purpose |
| --- | --- |
| `controls/g3_idh_donor24_wholecell.json` | Whole-cell 10x 3′ v3 raw-UMI control profile: **20,060 author-labeled neoplastic cells** from a primary WHO Grade 3 IDH-mutant astrocytoma (`donor24`, CZ CELLxGENE Adult-Type Diffuse Glioma Atlas, CC-BY 4.0). `97.5%` Tahoe decoder gene coverage; median ribo rank `102`, MT rank `107`. |
| `controls/g3_idh_donor24_cycling.json` | Cycling sub-state control (**663 `Cycling G1/S` + `Cycling G2/M` neoplastic cells** from the same donor) for testing cell-cycle / anti-proliferative hypotheses. |
| `panels/idh1_panel_0.5uM.csv` | Curated 20-compound panel at `0.5 µM` with PubChem RDKit-canonical SMILES (positive calibration controls, DHODH/nucleotide stress, alkylators/hypomethylating agents, IDH1 inhibitors, PARP/PI3K/MET inhibitors, and an off-target negative control). |
| `pipeline/idh1_axes.json` | Pre-registered transcriptional readout axes (`proliferation`, `idh_stem_opc`, `glial_diff`, `immune_visibility`, `stress_cytostasis`, plus secondary `pi3k_mtor` and `met_signaling`). |
| `pipeline/screen_ci.py` | CLI (`preflight`, `run`, `report`) enforcing quality gates `P1`–`P5` and `Q1`–`Q4`, background-subtracting pan-drug drift, and writing a standalone interactive `report.html`. |
| `pipeline/build_h5ad.py`, `merge_h5ad.py` | Raw-integer count `.h5ad` conversion and multi-cohort merging utilities (refuses pre-normalized TPM/log matrices). |
| `scripts/convert_8bit_safe.py` | Safe MLX quantization wrapper that realizes tensors incrementally to prevent `kIOGPUCommandBufferCallbackErrorTimeout` on 16–24 GB Macs. |
| `src/cellgemma_kit/`, `service/` | CellGemma MLX toolkit and local FastAPI web app. |

---

## CI Quality Gates (`pipeline/screen_ci.py`)

**Pre-flight (before inference):**
- `P1` **Assay & cytoplasmic match** — fails `snRNA-seq` controls (depleted ribosomal/mitochondrial ranks)
- `P2` **Malignant purity** — checks for normal brain / immune cell mixing
- `P3` **Decoder gene coverage** — requires `>= 70%` Tahoe decoder gene overlap
- `P4` **RDKit SMILES & calibration controls** — validates canonical SMILES and presence of positive/negative calibration drugs
- `P5` **Axis expressibility** — verifies pre-registered readout targets are expressed in the control

**Post-flight (on completed runs):**
- `Q1` **Replicate self-consistency** — flags unstable low-agreement predictions across replicates
- `Q2` **Truncation check** — flags outputs clipped by `max_new_tokens`
- `Q3` **Housekeeping & pan-drug drift** — measures generic drift and computes background-subtracted drug-specific residuals
- `Q4` **Pre-registered axis scoring** — scores each drug across the axes in `pipeline/idh1_axes.json`

You can also audit any existing screen directory or web-app job without re-running inference:

```bash
.venv/bin/python pipeline/screen_ci.py report runs/g3_donor24_screen --open
```

---

## Attribution & License

- **Base model:** Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b)
- **Apple Silicon MLX runtime & web app:** adapted from [`robert-mcdermott/cellgemma-mlx`](https://github.com/robert-mcdermott/cellgemma-mlx) (Apache-2.0)
- **Public control dataset:** CZ CELLxGENE Adult-Type Diffuse Glioma Atlas (`collection 384e373e-4db1-4605-812f-d9da7cfd246f`, CC-BY 4.0)
- **License:** Apache-2.0 (see [`LICENSE`](LICENSE))
