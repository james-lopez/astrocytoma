"""Fixed values that CellGemma was trained with.

Everything in this module comes from the Hugging Face model card for
``google/cellgemma-e4b`` or from the CellGemma technical report (Table M.4).
Do not edit the preamble or the turn template: Google states that changing the
prompt template degrades predictions.
"""

from __future__ import annotations

from dataclasses import dataclass

MODEL_ID = "google/cellgemma-e4b"

# Verbatim from the model card. Do not paraphrase.
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Gemma 4 turn wrapper. Tokenize with add_special_tokens=False so <bos> is not doubled.
TURN_TEMPLATE = "<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
EOT_TOKEN = "<turn|>"
EOT_TOKEN_ID = 106  # id of <turn|> in the published tokenizer
EOS_TOKEN_ID = 1

# Sampling settings that match Google's evaluation setup. top_k / top_p come from the
# model's generation_config.json; they are passed explicitly so every backend samples
# the same way.
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 64
DEFAULT_MAX_NEW_TOKENS = 8192  # full-length prediction (~4,096 signed genes)
INTERACTIVE_MAX_NEW_TOKENS = 1024  # ~512 top genes; good for exploration
MAX_MODEL_LEN = 16384  # training context window; do not rely on the 131K config value

TOP_K_GENES = 1000  # genes listed in Source: and Mean Global prediction:

# Task indicator used by the ExpressionDecoder for the "mean global" residual task.
DECODER_TASK_ONE_HOT = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class DecoderInfo:
    """Metadata for one pretrained ExpressionDecoder shipped in the model repo."""

    name: str
    modality: str  # small_molecule | crispr | cytokine | clinical
    dataset: str
    assay: str
    perturbation_field: str
    # Library depth S used for count-depth normalization (technical report Table M.4).
    # None = bulk or pre-normalized data; see docs before using with your own data.
    library_depth: int | None
    pseudobulk_k: int | None
    bundled_controls: bool = False
    description: str = ""


DECODERS: dict[str, DecoderInfo] = {
    d.name: d
    for d in [
        DecoderInfo("tahoe", "small_molecule", "Tahoe-100M", "single-cell",
                    "drug", 1543, 20, True,
                    "Single-cell chemical screen across ~50 cancer cell lines."),
        DecoderInfo("emeraldbay", "small_molecule", "EmeraldBay", "single-cell",
                    "drug", 1988, 20, False,
                    "Single-cell cancer pharmacology screen (targeted drugs and combinations)."),
        DecoderInfo("sciplex", "small_molecule", "SciPlex 3", "single-cell (sci-RNA-seq3)",
                    "drug", 1063, 10, False,
                    "A549, K562 and MCF7 treated across concentrations."),
        DecoderInfo("l1000", "small_molecule", "LINCS L1000", "bulk (L1000)",
                    "drug", None, None, False,
                    "Bulk chemical screen. Do not mix with single-cell data."),
        DecoderInfo("k562", "crispr", "Nadig & Replogle Perturb-seq", "single-cell CRISPRi",
                    "knockdown", 12142, 3, True, "K562 CRISPRi knockdowns."),
        DecoderInfo("hepg2", "crispr", "Nadig & Replogle Perturb-seq", "single-cell CRISPRi",
                    "knockdown", 12142, 3, False, "HepG2 CRISPRi knockdowns."),
        DecoderInfo("jurkat", "crispr", "Nadig & Replogle Perturb-seq", "single-cell CRISPRi",
                    "knockdown", 12142, 3, False, "Jurkat CRISPRi knockdowns."),
        DecoderInfo("rpe1", "crispr", "Nadig & Replogle Perturb-seq", "single-cell CRISPRi",
                    "knockdown", 12142, 3, False, "RPE1 CRISPRi knockdowns."),
        DecoderInfo("norman", "crispr", "Norman combinatorial CRISPRa", "single-cell CRISPRa",
                    "activation", 12441, 3, False,
                    "K562 single and pairwise CRISPR activation."),
        DecoderInfo("vcc", "crispr", "Virtual Cell Challenge", "single-cell CRISPRi",
                    "knockdown", 52343, 3, False, "Human embryonic stem cell knockdowns."),
        DecoderInfo("parse", "cytokine", "Parse 10M PBMC", "single-cell",
                    "cytokine", 52998, 3, False, "PBMCs from multiple donors stimulated with cytokines."),
        DecoderInfo("dong", "cytokine", "Dong PBMC", "single-cell",
                    "cytokine", 2856, 3, False, "PBMC single and combinatorial cytokine stimulation."),
        DecoderInfo("tisch", "clinical", "TISCH2 clinical cohorts", "single-cell (pre-normalized)",
                    "clinical", None, None, False,
                    "Patient tumor microenvironment profiles under clinical therapies."),
    ]
}


def decoder_info(name: str) -> DecoderInfo:
    try:
        return DECODERS[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown decoder {name!r}. Choose one of: {', '.join(DECODERS)}"
        ) from exc
