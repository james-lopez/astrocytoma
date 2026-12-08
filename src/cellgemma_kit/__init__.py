"""cellgemma_kit: run Google DeepMind's CellGemma on an Apple silicon Mac with MLX.

Research use only. CellGemma predictions are hypotheses that need laboratory validation
and must not be used for clinical diagnosis, patient care or medical decisions.
"""

__version__ = "0.1.0"

from .backends import SamplingConfig, make_backend  # noqa: E402
from .constants import DECODERS, MODEL_ID, PREAMBLE  # noqa: E402
from .controls import ControlProfile, bundled_control  # noqa: E402
from .hub import AssetStore  # noqa: E402
from .pipeline import CellGemma, Perturbation, PredictionSet  # noqa: E402

__all__ = [
    "AssetStore",
    "CellGemma",
    "ControlProfile",
    "DECODERS",
    "MODEL_ID",
    "PREAMBLE",
    "Perturbation",
    "PredictionSet",
    "SamplingConfig",
    "bundled_control",
    "make_backend",
    "__version__",
]
