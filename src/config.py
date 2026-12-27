"""Central configuration and starting threshold values for VeriFace.

Values match Section 6 of the VeriFace Build Blueprint and should be tuned
only on the held-out tuning split during evaluation.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
SAMPLES_DIR: Path = ASSETS_DIR / "samples"
BLAZE_FACE_MODEL_PATH: Path = MODELS_DIR / "blaze_face_short_range.tflite"

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
MODEL_A_ID: str = "dima806/deepfake_vs_real_image_detection"
MODEL_B_ID: str = "prithivMLmods/Deepfake-Detect-Siglip2"
MODEL_C_ID: str = "buildborderless/CommunityForensics-DeepfakeDet-ViT"
FINE_TUNED_MODEL_ID: str = "Glenn115/veriface-community-forensics-finetuned"  # Private HF repo
DEFAULT_MODEL_ID: str = FINE_TUNED_MODEL_ID  # Approved after validation-threshold check


def _detect_device() -> str:
    """Return 'cuda' when PyTorch sees a GPU, otherwise 'cpu'."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


DEVICE: str = _detect_device()

# ---------------------------------------------------------------------------
# Upload & video sampling limits
# ---------------------------------------------------------------------------
NUM_FRAMES: int = 16
MAX_VIDEO_SECONDS: int = 30
MAX_UPLOAD_MB: int = 50

# ---------------------------------------------------------------------------
# Face detection & batching
# ---------------------------------------------------------------------------
FACE_MIN_CONFIDENCE: float = 0.6
FACE_MARGIN: float = 0.25
MIN_FACE_PX: int = 80
BATCH_SIZE: int = 8

# ---------------------------------------------------------------------------
# Verdicts, thresholds & aggregation
# ---------------------------------------------------------------------------
VERDICT_REAL: str = "Likely Real"
VERDICT_INCONCLUSIVE: str = "Inconclusive"
VERDICT_MANIPULATED: str = "Likely AI-Manipulated"

REAL_MAX: float = 0.05  # Fake score below this: Likely Real (validation-selected)
FAKE_MIN: float = 0.90  # Fake score above this: Likely AI-Manipulated (validation-selected)
TOP_K_FRACTION: float = 0.3  # Share of most suspicious frames used in aggregation
MIN_VALID_FRAMES: int = 5  # Fewer valid frames than this: Inconclusive

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED: int = 42
