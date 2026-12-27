"""Shared data objects exchanged between src/ and the Streamlit UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np

    ImageArray = np.ndarray[Any, Any]
else:
    ImageArray = Any

MediaType = Literal["image", "video"]
Verdict = Literal["Likely Real", "Inconclusive", "Likely AI-Manipulated"]


@dataclass
class ValidationResult:
    """Outcome of validating an uploaded image or video file."""

    is_valid: bool
    media_type: MediaType | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class FaceCrop:
    """A single detected face crop extracted in RGB format."""

    image: ImageArray
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in source frame pixels
    det_confidence: float
    frame_index: int = 0
    timestamp_s: float = 0.0


@dataclass
class FrameResult:
    """Classifier scores for one detected face crop."""

    face: FaceCrop
    fake_score: float
    real_score: float


@dataclass
class AnalysisResult:
    """Result object returned by analyze_image() and analyze_video()."""

    media_type: MediaType
    verdict: Verdict
    fake_score: float | None
    frames: list[FrameResult] = field(default_factory=list)
    frames_sampled: int = 0
    faces_found: int = 0
    model_id: str = ""
    processing_time_s: float = 0.0
    warnings: list[str] = field(default_factory=list)
