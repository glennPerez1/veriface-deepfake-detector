"""High-level analyze_image() and (Phase 5) analyze_video() pipeline orchestration."""

from __future__ import annotations

import time
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image

from src.aggregator import to_verdict
from src.classifier import predict_batch, uses_full_image_preprocessing
from src.config import DEFAULT_MODEL_ID, NUM_FRAMES, VERDICT_INCONCLUSIVE
from src.face_detector import detect_faces, select_primary_face
from src.schemas import AnalysisResult, FrameResult
from src.validation import load_image_rgb, validate_upload


def _resolve_image_rgb(
    image: str | Path | BinaryIO | np.ndarray | Image.Image,
) -> tuple[np.ndarray | None, list[str]]:
    """Validate and decode supported image inputs into an RGB uint8 NumPy array."""
    if isinstance(image, np.ndarray):
        if image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
            return None, [
                f"Expected a non-empty RGB image array (H, W, 3), got shape {image.shape}."
            ]
        return np.ascontiguousarray(image, dtype=np.uint8), []

    if isinstance(image, Image.Image):
        rgb = image.convert("RGB")
        return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)), []

    vr = validate_upload(image)
    if not vr.is_valid:
        return None, [vr.error or "Uploaded image failed validation."]
    if vr.media_type != "image":
        return None, [
            f"Expected an image file, got media_type='{vr.media_type}'."
        ]

    try:
        return load_image_rgb(image), list(vr.warnings)
    except ValueError as exc:
        return None, [str(exc)]


def analyze_image(
    image: str | Path | BinaryIO | np.ndarray | Image.Image,
    model_id: str = DEFAULT_MODEL_ID,
) -> AnalysisResult:
    """Analyze a single face image and return an AnalysisResult.

    Accepts a file path, file-like upload, RGB NumPy array, or PIL Image.
    """
    t0 = time.perf_counter()
    image_rgb, warnings = _resolve_image_rgb(image)
    if image_rgb is None:
        return AnalysisResult(
            media_type="image",
            verdict=VERDICT_INCONCLUSIVE,  # type: ignore[arg-type]
            fake_score=None,
            frames=[],
            frames_sampled=0,
            faces_found=0,
            model_id=model_id,
            processing_time_s=round(time.perf_counter() - t0, 4),
            warnings=warnings,
        )

    try:
        faces = detect_faces(image_rgb)
    except Exception as exc:
        warnings.append(f"Face detection failed: {exc}")
        return AnalysisResult(
            media_type="image",
            verdict=VERDICT_INCONCLUSIVE,  # type: ignore[arg-type]
            fake_score=None,
            frames=[],
            frames_sampled=1,
            faces_found=0,
            model_id=model_id,
            processing_time_s=round(time.perf_counter() - t0, 4),
            warnings=warnings,
        )

    if not faces:
        warnings.append("No face detected in the image.")
        return AnalysisResult(
            media_type="image",
            verdict=VERDICT_INCONCLUSIVE,  # type: ignore[arg-type]
            fake_score=None,
            frames=[],
            frames_sampled=1,
            faces_found=0,
            model_id=model_id,
            processing_time_s=round(time.perf_counter() - t0, 4),
            warnings=warnings,
        )

    primary_face, face_warnings = select_primary_face(faces)
    assert primary_face is not None
    warnings.extend(face_warnings)

    # CommunityForensics uses its own aspect-preserving resize + center-crop on full frames.
    # Keep primary_face for crop preview and warnings, matching the Track B evaluation setup.
    score_input: object = primary_face
    if uses_full_image_preprocessing(model_id):
        score_input = image_rgb
        if len(faces) > 1:
            warnings.append(
                "Note: the default CommunityForensics model scores the full framed image "
                "rather than only the largest cropped face."
            )

    try:
        fake_scores = predict_batch([score_input], model_id=model_id)  # type: ignore[list-item]
    except Exception as exc:
        warnings.append(f"Model failed to load or score image ({model_id}): {exc}")
        return AnalysisResult(
            media_type="image",
            verdict=VERDICT_INCONCLUSIVE,  # type: ignore[arg-type]
            fake_score=None,
            frames=[],
            frames_sampled=1,
            faces_found=len(faces),
            model_id=model_id,
            processing_time_s=round(time.perf_counter() - t0, 4),
            warnings=warnings,
        )

    fake_score = float(fake_scores[0])
    real_score = max(0.0, min(1.0, 1.0 - fake_score))
    frame_result = FrameResult(
        face=primary_face,
        fake_score=fake_score,
        real_score=real_score,
    )

    return AnalysisResult(
        media_type="image",
        verdict=to_verdict(fake_score),
        fake_score=fake_score,
        frames=[frame_result],
        frames_sampled=1,
        faces_found=len(faces),
        model_id=model_id,
        processing_time_s=round(time.perf_counter() - t0, 4),
        warnings=warnings,
    )


def analyze_video(
    path: str | Path,
    model_id: str = DEFAULT_MODEL_ID,
    num_frames: int = NUM_FRAMES,
) -> AnalysisResult:
    """Analyze a video clip. Implemented in Phase 5."""
    raise NotImplementedError("analyze_video() will be implemented in Phase 5.")
