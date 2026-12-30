"""High-level analyze_image() and analyze_video() pipeline orchestration."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np
from PIL import Image

from src.aggregator import AggMethod, aggregate_scores, to_verdict
from src.classifier import predict_batch, uses_full_image_preprocessing
from src.config import (
    DEFAULT_MODEL_ID,
    FACE_MARGIN,
    MIN_VALID_FRAMES,
    NUM_FRAMES,
    VERDICT_INCONCLUSIVE,
)
from src.face_detector import detect_faces, select_primary_face, track_primary_person
from src.schemas import AnalysisResult, FrameResult
from src.validation import load_image_rgb, validate_upload
from src.video import sample_frames

VideoScoreMode = Literal["auto", "full", "crop"]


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


def _materialize_temp_video(video_input: BinaryIO) -> tuple[Path, str]:
    """Write a file-like video upload to a temporary file that caller must delete."""
    filename = str(getattr(video_input, "name", "upload.mp4"))
    suffix = Path(filename).suffix.lower() or ".mp4"
    if hasattr(video_input, "getvalue"):
        data = video_input.getvalue()
    else:
        if hasattr(video_input, "seek"):
            video_input.seek(0)
        data = video_input.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(bytes(data))
        return Path(tmp.name), filename


def _safe_unlink(path: Path | None) -> None:
    if path is None:
        return
    try:
        if path.exists():
            os.unlink(path)
    except OSError:
        pass


def analyze_video(
    path: str | Path | BinaryIO,
    model_id: str = DEFAULT_MODEL_ID,
    num_frames: int = NUM_FRAMES,
    *,
    score_mode: VideoScoreMode = "full",
    agg_method: AggMethod = "median",
    crop_margin: float = FACE_MARGIN,
    delete_after: bool = False,
) -> AnalysisResult:
    """Analyze a video clip by sampling frames, tracking the primary person, and aggregating.

    Always deletes temporary files created from file-like uploads (and deletes `path`
    when `delete_after=True`) inside a `finally:` block.
    """
    t0 = time.perf_counter()
    warnings: list[str] = []
    temp_path_to_delete: Path | None = None
    video_path: Path | None = None

    try:
        if isinstance(path, (str, Path)):
            video_path = Path(path)
            if delete_after:
                temp_path_to_delete = video_path
            vr = validate_upload(video_path)
        elif path is None:
            vr = validate_upload(None)
        else:
            vr = validate_upload(path)
            if vr.is_valid and vr.media_type == "video":
                video_path, _ = _materialize_temp_video(path)
                temp_path_to_delete = video_path

        if not vr.is_valid:
            warnings.append(vr.error or "Uploaded video failed validation.")
            return AnalysisResult(
                media_type="video",
                verdict=VERDICT_INCONCLUSIVE,  # type: ignore[arg-type]
                fake_score=None,
                frames=[],
                frames_sampled=0,
                faces_found=0,
                model_id=model_id,
                processing_time_s=round(time.perf_counter() - t0, 4),
                warnings=warnings,
            )

        if vr.media_type != "video":
            warnings.append(f"Expected a video file, got media_type='{vr.media_type}'.")
            return AnalysisResult(
                media_type="video",
                verdict=VERDICT_INCONCLUSIVE,  # type: ignore[arg-type]
                fake_score=None,
                frames=[],
                frames_sampled=0,
                faces_found=0,
                model_id=model_id,
                processing_time_s=round(time.perf_counter() - t0, 4),
                warnings=warnings,
            )

        warnings.extend(vr.warnings)
        assert video_path is not None

        try:
            sampled = sample_frames(video_path, num_frames=num_frames)
        except Exception as exc:
            warnings.append(f"Could not sample frames from video: {exc}")
            return AnalysisResult(
                media_type="video",
                verdict=VERDICT_INCONCLUSIVE,  # type: ignore[arg-type]
                fake_score=None,
                frames=[],
                frames_sampled=0,
                faces_found=0,
                model_id=model_id,
                processing_time_s=round(time.perf_counter() - t0, 4),
                warnings=warnings,
            )

        frames_sampled = len(sampled)
        frame_rgb_by_idx: dict[int, np.ndarray] = {}
        frame_detections: list[list] = []
        try:
            for f_idx, ts, f_rgb in sampled:
                frame_rgb_by_idx[f_idx] = f_rgb
                dets = detect_faces(
                    f_rgb,
                    margin=crop_margin,
                    frame_index=f_idx,
                    timestamp_s=ts,
                )
                frame_detections.append(dets)
        except Exception as exc:
            warnings.append(f"Face detection failed on video frames: {exc}")
            return AnalysisResult(
                media_type="video",
                verdict=VERDICT_INCONCLUSIVE,  # type: ignore[arg-type]
                fake_score=None,
                frames=[],
                frames_sampled=frames_sampled,
                faces_found=0,
                model_id=model_id,
                processing_time_s=round(time.perf_counter() - t0, 4),
                warnings=warnings,
            )

        tracked_crops, max_faces, track_warnings = track_primary_person(frame_detections)
        warnings.extend(track_warnings)

        if not tracked_crops:
            warnings.append("No face detected in any sampled frame.")
            return AnalysisResult(
                media_type="video",
                verdict=VERDICT_INCONCLUSIVE,  # type: ignore[arg-type]
                fake_score=None,
                frames=[],
                frames_sampled=frames_sampled,
                faces_found=0,
                model_id=model_id,
                processing_time_s=round(time.perf_counter() - t0, 4),
                warnings=warnings,
            )

        resolved_mode: Literal["full", "crop"]
        if score_mode == "auto":
            resolved_mode = "full" if uses_full_image_preprocessing(model_id) else "crop"
        elif score_mode in ("full", "crop"):
            resolved_mode = score_mode
        else:
            raise ValueError(f"Invalid score_mode '{score_mode}'. Expected 'auto', 'full', or 'crop'.")

        if resolved_mode == "full":
            score_inputs = [frame_rgb_by_idx[fc.frame_index] for fc in tracked_crops]
            if max_faces > 1:
                warnings.append(
                    "Note: full-frame scoring includes all visible people in the frame "
                    "rather than isolating only the tracked face crop."
                )
        else:
            score_inputs = tracked_crops

        try:
            scores = predict_batch(score_inputs, model_id=model_id)
        except Exception as exc:
            warnings.append(f"Model failed to load or score video ({model_id}): {exc}")
            return AnalysisResult(
                media_type="video",
                verdict=VERDICT_INCONCLUSIVE,  # type: ignore[arg-type]
                fake_score=None,
                frames=[],
                frames_sampled=frames_sampled,
                faces_found=len(tracked_crops),
                model_id=model_id,
                processing_time_s=round(time.perf_counter() - t0, 4),
                warnings=warnings,
            )

        frame_results = [
            FrameResult(
                face=fc,
                fake_score=float(sc),
                real_score=max(0.0, min(1.0, 1.0 - float(sc))),
            )
            for fc, sc in zip(tracked_crops, scores)
        ]

        if len(frame_results) < MIN_VALID_FRAMES:
            warnings.append(
                f"Only {len(frame_results)} valid face frame(s) found "
                f"(minimum {MIN_VALID_FRAMES} required); returning Inconclusive."
            )
            return AnalysisResult(
                media_type="video",
                verdict=VERDICT_INCONCLUSIVE,  # type: ignore[arg-type]
                fake_score=None,
                frames=frame_results,
                frames_sampled=frames_sampled,
                faces_found=len(frame_results),
                model_id=model_id,
                processing_time_s=round(time.perf_counter() - t0, 4),
                warnings=warnings,
            )

        agg_score = aggregate_scores(scores, method=agg_method)
        verdict = to_verdict(agg_score)

        return AnalysisResult(
            media_type="video",
            verdict=verdict,
            fake_score=agg_score,
            frames=frame_results,
            frames_sampled=frames_sampled,
            faces_found=len(frame_results),
            model_id=model_id,
            processing_time_s=round(time.perf_counter() - t0, 4),
            warnings=warnings,
        )
    finally:
        _safe_unlink(temp_path_to_delete)
