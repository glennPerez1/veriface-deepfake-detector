"""Face detection and margin cropping using MediaPipe Face Detector."""

from __future__ import annotations

from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from src.config import (
    BLAZE_FACE_MODEL_PATH,
    FACE_MARGIN,
    FACE_MIN_CONFIDENCE,
    MIN_FACE_PX,
)
from src.schemas import FaceCrop

_DETECTOR_CACHE: dict[tuple[str, float], mp_vision.FaceDetector] = {}


def _get_detector(
    model_path: str | Path, min_confidence: float
) -> mp_vision.FaceDetector:
    """Create or reuse a MediaPipe FaceDetector for a model path and threshold."""
    resolved = Path(model_path).resolve()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(
            f"MediaPipe face detector model not found at {resolved}. "
            "Expected models/blaze_face_short_range.tflite."
        )

    cache_key = (str(resolved), round(float(min_confidence), 4))
    detector = _DETECTOR_CACHE.get(cache_key)
    if detector is None:
        base_options = mp_python.BaseOptions(model_asset_path=str(resolved))
        options = mp_vision.FaceDetectorOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            min_detection_confidence=float(min_confidence),
        )
        detector = mp_vision.FaceDetector.create_from_options(options)
        _DETECTOR_CACHE[cache_key] = detector
    return detector


def close_detector_cache() -> None:
    """Release all cached MediaPipe FaceDetector instances."""
    for detector in _DETECTOR_CACHE.values():
        try:
            detector.close()
        except Exception:
            pass
    _DETECTOR_CACHE.clear()


def _bbox_area(face: FaceCrop) -> int:
    """Compute pixel area of a FaceCrop bounding box."""
    x1, y1, x2, y2 = face.bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def _expand_and_clamp_bbox(
    origin_x: float,
    origin_y: float,
    width: float,
    height: float,
    img_w: int,
    img_h: int,
    margin: float,
) -> tuple[int, int, int, int]:
    """Expand a face box by margin on each side and clamp within image bounds."""
    pad_w = width * margin
    pad_h = height * margin

    x1 = max(0, int(round(origin_x - pad_w)))
    y1 = max(0, int(round(origin_y - pad_h)))
    x2 = min(img_w, int(round(origin_x + width + pad_w)))
    y2 = min(img_h, int(round(origin_y + height + pad_h)))
    return (x1, y1, x2, y2)


def detect_faces(
    image_rgb: np.ndarray,
    *,
    min_confidence: float = FACE_MIN_CONFIDENCE,
    margin: float = FACE_MARGIN,
    frame_index: int = 0,
    timestamp_s: float = 0.0,
    model_path: str | Path = BLAZE_FACE_MODEL_PATH,
) -> list[FaceCrop]:
    """Detect faces in an RGB image and return margin-padded crops sorted largest-first.

    Args:
        image_rgb: Input image as an RGB uint8 NumPy array of shape (H, W, 3).
            OpenCV BGR frames must be converted to RGB before calling this function.
        min_confidence: Minimum MediaPipe detection score to keep.
        margin: Fractional padding added around each side of the detected face box.
        frame_index: Source frame index stored on each FaceCrop (0 for still images).
        timestamp_s: Source frame timestamp in seconds (0.0 for still images).
        model_path: Path to blaze_face_short_range.tflite.

    Returns:
        List of FaceCrop objects sorted by bounding box area descending (largest first).
        Returns an empty list when no face meets min_confidence.
    """
    if image_rgb is None or not isinstance(image_rgb, np.ndarray) or image_rgb.size == 0:
        raise ValueError("image_rgb must be a non-empty NumPy array.")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(
            f"image_rgb must have shape (H, W, 3), got {image_rgb.shape}."
        )
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}.")
    if not (0.0 <= min_confidence <= 1.0):
        raise ValueError(f"min_confidence must be in [0, 1], got {min_confidence}.")

    rgb_u8 = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    img_h, img_w = rgb_u8.shape[:2]

    detector = _get_detector(model_path, min_confidence)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_u8)
    result = detector.detect(mp_image)

    crops: list[FaceCrop] = []
    for detection in result.detections or []:
        det_conf = float(detection.categories[0].score) if detection.categories else 0.0
        if det_conf < min_confidence:
            continue

        bbox_raw = detection.bounding_box
        x1, y1, x2, y2 = _expand_and_clamp_bbox(
            origin_x=float(bbox_raw.origin_x),
            origin_y=float(bbox_raw.origin_y),
            width=float(bbox_raw.width),
            height=float(bbox_raw.height),
            img_w=img_w,
            img_h=img_h,
            margin=margin,
        )
        if x2 <= x1 or y2 <= y1:
            continue

        crops.append(
            FaceCrop(
                image=rgb_u8[y1:y2, x1:x2].copy(),
                bbox=(x1, y1, x2, y2),
                det_confidence=det_conf,
                frame_index=frame_index,
                timestamp_s=timestamp_s,
            )
        )

    crops.sort(key=_bbox_area, reverse=True)
    return crops


def select_primary_face(
    faces: list[FaceCrop], *, min_face_px: int = MIN_FACE_PX
) -> tuple[FaceCrop | None, list[str]]:
    """Select the largest detected face and emit warnings for multi-face or tiny crops."""
    if not faces:
        return None, ["No face detected."]

    warnings: list[str] = []
    if len(faces) > 1:
        warnings.append(
            f"Detected {len(faces)} faces; analyzing the largest one."
        )

    primary = faces[0]
    crop_h, crop_w = primary.image.shape[:2]
    if min(crop_h, crop_w) < min_face_px:
        warnings.append(
            f"Detected face is small ({crop_w}x{crop_h} px < {min_face_px} px); "
            "scores may be less reliable."
        )

    return primary, warnings
