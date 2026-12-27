"""Video metadata inspection and evenly spaced frame sampling with OpenCV."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import NUM_FRAMES


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image array to RGB."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Cannot convert an empty image from BGR to RGB.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(
            f"Expected a 3-channel BGR image (H, W, 3), got shape {image_bgr.shape}."
        )
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def get_video_metadata(video_path: str | Path) -> dict[str, Any]:
    """Read basic metadata (fps, frame_count, duration_s, width, height) from a video."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise ValueError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else None

        raw_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = int(round(raw_count)) if math.isfinite(raw_count) and raw_count > 0 else 0

        width = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))))
        height = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))

        duration_s: float | None = None
        if fps is not None and frame_count > 0:
            duration_s = frame_count / fps

        return {
            "fps": fps,
            "frame_count": frame_count,
            "duration_s": duration_s,
            "width": width,
            "height": height,
        }
    finally:
        cap.release()


def _compute_sample_indices(total_frames: int, num_frames: int) -> list[int]:
    """Return evenly spaced, strictly increasing frame indices in [0, total_frames - 1]."""
    if total_frames <= 0:
        return []
    if total_frames <= num_frames:
        return list(range(total_frames))
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    # Deduplicate while preserving order.
    return list(dict.fromkeys(int(i) for i in indices))


def _sample_sequentially(
    video_path: Path, num_frames: int, fps: float | None
) -> list[tuple[int, float, np.ndarray]]:
    """Fallback sampler when container metadata reports an unknown frame count."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        total = 0
        while cap.grab():
            total += 1
    finally:
        cap.release()

    if total == 0:
        raise ValueError("Video contains no readable frames.")

    target_set = set(_compute_sample_indices(total, num_frames))
    samples: list[tuple[int, float, np.ndarray]] = []

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None or frame_bgr.size == 0:
                break
            if idx in target_set:
                timestamp_s = round(idx / fps, 4) if fps else 0.0
                samples.append((idx, timestamp_s, bgr_to_rgb(frame_bgr)))
            idx += 1
    finally:
        cap.release()

    if not samples:
        raise ValueError("Video contains no readable frames.")
    return samples


def sample_frames(
    video_path: str | Path, num_frames: int = NUM_FRAMES
) -> list[tuple[int, float, np.ndarray]]:
    """Sample evenly spaced RGB frames from a video.

    Args:
        video_path: Path to a readable video file.
        num_frames: Maximum number of frames to sample (>= 1).

    Returns:
        List of (frame_index, timestamp_s, frame_rgb) tuples ordered by frame_index.
        Every frame is converted from OpenCV BGR to RGB before returning.
    """
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}.")

    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise ValueError(f"Video file not found: {video_path}")

    meta = get_video_metadata(path)
    fps: float | None = meta["fps"]
    total_frames: int = meta["frame_count"]

    if total_frames <= 0:
        return _sample_sequentially(path, num_frames, fps)

    target_indices = _compute_sample_indices(total_frames, num_frames)
    samples: list[tuple[int, float, np.ndarray]] = []

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        for idx in target_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None or frame_bgr.size == 0:
                continue
            timestamp_s = round(idx / fps, 4) if fps else 0.0
            samples.append((idx, timestamp_s, bgr_to_rgb(frame_bgr)))
    finally:
        cap.release()

    # Some codecs advertise frame counts that don't seek reliably; retry sequentially.
    if not samples:
        return _sample_sequentially(path, num_frames, fps)

    return samples
