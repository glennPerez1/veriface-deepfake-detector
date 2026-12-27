"""Tests for src.face_detector (Phase 2)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src import face_detector
from src.config import BLAZE_FACE_MODEL_PATH, MIN_FACE_PX
from src.face_detector import (
    _expand_and_clamp_bbox,
    detect_faces,
    select_primary_face,
)
from src.schemas import FaceCrop


def test_model_asset_exists() -> None:
    assert BLAZE_FACE_MODEL_PATH.exists(), (
        f"Missing MediaPipe model at {BLAZE_FACE_MODEL_PATH}"
    )
    assert BLAZE_FACE_MODEL_PATH.stat().st_size > 100_000


def test_detect_faces_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        detect_faces(np.empty((0, 0, 3), dtype=np.uint8))

    with pytest.raises(ValueError):
        detect_faces(np.zeros((100, 100), dtype=np.uint8))  # grayscale, not RGB

    with pytest.raises(ValueError):
        detect_faces(np.zeros((100, 100, 3), dtype=np.uint8), margin=-0.1)

    with pytest.raises(ValueError):
        detect_faces(np.zeros((100, 100, 3), dtype=np.uint8), min_confidence=1.5)


def test_detect_faces_no_face_returns_empty() -> None:
    blank = np.full((240, 240, 3), 128, dtype=np.uint8)
    faces = detect_faces(blank)
    assert faces == []

    primary, warnings = select_primary_face(faces)
    assert primary is None
    assert any("no face" in w.lower() for w in warnings)


def test_expand_and_clamp_bbox_respects_bounds() -> None:
    bbox = _expand_and_clamp_bbox(
        origin_x=5,
        origin_y=10,
        width=100,
        height=100,
        img_w=120,
        img_h=130,
        margin=0.25,
    )
    assert bbox == (0, 0, 120, 130)

    inner = _expand_and_clamp_bbox(
        origin_x=100,
        origin_y=100,
        width=80,
        height=80,
        img_w=400,
        img_h=400,
        margin=0.25,
    )
    assert inner == (80, 80, 200, 200)


def test_detect_faces_multiple_faces_sorted_largest_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-face sorting, margin padding, confidence filtering, and warnings."""
    fake_detections = [
        SimpleNamespace(
            categories=[SimpleNamespace(score=0.92)],
            bounding_box=SimpleNamespace(origin_x=20, origin_y=20, width=40, height=40),
        ),
        SimpleNamespace(
            categories=[SimpleNamespace(score=0.88)],
            bounding_box=SimpleNamespace(origin_x=150, origin_y=80, width=120, height=120),
        ),
        SimpleNamespace(
            categories=[SimpleNamespace(score=0.40)],  # below default 0.6 threshold
            bounding_box=SimpleNamespace(origin_x=300, origin_y=10, width=150, height=150),
        ),
    ]

    class _FakeDetector:
        def detect(self, _mp_image: object) -> SimpleNamespace:
            return SimpleNamespace(detections=fake_detections)

    monkeypatch.setattr(face_detector, "_get_detector", lambda *_args: _FakeDetector())

    image = np.zeros((400, 500, 3), dtype=np.uint8)
    faces = detect_faces(image, min_confidence=0.6, margin=0.25, frame_index=3, timestamp_s=1.5)

    assert len(faces) == 2
    # Largest face (120x120 + 25% margin -> 180x180) must be first.
    assert faces[0].bbox == (120, 50, 300, 230)
    assert faces[0].image.shape == (180, 180, 3)
    assert faces[0].det_confidence == pytest.approx(0.88)
    assert faces[0].frame_index == 3
    assert faces[0].timestamp_s == 1.5

    # Smaller face (40x40 + 25% margin -> 60x60) is second.
    assert faces[1].bbox == (10, 10, 70, 70)
    assert faces[1].image.shape == (60, 60, 3)

    primary, warnings = select_primary_face(faces)
    assert primary is faces[0]
    assert any("2 faces" in w and "largest" in w for w in warnings)


def test_select_primary_face_warns_when_small() -> None:
    tiny_size = MIN_FACE_PX - 20
    tiny_face = FaceCrop(
        image=np.zeros((tiny_size, tiny_size, 3), dtype=np.uint8),
        bbox=(0, 0, tiny_size, tiny_size),
        det_confidence=0.95,
    )
    primary, warnings = select_primary_face([tiny_face])
    assert primary is tiny_face
    assert any("small" in w.lower() for w in warnings)


def test_missing_model_path_raises(tmp_path: Path) -> None:
    missing = tmp_path / "missing_model.tflite"
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(FileNotFoundError):
        detect_faces(img, model_path=missing)
