"""Tests for src.validation and src.video (Phase 2)."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.config import MAX_UPLOAD_MB, MAX_VIDEO_SECONDS
from src.validation import load_image_rgb, validate_upload
from src.video import bgr_to_rgb, get_video_metadata, sample_frames


def _make_png_bytes(width: int = 64, height: int = 48, color: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _write_solid_video(
    path: Path,
    frame_count: int = 30,
    fps: float = 10.0,
    size: tuple[int, int] = (160, 120),
    colors_bgr: list[tuple[int, int, int]] | None = None,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    assert writer.isOpened(), "Failed to initialize OpenCV VideoWriter"
    for idx in range(frame_count):
        if colors_bgr:
            color = colors_bgr[idx % len(colors_bgr)]
        else:
            # Distinct blue-channel ramp so sampled frames can be checked for order.
            color = (int(idx * 255 / max(1, frame_count - 1)), 40, 200)
        frame = np.full((size[1], size[0], 3), color, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


class _NamedBytesIO(io.BytesIO):
    """Minimal Streamlit-like UploadedFile substitute."""

    def __init__(self, data: bytes, name: str, size: int | None = None) -> None:
        super().__init__(data)
        self.name = name
        self.size = len(data) if size is None else size


def test_validate_none_and_missing_file(tmp_path: Path) -> None:
    res_none = validate_upload(None)
    assert not res_none.is_valid
    assert res_none.error

    res_missing = validate_upload(tmp_path / "does_not_exist.jpg")
    assert not res_missing.is_valid
    assert "not found" in (res_missing.error or "").lower()


def test_validate_unsupported_extension() -> None:
    upload = _NamedBytesIO(b"hello", "notes.txt")
    res = validate_upload(upload)
    assert not res.is_valid
    assert "unsupported" in (res.error or "").lower()


def test_validate_empty_and_corrupt_image(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.png"
    empty_path.write_bytes(b"")
    res_empty = validate_upload(empty_path)
    assert not res_empty.is_valid
    assert "empty" in (res_empty.error or "").lower()

    corrupt_path = tmp_path / "corrupt.jpg"
    corrupt_path.write_bytes(b"not a real jpeg file at all")
    res_corrupt = validate_upload(corrupt_path)
    assert not res_corrupt.is_valid
    assert "corrupt" in (res_corrupt.error or "").lower()

    corrupt_upload = _NamedBytesIO(b"\x89PNG\r\n\x1a\ntruncated", "broken.png")
    res_upload = validate_upload(corrupt_upload)
    assert not res_upload.is_valid


def test_validate_valid_image_and_load_rgb() -> None:
    png_bytes = _make_png_bytes(width=32, height=24, color=(200, 30, 10))
    upload = _NamedBytesIO(png_bytes, "portrait.PNG")
    res = validate_upload(upload)
    assert res.is_valid
    assert res.media_type == "image"
    assert res.error is None

    rgb = load_image_rgb(upload)
    assert rgb.shape == (24, 32, 3)
    assert rgb.dtype == np.uint8
    # Red channel must remain high at index 0 (RGB, not BGR).
    assert rgb[0, 0, 0] == 200
    assert rgb[0, 0, 2] == 10


def test_validate_oversize_upload_rejected() -> None:
    oversize_bytes = (MAX_UPLOAD_MB + 1) * 1024 * 1024
    upload = _NamedBytesIO(b"x", "huge.mp4", size=oversize_bytes)
    res = validate_upload(upload)
    assert not res.is_valid
    assert "too large" in (res.error or "").lower()


def test_validate_corrupt_video_and_cleanup(tmp_path: Path) -> None:
    corrupt_vid = tmp_path / "corrupt.mp4"
    corrupt_vid.write_bytes(b"corrupt video payload 123456")
    res = validate_upload(corrupt_vid)
    assert not res.is_valid
    assert res.media_type == "video"

    upload = _NamedBytesIO(b"corrupt upload payload", "bad.mp4")
    res_upload = validate_upload(upload)
    assert not res_upload.is_valid
    assert res_upload.media_type == "video"


def test_validate_video_valid_and_too_long(tmp_path: Path) -> None:
    short_vid = _write_solid_video(tmp_path / "short.mp4", frame_count=20, fps=10.0)
    res_short = validate_upload(short_vid)
    assert res_short.is_valid
    assert res_short.media_type == "video"

    # File-like upload path also validates cleanly and deletes temp file.
    upload = _NamedBytesIO(short_vid.read_bytes(), "short.mp4")
    res_upload = validate_upload(upload)
    assert res_upload.is_valid
    assert res_upload.media_type == "video"

    long_vid = _write_solid_video(
        tmp_path / "long.mp4",
        frame_count=(MAX_VIDEO_SECONDS + 2) * 2,
        fps=2.0,
    )
    res_long = validate_upload(long_vid)
    assert not res_long.is_valid
    assert "too long" in (res_long.error or "").lower()


def test_bgr_to_rgb_swaps_red_and_blue() -> None:
    bgr = np.zeros((4, 4, 3), dtype=np.uint8)
    bgr[:, :] = (10, 50, 220)  # B=10, G=50, R=220
    rgb = bgr_to_rgb(bgr)
    assert tuple(int(v) for v in rgb[0, 0]) == (220, 50, 10)


def test_sample_frames_evenly_spaced_and_rgb(tmp_path: Path) -> None:
    # Solid pure-red in BGR is (0, 0, 255) -> in RGB must be (255, 0, 0).
    red_vid = _write_solid_video(
        tmp_path / "red.mp4",
        frame_count=20,
        fps=10.0,
        colors_bgr=[(0, 0, 255)],
    )
    meta = get_video_metadata(red_vid)
    assert meta["frame_count"] == 20
    assert meta["fps"] == pytest.approx(10.0, rel=0.05)

    frames = sample_frames(red_vid, num_frames=5)
    assert len(frames) == 5
    indices = [idx for idx, _, _ in frames]
    timestamps = [ts for _, ts, _ in frames]
    assert indices == sorted(indices)
    assert indices[0] == 0
    assert indices[-1] == 19
    assert timestamps == sorted(timestamps)

    _, _, first_rgb = frames[0]
    assert first_rgb.shape == (120, 160, 3)
    # Compression shifts channels slightly, so assert R dominates B strongly.
    mean_r = float(first_rgb[:, :, 0].mean())
    mean_b = float(first_rgb[:, :, 2].mean())
    assert mean_r > 200 and mean_b < 50


def test_sample_frames_shorter_than_requested_and_errors(tmp_path: Path) -> None:
    tiny_vid = _write_solid_video(tmp_path / "tiny.mp4", frame_count=3, fps=5.0)
    frames = sample_frames(tiny_vid, num_frames=16)
    assert len(frames) == 3

    with pytest.raises(ValueError):
        sample_frames(tiny_vid, num_frames=0)

    corrupt_vid = tmp_path / "bad.mp4"
    corrupt_vid.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        sample_frames(corrupt_vid, num_frames=4)
