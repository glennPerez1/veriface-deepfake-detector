"""Upload validation (file type, size, readability, and video duration)."""

from __future__ import annotations

import io
import math
import os
import tempfile
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import MAX_UPLOAD_MB, MAX_VIDEO_SECONDS
from src.schemas import MediaType, ValidationResult
from src.video import get_video_metadata

ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm"})
MAX_UPLOAD_BYTES: int = MAX_UPLOAD_MB * 1024 * 1024


def _classify_extension(filename: str) -> MediaType | None:
    """Return 'image', 'video', or None based on a filename's suffix."""
    suffix = Path(filename).suffix.lower()
    if suffix in ALLOWED_IMAGE_EXTENSIONS:
        return "image"
    if suffix in ALLOWED_VIDEO_EXTENSIONS:
        return "video"
    return None


def _read_upload_bytes(file: BinaryIO) -> bytes:
    """Read raw bytes from a file-like upload without leaving the cursor at EOF."""
    if hasattr(file, "getvalue"):
        data = file.getvalue()
        if isinstance(data, (bytes, bytearray)):
            return bytes(data)

    pos = None
    if hasattr(file, "tell") and hasattr(file, "seek"):
        try:
            pos = file.tell()
            file.seek(0)
        except (OSError, ValueError):
            pos = None

    data = file.read()

    if pos is not None and hasattr(file, "seek"):
        try:
            file.seek(pos)
        except (OSError, ValueError):
            pass

    if isinstance(data, bytearray):
        return bytes(data)
    if not isinstance(data, bytes):
        raise TypeError("Uploaded file object did not return bytes.")
    return data


def _validate_image_bytes(raw_bytes: bytes) -> ValidationResult:
    """Verify image bytes decode cleanly into pixel data."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            width, height = img.size
            if width <= 0 or height <= 0:
                return ValidationResult(
                    is_valid=False,
                    media_type="image",
                    error="The uploaded image has invalid dimensions.",
                )
            # Confirm conversion to RGB succeeds (catches unusual/broken modes).
            img.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return ValidationResult(
            is_valid=False,
            media_type="image",
            error=f"Could not read image file (corrupt or unsupported): {exc}",
        )

    return ValidationResult(is_valid=True, media_type="image")


def _validate_video_path(video_path: str | Path) -> ValidationResult:
    """Verify a video file opens, contains a readable frame, and meets duration limits."""
    warnings: list[str] = []
    try:
        meta = get_video_metadata(video_path)
    except ValueError as exc:
        return ValidationResult(
            is_valid=False,
            media_type="video",
            error=f"Could not read video file (corrupt or unsupported): {exc}",
        )

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return ValidationResult(
                is_valid=False,
                media_type="video",
                error="Could not open video file (corrupt or unsupported format).",
            )
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return ValidationResult(
                is_valid=False,
                media_type="video",
                error="Video file contains no readable frames.",
            )
    finally:
        cap.release()

    duration_s = meta.get("duration_s")
    if duration_s is None or not math.isfinite(duration_s) or duration_s <= 0:
        warnings.append(
            "Could not reliably determine video duration from file metadata."
        )
    elif duration_s > MAX_VIDEO_SECONDS:
        return ValidationResult(
            is_valid=False,
            media_type="video",
            error=(
                f"Video is too long ({duration_s:.1f}s). "
                f"Maximum allowed duration is {MAX_VIDEO_SECONDS}s."
            ),
        )

    return ValidationResult(is_valid=True, media_type="video", warnings=warnings)


def _validate_video_bytes(raw_bytes: bytes, suffix: str) -> ValidationResult:
    """Write uploaded video bytes to a temporary file, validate, and always delete it."""
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name
        return _validate_video_path(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def validate_upload(file: str | Path | BinaryIO | None) -> ValidationResult:
    """Validate an uploaded image or video (path or file-like object).

    Checks file presence, extension, size (MAX_UPLOAD_MB), readability/corruption,
    and video duration (MAX_VIDEO_SECONDS). Temporary files created for uploaded
    videos are deleted immediately after validation.
    """
    if file is None:
        return ValidationResult(is_valid=False, error="No file was provided.")

    if isinstance(file, (str, Path)):
        path = Path(file)
        if not path.exists() or not path.is_file():
            return ValidationResult(
                is_valid=False,
                error=f"File not found: {path.name}",
            )

        media_type = _classify_extension(path.name)
        if media_type is None:
            allowed = ", ".join(sorted(ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS))
            return ValidationResult(
                is_valid=False,
                error=f"Unsupported file type '{path.suffix}'. Allowed: {allowed}.",
            )

        size_bytes = path.stat().st_size
        if size_bytes == 0:
            return ValidationResult(
                is_valid=False,
                media_type=media_type,
                error="The uploaded file is empty (0 bytes).",
            )
        if size_bytes > MAX_UPLOAD_BYTES:
            size_mb = size_bytes / (1024 * 1024)
            return ValidationResult(
                is_valid=False,
                media_type=media_type,
                error=(
                    f"File is too large ({size_mb:.1f} MB). "
                    f"Maximum allowed size is {MAX_UPLOAD_MB} MB."
                ),
            )

        if media_type == "image":
            return _validate_image_bytes(path.read_bytes())
        return _validate_video_path(path)

    # File-like object (e.g., Streamlit UploadedFile or io.BytesIO with .name)
    filename = getattr(file, "name", None)
    if not filename or not isinstance(filename, str):
        return ValidationResult(
            is_valid=False,
            error="Uploaded file is missing a filename with a supported extension.",
        )

    media_type = _classify_extension(filename)
    if media_type is None:
        suffix = Path(filename).suffix
        allowed = ", ".join(sorted(ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS))
        return ValidationResult(
            is_valid=False,
            error=f"Unsupported file type '{suffix}'. Allowed: {allowed}.",
        )

    reported_size = getattr(file, "size", None)
    if isinstance(reported_size, (int, float)) and reported_size > MAX_UPLOAD_BYTES:
        size_mb = reported_size / (1024 * 1024)
        return ValidationResult(
            is_valid=False,
            media_type=media_type,
            error=(
                f"File is too large ({size_mb:.1f} MB). "
                f"Maximum allowed size is {MAX_UPLOAD_MB} MB."
            ),
        )

    try:
        raw_bytes = _read_upload_bytes(file)
    except Exception as exc:
        return ValidationResult(
            is_valid=False,
            media_type=media_type,
            error=f"Failed to read uploaded file bytes: {exc}",
        )

    if len(raw_bytes) == 0:
        return ValidationResult(
            is_valid=False,
            media_type=media_type,
            error="The uploaded file is empty (0 bytes).",
        )
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        size_mb = len(raw_bytes) / (1024 * 1024)
        return ValidationResult(
            is_valid=False,
            media_type=media_type,
            error=(
                f"File is too large ({size_mb:.1f} MB). "
                f"Maximum allowed size is {MAX_UPLOAD_MB} MB."
            ),
        )

    if media_type == "image":
        return _validate_image_bytes(raw_bytes)
    return _validate_video_bytes(raw_bytes, Path(filename).suffix.lower())


def load_image_rgb(file: str | Path | BinaryIO) -> np.ndarray:
    """Decode an image path or file-like upload into an RGB uint8 array (H, W, 3).

    Applies EXIF orientation transpose so smartphone photos display upright.
    """
    if isinstance(file, (str, Path)):
        raw_bytes = Path(file).read_bytes()
    else:
        raw_bytes = _read_upload_bytes(file)

    if not raw_bytes:
        raise ValueError("Image file is empty (0 bytes).")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            rgb_img = img.convert("RGB")
            return np.ascontiguousarray(np.asarray(rgb_img, dtype=np.uint8))
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Could not decode image file: {exc}") from exc
