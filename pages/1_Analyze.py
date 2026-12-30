"""Analyze page: lazy-loaded inference, large drop area, verdict scale beside media."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import streamlit as st

from src.config import (
    DEFAULT_MODEL_ID,
    MAX_UPLOAD_MB,
    MAX_VIDEO_SECONDS,
    NUM_FRAMES,
    SAMPLES_DIR,
)
from ui.components import (
    DEFAULT_MODEL_DISPLAY_NAME,
    render_banner,
    render_empty_state,
    render_face_crop_panel,
    render_limitations_note,
    render_screening_note,
    render_suspicious_frames,
    render_top_nav,
    render_verdict_card,
)
from ui.theme import apply_theme

if TYPE_CHECKING:
    from src.schemas import AnalysisResult

# Defined locally so opening Analyze never imports OpenCV/PyTorch/MediaPipe until upload.
_ALLOWED_IMAGE_EXTS: tuple[str, ...] = ("jpg", "jpeg", "png", "webp")
_ALLOWED_VIDEO_EXTS: tuple[str, ...] = ("mp4", "mov", "avi", "mkv", "webm")
_ALL_ALLOWED_EXTS: list[str] = list(_ALLOWED_IMAGE_EXTS + _ALLOWED_VIDEO_EXTS)

st.set_page_config(
    page_title="Analyze — VeriFace",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='8' fill='%23EEF3FE' stroke='%23D2DFFB' stroke-width='2'/><path d='M9.5 12.5V10h2.5M20 10h2.5v2.5M22.5 19.5V22H20M12 22H9.5v-2.5' fill='none' stroke='%232F5BEA' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'/></svg>",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_theme()
render_top_nav(active_page="analyze")


def _sync_hf_token_from_secrets() -> None:
    """Propagate HF_TOKEN from Streamlit secrets to env for private model loading."""
    existing = os.environ.get("HF_TOKEN", "").strip()
    if existing:
        return
    try:
        token = st.secrets.get("HF_TOKEN")
    except Exception:
        return
    if token and str(token).strip():
        os.environ["HF_TOKEN"] = str(token).strip()


@st.cache_resource(max_entries=1, show_spinner=False)
def _cached_model_id(model_id: str) -> str:
    """Keep at most one loaded model cached across Streamlit reruns."""
    _sync_hf_token_from_secrets()
    from src.classifier import load_classifier

    load_classifier(model_id)
    return model_id


def _init_session_state() -> None:
    """Initialize required session state keys without importing ML libraries."""
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("selected_model", DEFAULT_MODEL_ID)
    st.session_state.setdefault("uploaded_hash", None)
    st.session_state.setdefault("num_frames", NUM_FRAMES)
    st.session_state.setdefault("media_preview_bytes", None)
    st.session_state.setdefault("ui_error", None)
    st.session_state.setdefault("ui_error_title", None)
    st.session_state.setdefault("active_source", None)


def _list_sample_images() -> list[Path]:
    if not SAMPLES_DIR.exists():
        return []
    allowed = {f".{ext}" for ext in _ALLOWED_IMAGE_EXTS}
    return sorted(
        p for p in SAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in allowed
    )


def _classify_warning_banner(msg: str) -> tuple[str, str]:
    """Map pipeline warning text to a clear sentence-case title and severity."""
    low = msg.lower()
    if "no face" in low:
        return "No face found", "warn"
    if "too long" in low or "too large" in low:
        return "File limit exceeded", "error"
    if "model failed" in low or "failed to load" in low:
        return "Model failed to load", "error"
    if "face detection failed" in low:
        return "Face detection failed", "error"
    if "corrupt" in low or "unsupported" in low or "empty" in low or "unreadable" in low:
        return "Unreadable or unsupported file", "error"
    if "tracked the same primary person" in low or "faces;" in low or "largest" in low:
        return "Multiple faces detected", "warn"
    if "valid face frame" in low or "minimum" in low:
        return "Too few valid frames", "warn"
    if "small" in low:
        return "Small face detected", "warn"
    return "Notice", "warn"


def _find_face_detection_crash(result: AnalysisResult) -> str | None:
    if result.fake_score is not None:
        return None
    return next(
        (w for w in result.warnings if w.lower().startswith("face detection failed")),
        None,
    )


def _run_analysis(upload_obj, raw_bytes: bytes, num_frames: int) -> None:
    """Lazy-load heavy ML libraries and the default model, then score the upload."""
    model_id = DEFAULT_MODEL_ID
    st.session_state["ui_error"] = None
    st.session_state["ui_error_title"] = None
    st.session_state["result"] = None
    st.session_state["media_preview_bytes"] = None

    with st.status("Preparing analysis...", expanded=True) as status:
        st.write("Loading analysis libraries...")
        try:
            from src.pipeline import analyze_image, analyze_video
            from src.validation import validate_upload
        except Exception as exc:
            st.session_state["ui_error_title"] = "Analysis libraries failed to load"
            st.session_state["ui_error"] = f"Could not load required libraries: {exc}."
            status.update(label="Library load failed", state="error", expanded=False)
            return

        st.write("Checking file type, size, and integrity...")
        vr = validate_upload(upload_obj)
        if not vr.is_valid:
            title, _ = _classify_warning_banner(vr.error or "")
            st.session_state["ui_error_title"] = title
            st.session_state["ui_error"] = vr.error or "The uploaded file could not be validated."
            status.update(label="Validation failed", state="error", expanded=False)
            return

        st.write(f"Loading {DEFAULT_MODEL_DISPLAY_NAME} model (first run may take a moment)...")
        try:
            _cached_model_id(model_id)
        except Exception as exc:
            st.session_state["ui_error_title"] = "Model failed to load"
            st.session_state["ui_error"] = (
                f"Could not load {DEFAULT_MODEL_DISPLAY_NAME}: {exc}. "
                "Check internet access or HF_TOKEN in Streamlit Secrets."
            )
            status.update(label="Model load failed", state="error", expanded=False)
            return

        if vr.media_type == "video":
            st.write(
                f"Sampling up to {num_frames} frames, tracking the face, and scoring the full frame..."
            )
            suffix = Path(str(getattr(upload_obj, "name", "upload.mp4"))).suffix.lower() or ".mp4"
            tmp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp.write(raw_bytes)
                    tmp_path = tmp.name
                result = analyze_video(
                    tmp_path,
                    model_id=model_id,
                    num_frames=num_frames,
                    delete_after=True,
                )
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
        else:
            st.session_state["media_preview_bytes"] = raw_bytes
            st.write("Detecting the face and scoring the full frame...")
            result = analyze_image(upload_obj, model_id=model_id)

        face_det_error = _find_face_detection_crash(result)
        if face_det_error is not None:
            st.session_state["ui_error_title"] = "Face detection failed"
            st.session_state["ui_error"] = (
                f"{face_det_error}. The face detector crashed before scoring this file — "
                "this is a runtime error, not an inconclusive result."
            )
            st.session_state["result"] = None
            status.update(label="Face detection failed", state="error", expanded=False)
            return

        st.write("Preparing verdict scale and downloadable report...")
        st.session_state["result"] = result
        status.update(label="Analysis complete", state="complete", expanded=False)


_init_session_state()

st.markdown(
    """
    <div class="vf-page-intro">
      <h2>Analyze a photo or short video</h2>
      <p class="vf-page-lead">
        Scored with VeriFace fine-tuned on the full frame.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Large drop area first
uploaded_file = st.file_uploader(
    "Drop a face photo or short video here, or browse files",
    type=_ALL_ALLOWED_EXTS,
    help=f"Up to {MAX_UPLOAD_MB} MB. Videos up to {MAX_VIDEO_SECONDS} seconds.",
)
st.caption(f"Videos up to {MAX_VIDEO_SECONDS} seconds.")

# Optional sample buttons shown only when real sample files exist
sample_files = _list_sample_images()
chosen_sample: Path | None = None
if sample_files:
    s_cols = st.columns(min(4, len(sample_files)))
    for idx, s_path in enumerate(sample_files[:4]):
        with s_cols[idx]:
            if st.button(s_path.name, key=f"sample_{idx}", width="stretch"):
                chosen_sample = s_path

# Video frames tucked cleanly under Advanced settings (model dropdown removed)
with st.expander("Advanced settings"):
    num_frames = int(
        st.slider(
            "Video frames to sample",
            min_value=8,
            max_value=32,
            value=int(st.session_state["num_frames"]),
            step=2,
            help="Evenly spaced frames sampled when analyzing a short video clip.",
        )
    )
    st.session_state["num_frames"] = num_frames
    st.caption(
        f"Model: {DEFAULT_MODEL_DISPLAY_NAME} · Full-frame scoring · Median aggregation for videos."
    )

render_screening_note()

# Trigger analysis when a new file/sample/frame-count combination is submitted
if chosen_sample is not None:
    sample_bytes = chosen_sample.read_bytes()
    content_hash = hashlib.sha256(
        sample_bytes + DEFAULT_MODEL_ID.encode("utf-8") + f":{num_frames}".encode("utf-8")
    ).hexdigest()
    st.session_state["uploaded_hash"] = content_hash
    st.session_state["active_source"] = "sample"
    _run_analysis(chosen_sample, sample_bytes, num_frames)
elif uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    content_hash = hashlib.sha256(
        raw_bytes + DEFAULT_MODEL_ID.encode("utf-8") + f":{num_frames}".encode("utf-8")
    ).hexdigest()
    st.session_state["active_source"] = "upload"
    if content_hash != st.session_state["uploaded_hash"]:
        st.session_state["uploaded_hash"] = content_hash
        _run_analysis(uploaded_file, raw_bytes, num_frames)
elif st.session_state["active_source"] == "upload":
    st.session_state["uploaded_hash"] = None
    st.session_state["result"] = None
    st.session_state["media_preview_bytes"] = None
    st.session_state["ui_error"] = None
    st.session_state["ui_error_title"] = None
    st.session_state["active_source"] = None

# Error state (validation error, model failure, or face-detector crash)
if st.session_state["ui_error"]:
    render_banner(
        st.session_state["ui_error_title"] or "Unable to analyze file",
        st.session_state["ui_error"],
        kind="error",
    )
    render_limitations_note()
    st.stop()

result: AnalysisResult | None = st.session_state["result"]
if result is None:
    render_empty_state()
    render_limitations_note()
    st.stop()

# Guard direct session-state injection of face-detection crash results too
face_det_crash = _find_face_detection_crash(result)
if face_det_crash is not None:
    render_banner(
        "Face detection failed",
        f"{face_det_crash}. The face detector crashed before scoring this file — "
        "this is a runtime error, not an inconclusive result.",
        kind="error",
    )
    render_limitations_note()
    st.stop()

# Render warnings returned by analysis (no face, several faces, too few frames, small face)
for warning_msg in result.warnings:
    w_title, w_kind = _classify_warning_banner(warning_msg)
    render_banner(w_title, warning_msg, kind=w_kind)

from src.report import build_json_report

if result.media_type == "video":
    # Media/timeline on left, verdict card + download on right (desktop)
    left_col, right_col = st.columns([1.2, 1], gap="large")
    with left_col:
        if result.frames:
            from ui.charts import build_video_timeline_chart

            st.markdown("#### Frame score timeline")
            fig = build_video_timeline_chart(result)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.markdown(
            f'<div class="vf-muted vf-tabular" style="font-size:0.9rem; margin-top:4px;">'
            f"Frames sampled: {result.frames_sampled} · Tracked face frames: {result.faces_found}"
            f"</div>",
            unsafe_allow_html=True,
        )
    with right_col:
        st.markdown("#### Screening result")
        render_verdict_card(result)
        st.download_button(
            label="Download JSON report",
            data=build_json_report(result),
            file_name="veriface_video_report.json",
            mime="application/json",
            width="stretch",
        )

    if result.frames:
        st.markdown("")
        render_suspicious_frames(result, top_n=5)
else:
    # Uploaded image + face crop preview on left, verdict card + download on right (desktop)
    left_col, right_col = st.columns([1, 1], gap="large")
    with left_col:
        st.markdown("#### Uploaded photo")
        if st.session_state["media_preview_bytes"] is not None:
            st.image(st.session_state["media_preview_bytes"], width="stretch")
        if result.frames:
            st.markdown("")
            render_face_crop_panel(result.frames[0])
    with right_col:
        st.markdown("#### Screening result")
        render_verdict_card(result)
        st.download_button(
            label="Download JSON report",
            data=build_json_report(result),
            file_name="veriface_analysis_report.json",
            mime="application/json",
            width="stretch",
        )

render_limitations_note()
