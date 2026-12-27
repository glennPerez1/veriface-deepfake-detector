"""Analyze page: upload, sample selector, verdict card, face crop, and all error states."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import streamlit as st

from src.classifier import load_classifier
from src.config import (
    DEFAULT_MODEL_ID,
    FINE_TUNED_MODEL_ID,
    MAX_UPLOAD_MB,
    MAX_VIDEO_SECONDS,
    MODEL_A_ID,
    MODEL_B_ID,
    MODEL_C_ID,
    NUM_FRAMES,
    SAMPLES_DIR,
)
from src.pipeline import analyze_image
from src.report import build_json_report
from src.schemas import AnalysisResult
from src.validation import ALLOWED_IMAGE_EXTENSIONS, ALLOWED_VIDEO_EXTENSIONS, validate_upload
from ui.components import (
    render_banner,
    render_brand_header,
    render_empty_state,
    render_experimental_notice,
    render_face_crop_panel,
    render_limitations_note,
    render_verdict_card,
)
from ui.theme import apply_theme

st.set_page_config(
    page_title="Analyze — VeriFace",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='6' fill='%23131A26'/><path d='M9 12V9h3M20 9h3v3M23 20v3h-3M12 23H9v-3' fill='none' stroke='%234F8CFF' stroke-width='2.5'/></svg>",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_theme()
render_brand_header()


def _sync_hf_token_from_secrets() -> None:
    """Propagate HF_TOKEN from Streamlit secrets to env for private model loading."""
    if os.environ.get("HF_TOKEN"):
        return
    try:
        token = st.secrets.get("HF_TOKEN")
    except Exception:
        return
    if token:
        os.environ["HF_TOKEN"] = str(token)


@st.cache_resource(max_entries=1, show_spinner=False)
def _cached_model_id(model_id: str) -> str:
    """Keep at most one loaded model cached across Streamlit reruns."""
    _sync_hf_token_from_secrets()
    load_classifier(model_id)
    return model_id


def _init_session_state() -> None:
    """Initialize required blueprint session state keys."""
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
    return sorted(
        p for p in SAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
    )


def _classify_warning_banner(msg: str) -> tuple[str, str]:
    """Map pipeline warning text to a clear title and banner severity."""
    low = msg.lower()
    if "no face" in low:
        return "No Face Found", "warn"
    if "too long" in low or "too large" in low:
        return "File Limit Exceeded", "error"
    if "model failed" in low or "failed to load" in low:
        return "Model Failed to Load", "error"
    if "corrupt" in low or "unsupported" in low or "empty" in low or "unreadable" in low:
        return "Unreadable or Unsupported File", "error"
    if "faces;" in low or "largest" in low:
        return "Multiple Faces Detected", "warn"
    if "small" in low:
        return "Small Face Warning", "warn"
    return "Notice", "warn"


def _run_image_analysis(upload_obj, raw_bytes: bytes, model_id: str) -> None:
    """Execute validation, single-model warm load, face detection, and scoring."""
    st.session_state["ui_error"] = None
    st.session_state["ui_error_title"] = None
    st.session_state["result"] = None
    st.session_state["media_preview_bytes"] = None

    with st.status("Running screening pipeline...", expanded=True) as status:
        st.write("Stage 1/4: Validating file format, size, and integrity...")
        vr = validate_upload(upload_obj)
        if not vr.is_valid:
            title, _ = _classify_warning_banner(vr.error or "")
            st.session_state["ui_error_title"] = title
            st.session_state["ui_error"] = vr.error or "The uploaded file could not be validated."
            status.update(label="Validation failed", state="error", expanded=False)
            return

        if vr.media_type == "video":
            st.session_state["ui_error_title"] = "Video Analysis Coming in Phase 5"
            st.session_state["ui_error"] = (
                "Video validation passed, but frame-by-frame video scoring, person tracking, "
                "and the suspicious-moments timeline are implemented in Phase 5. "
                "Upload a JPG, PNG, or WebP portrait image to analyze now."
            )
            status.update(label="Video received (Phase 5 pending)", state="complete", expanded=False)
            return

        st.session_state["media_preview_bytes"] = raw_bytes
        st.write(f"Stage 2/4: Loading classifier ({model_id})...")
        try:
            _cached_model_id(model_id)
        except Exception as exc:
            st.session_state["ui_error_title"] = "Model Failed to Load"
            st.session_state["ui_error"] = (
                f"Could not load model '{model_id}': {exc}. "
                "Check internet access or try switching models."
            )
            status.update(label="Model load failed", state="error", expanded=False)
            return

        st.write("Stage 3/4: Detecting face crop and scoring manipulation likelihood...")
        result = analyze_image(upload_obj, model_id=model_id)

        st.write("Stage 4/4: Preparing verdict card and downloadable JSON report...")
        st.session_state["result"] = result
        status.update(label="Screening complete", state="complete", expanded=False)


_init_session_state()

st.markdown("## Analyze Media")
render_experimental_notice()

# Controls bar: model selector & upload limits
ctrl_left, ctrl_right = st.columns([2, 1])
with ctrl_left:
    model_options = [FINE_TUNED_MODEL_ID, MODEL_C_ID, MODEL_A_ID, MODEL_B_ID]
    current_idx = (
        model_options.index(st.session_state["selected_model"])
        if st.session_state["selected_model"] in model_options
        else 0
    )
    selected_model = st.selectbox(
        "Model",
        options=model_options,
        index=current_idx,
        help="Only one model is kept in memory at a time for hosting limits.",
    )
    st.session_state["selected_model"] = selected_model
with ctrl_right:
    st.markdown(
        f'<div class="vf-card" style="padding:12px 16px; margin-top:4px; margin-bottom:0;">'
        f'<div class="vf-meta-label">Upload Limits</div>'
        f'<div class="vf-mono" style="font-size:0.82rem;">'
        f"Max {MAX_UPLOAD_MB} MB · Video ≤ {MAX_VIDEO_SECONDS}s"
        f"</div></div>",
        unsafe_allow_html=True,
    )

allowed_exts = sorted(
    ext.lstrip(".") for ext in (ALLOWED_IMAGE_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS)
)
uploaded_file = st.file_uploader(
    "Upload a face photo (or short video to validate for Phase 5)",
    type=allowed_exts,
    help="Processed temporarily and discarded after analysis.",
)

# Optional sample buttons (only active when real sample files exist in assets/samples/)
sample_files = _list_sample_images()
chosen_sample: Path | None = None
if sample_files:
    st.markdown("**Or try a local sample**")
    s_cols = st.columns(min(4, len(sample_files)))
    for idx, s_path in enumerate(sample_files[:4]):
        with s_cols[idx]:
            if st.button(s_path.name, key=f"sample_{idx}", width="stretch"):
                chosen_sample = s_path
else:
    st.caption("Sample images folder (`assets/samples/`) is empty — upload any face photo above.")

# Trigger analysis when a new file/sample/model combination is submitted
if chosen_sample is not None:
    sample_bytes = chosen_sample.read_bytes()
    content_hash = hashlib.sha256(sample_bytes + selected_model.encode("utf-8")).hexdigest()
    st.session_state["uploaded_hash"] = content_hash
    st.session_state["active_source"] = "sample"
    _run_image_analysis(chosen_sample, sample_bytes, selected_model)
elif uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    content_hash = hashlib.sha256(raw_bytes + selected_model.encode("utf-8")).hexdigest()
    st.session_state["active_source"] = "upload"
    if content_hash != st.session_state["uploaded_hash"]:
        st.session_state["uploaded_hash"] = content_hash
        _run_image_analysis(uploaded_file, raw_bytes, selected_model)
elif st.session_state["active_source"] == "upload":
    # Clear stale results only when the user explicitly removes an uploaded file.
    st.session_state["uploaded_hash"] = None
    st.session_state["result"] = None
    st.session_state["media_preview_bytes"] = None
    st.session_state["ui_error"] = None
    st.session_state["ui_error_title"] = None
    st.session_state["active_source"] = None

# Render error state (invalid/corrupt/oversize/too-long/model-load-failure/video-phase-5)
if st.session_state["ui_error"]:
    err_title = st.session_state["ui_error_title"] or "Unable to Analyze File"
    err_kind = "info" if "Phase 5" in err_title else "error"
    render_banner(err_title, st.session_state["ui_error"], kind=err_kind)
    render_limitations_note()
    st.stop()

result: AnalysisResult | None = st.session_state["result"]
if result is None:
    render_empty_state()
    render_limitations_note()
    st.stop()

# Render warnings returned by analysis (no face, several faces, small face, model error)
for warning_msg in result.warnings:
    w_title, w_kind = _classify_warning_banner(warning_msg)
    render_banner(w_title, warning_msg, kind=w_kind)

# Desktop 2-column results layout: media left, verdict card right
left_col, right_col = st.columns([1, 1], gap="large")
with left_col:
    st.markdown("#### Uploaded Image")
    if st.session_state["media_preview_bytes"] is not None:
        st.image(st.session_state["media_preview_bytes"], width="stretch")
    if result.frames:
        st.markdown("")
        render_face_crop_panel(result.frames[0])

with right_col:
    st.markdown("#### Screening Result")
    render_verdict_card(result)
    report_json = build_json_report(result)
    st.download_button(
        label="Download JSON Report",
        data=report_json,
        file_name="veriface_analysis_report.json",
        mime="application/json",
        width="stretch",
    )

render_limitations_note()
