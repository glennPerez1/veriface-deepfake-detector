"""Analyze page: upload, sample selector, verdict card, video timeline, and all error states."""

from __future__ import annotations

import hashlib
import os
import tempfile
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
from src.pipeline import analyze_image, analyze_video
from src.report import build_json_report
from src.schemas import AnalysisResult
from src.validation import ALLOWED_IMAGE_EXTENSIONS, ALLOWED_VIDEO_EXTENSIONS, validate_upload
from ui.charts import build_video_timeline_chart
from ui.components import (
    render_banner,
    render_brand_header,
    render_empty_state,
    render_experimental_notice,
    render_face_crop_panel,
    render_limitations_note,
    render_suspicious_frames,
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
    if "face detection failed" in low:
        return "Face Detection Failed", "error"
    if "corrupt" in low or "unsupported" in low or "empty" in low or "unreadable" in low:
        return "Unreadable or Unsupported File", "error"
    if "tracked the same primary person" in low or "faces;" in low or "largest" in low:
        return "Multiple Faces Detected", "warn"
    if "valid face frame" in low or "minimum" in low:
        return "Too Few Valid Frames", "warn"
    if "small" in low:
        return "Small Face Warning", "warn"
    return "Notice", "warn"


def _run_analysis(upload_obj, raw_bytes: bytes, model_id: str, num_frames: int) -> None:
    """Execute validation, single-model warm load, detection/tracking, and scoring.

    Uploaded videos are written to a temporary file only during analysis and always
    deleted in a `finally:` block.
    """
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

        st.write(f"Stage 2/4: Loading classifier ({model_id})...")
        try:
            _cached_model_id(model_id)
        except Exception as exc:
            st.session_state["ui_error_title"] = "Model Failed to Load"
            st.session_state["ui_error"] = (
                f"Could not load model '{model_id}': {exc}. "
                "Check internet access or HF_TOKEN, or try switching models."
            )
            status.update(label="Model load failed", state="error", expanded=False)
            return

        if vr.media_type == "video":
            st.write(
                f"Stage 3/4: Sampling up to {num_frames} frames, tracking primary person, and scoring..."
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
                # Double-guard temp deletion so uploaded videos are never retained.
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
        else:
            st.session_state["media_preview_bytes"] = raw_bytes
            st.write("Stage 3/4: Detecting face crop and scoring manipulation likelihood...")
            result = analyze_image(upload_obj, model_id=model_id)

        face_det_error = (
            next((w for w in result.warnings if w.lower().startswith("face detection failed")), None)
            if result.fake_score is None
            else None
        )
        if face_det_error is not None:
            st.session_state["ui_error_title"] = "Face Detection Failed"
            st.session_state["ui_error"] = (
                f"{face_det_error}. The face detector crashed before scoring this file — "
                "this is a runtime error, not an inconclusive result."
            )
            st.session_state["result"] = None
            status.update(label="Face detection failed", state="error", expanded=False)
            return

        st.write("Stage 4/4: Preparing verdict card, visuals, and downloadable JSON report...")
        st.session_state["result"] = result
        status.update(label="Screening complete", state="complete", expanded=False)


_init_session_state()

st.markdown("## Analyze Media")
render_experimental_notice()

# Controls bar: model selector, frame sample count, and upload limits
ctrl_left, ctrl_mid, ctrl_right = st.columns([2, 1, 1])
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
with ctrl_mid:
    num_frames = int(
        st.slider(
            "Video frames",
            min_value=8,
            max_value=32,
            value=int(st.session_state["num_frames"]),
            step=2,
            help="Evenly spaced frames sampled when analyzing a video clip.",
        )
    )
    st.session_state["num_frames"] = num_frames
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
    "Upload a face photo or short video clip",
    type=allowed_exts,
    help="Uploads are processed temporarily and deleted after analysis.",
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
    st.caption("Sample images folder (`assets/samples/`) is empty — upload a face photo or short video above.")

# Trigger analysis when a new file/sample/model/frame-count combination is submitted
if chosen_sample is not None:
    sample_bytes = chosen_sample.read_bytes()
    content_hash = hashlib.sha256(
        sample_bytes + selected_model.encode("utf-8") + f":{num_frames}".encode("utf-8")
    ).hexdigest()
    st.session_state["uploaded_hash"] = content_hash
    st.session_state["active_source"] = "sample"
    _run_analysis(chosen_sample, sample_bytes, selected_model, num_frames)
elif uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    content_hash = hashlib.sha256(
        raw_bytes + selected_model.encode("utf-8") + f":{num_frames}".encode("utf-8")
    ).hexdigest()
    st.session_state["active_source"] = "upload"
    if content_hash != st.session_state["uploaded_hash"]:
        st.session_state["uploaded_hash"] = content_hash
        _run_analysis(uploaded_file, raw_bytes, selected_model, num_frames)
elif st.session_state["active_source"] == "upload":
    # Clear stale results only when the user explicitly removes an uploaded file.
    st.session_state["uploaded_hash"] = None
    st.session_state["result"] = None
    st.session_state["media_preview_bytes"] = None
    st.session_state["ui_error"] = None
    st.session_state["ui_error_title"] = None
    st.session_state["active_source"] = None

# Render error state (invalid/corrupt/oversize/too-long/model-load-failure)
if st.session_state["ui_error"]:
    err_title = st.session_state["ui_error_title"] or "Unable to Analyze File"
    err_kind = "error" if "Phase 5" not in err_title else "info"
    render_banner(err_title, st.session_state["ui_error"], kind=err_kind)
    render_limitations_note()
    st.stop()

result: AnalysisResult | None = st.session_state["result"]
if result is None:
    render_empty_state()
    render_limitations_note()
    st.stop()

face_det_crash = (
    next((w for w in result.warnings if w.lower().startswith("face detection failed")), None)
    if result.fake_score is None
    else None
)
if face_det_crash is not None:
    render_banner(
        "Face Detection Failed",
        f"{face_det_crash}. The face detector crashed before scoring this file — "
        "this is a runtime error, not an inconclusive result.",
        kind="error",
    )
    render_limitations_note()
    st.stop()

# Render warnings returned by analysis (no face, several faces, too few frames, small face, model error)
for warning_msg in result.warnings:
    w_title, w_kind = _classify_warning_banner(warning_msg)
    render_banner(w_title, warning_msg, kind=w_kind)

if result.media_type == "video":
    # Video results: verdict card + frame summary, then interactive timeline & top 5 suspicious frames
    top_left, top_right = st.columns([1.2, 1], gap="large")
    with top_left:
        st.markdown("#### Screening Result")
        render_verdict_card(result)
    with top_right:
        st.markdown("#### Video Summary")
        st.markdown(
            f'<div class="vf-card">'
            f'<div class="vf-meta-grid" style="border-top:none; padding-top:0;">'
            f'<div><div class="vf-meta-label">Frames Sampled</div>'
            f'<div class="vf-meta-value">{result.frames_sampled}</div></div>'
            f'<div><div class="vf-meta-label">Tracked Face Frames</div>'
            f'<div class="vf-meta-value">{result.faces_found}</div></div>'
            f"</div></div>",
            unsafe_allow_html=True,
        )
        report_json = build_json_report(result)
        st.download_button(
            label="Download JSON Report",
            data=report_json,
            file_name="veriface_video_report.json",
            mime="application/json",
            width="stretch",
        )

    if result.frames:
        st.markdown("#### Manipulation Score Timeline")
        fig = build_video_timeline_chart(result)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        render_suspicious_frames(result, top_n=5)
else:
    # Desktop 2-column image results layout: media left, verdict card right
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
