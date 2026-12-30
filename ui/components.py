"""Reusable Streamlit UI components for VeriFace (no ML logic or emoji icons)."""

from __future__ import annotations

import html

import streamlit as st

from src.config import (
    FAKE_MIN,
    REAL_MAX,
    VERDICT_INCONCLUSIVE,
    VERDICT_MANIPULATED,
    VERDICT_REAL,
)
from src.schemas import AnalysisResult, FrameResult

# Monochrome / semantic inline SVG icons (color is never the only signal).
_SVG_LOGO = (
    '<svg width="28" height="28" viewBox="0 0 32 32" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect x="2" y="2" width="28" height="28" rx="6" fill="#131A26" stroke="#243044" stroke-width="2"/>'
    '<path d="M9 12V9h3M20 9h3v3M23 20v3h-3M12 23H9v-3" '
    'stroke="#4F8CFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)

_SVG_CHECK = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><path d="M8 12.5l2.5 2.5L16 9.5"/></svg>'
)

_SVG_HELP = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><path d="M12 8v4m0 4h.01"/></svg>'
)

_SVG_ALERT = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
    '<path d="M12 9v4m0 4h.01"/></svg>'
)

_SVG_INFO = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#4F8CFF" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4m0-4h.01"/></svg>'
)

_SVG_WARN_LG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#F2B134" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
    '<path d="M12 9v4m0 4h.01"/></svg>'
)

_SVG_ERROR_LG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#EF5B5B" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><path d="M15 9l-6 6M9 9l6 6"/></svg>'
)

_SVG_UPLOAD = (
    '<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#94A3B8" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
    '<polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>'
)


def render_brand_header() -> None:
    """Render the minimal VeriFace logo + subtitle header."""
    st.markdown(
        f"""
        <div class="vf-brand">
          {_SVG_LOGO}
          <div>
            <div class="vf-brand-name">VeriFace</div>
            <div class="vf-brand-tag">Media Screening Lab</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_banner(title: str, body: str, kind: str = "info") -> None:
    """Render an accessible banner with explicit icon, heading, and border color."""
    if kind == "error":
        cls, icon = "vf-banner-error", _SVG_ERROR_LG
    elif kind == "warn":
        cls, icon = "vf-banner-warn", _SVG_WARN_LG
    else:
        cls, icon = "vf-banner-info", _SVG_INFO

    st.markdown(
        f"""
        <div class="vf-banner {cls}" role="status">
          <div class="vf-banner-icon">{icon}</div>
          <div>
            <div class="vf-banner-title">{html.escape(title)}</div>
            <p class="vf-banner-body">{html.escape(body)}</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_experimental_notice() -> None:
    """Display a visible experimental-model disclosure on analysis views."""
    render_banner(
        "Experimental Model",
        (
            "Currently scoring with an experimental pre-trained baseline that has not "
            "yet passed calibration across unseen face swaps and modern AI generators. "
            "Treat every score as a rough screening signal, not proof."
        ),
        kind="warn",
    )


def render_limitations_note() -> None:
    """Display the standard screening-aid limitations footer."""
    st.markdown(
        """
        <div class="vf-limit-note">
          <strong>Screening aid, not proof.</strong> Public classifiers can lose accuracy on
          unseen deepfake methods, heavy compression, or poor lighting. Uploaded media is
          processed in memory/temp storage and discarded after analysis.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    """Render the calm pre-upload empty state."""
    st.markdown(
        f"""
        <div class="vf-empty-state">
          {_SVG_UPLOAD}
          <div class="vf-empty-title">No media analyzed yet</div>
          <p class="vf-empty-body">
            Upload a face photo (JPG, PNG, or WebP) to detect the face, view the exact crop
            scored by the model, and inspect a three-tier verdict with a JSON report.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _verdict_presentation(verdict: str, fake_score: float | None) -> tuple[str, str, str, str]:
    """Return (card_class, badge_class, svg_icon, plain_sentence) per locked wording."""
    if verdict == VERDICT_REAL:
        return (
            "vf-verdict-real",
            "vf-verdict-badge-real",
            _SVG_CHECK,
            "The model scores this face as likely real based on visual patterns in the crop.",
        )
    if verdict == VERDICT_MANIPULATED:
        return (
            "vf-verdict-manipulated",
            "vf-verdict-badge-manipulated",
            _SVG_ALERT,
            "The model scores this as likely manipulated. Review the crop and context carefully.",
        )
    if fake_score is None:
        return (
            "vf-verdict-inconclusive",
            "vf-verdict-badge-inconclusive",
            _SVG_HELP,
            "A score could not be produced for this input. See the details below.",
        )
    return (
        "vf-verdict-inconclusive",
        "vf-verdict-badge-inconclusive",
        _SVG_HELP,
        "The model score falls in the uncertain band and cannot lean strongly either way.",
    )


def render_verdict_card(result: AnalysisResult) -> None:
    """Render the main verdict card with icon, monospace score, bar, and metadata."""
    card_cls, badge_cls, icon_svg, sentence = _verdict_presentation(
        result.verdict, result.fake_score
    )
    score_text = "N/A" if result.fake_score is None else f"{result.fake_score * 100:.1f}%"
    marker_pct = 50.0 if result.fake_score is None else max(0.0, min(100.0, result.fake_score * 100.0))

    bar_html = ""
    if result.fake_score is not None:
        real_pct = max(0.0, min(100.0, REAL_MAX * 100.0))
        fake_pct = max(real_pct, min(100.0, FAKE_MIN * 100.0))
        track_bg = (
            f"linear-gradient(90deg, "
            f"rgba(47, 191, 113, 0.55) 0%, rgba(47, 191, 113, 0.55) {real_pct:.1f}%, "
            f"rgba(242, 177, 52, 0.45) {real_pct:.1f}%, rgba(242, 177, 52, 0.45) {fake_pct:.1f}%, "
            f"rgba(239, 91, 91, 0.55) {fake_pct:.1f}%, rgba(239, 91, 91, 0.55) 100%)"
        )
        bar_html = (
            f'<div class="vf-score-track" style="background: {track_bg};" aria-hidden="true">'
            f'<div class="vf-score-marker" style="left: {marker_pct:.1f}%;"></div>'
            f"</div>"
            f'<div class="vf-score-scale">'
            f"<span>0%</span>"
            f"<span>{int(round(real_pct))}%</span>"
            f"<span>{int(round(fake_pct))}%</span>"
            f"<span>100%</span>"
            f"</div>"
        )

    short_model = result.model_id or "Not loaded"
    st.markdown(
        f"""
        <div class="vf-verdict-card {card_cls}">
          <div class="vf-verdict-badge {badge_cls}">
            {icon_svg}
            <span>{html.escape(result.verdict)}</span>
          </div>
          <div class="vf-score-label">Model Manipulation Score</div>
          <div class="vf-score-value">{html.escape(score_text)}</div>
          {bar_html}
          <p class="vf-verdict-sentence">{html.escape(sentence)}</p>
          <div class="vf-meta-grid">
            <div>
              <div class="vf-meta-label">Model</div>
              <div class="vf-meta-value">{html.escape(short_model)}</div>
            </div>
            <div>
              <div class="vf-meta-label">Faces Found</div>
              <div class="vf-meta-value">{result.faces_found}</div>
            </div>
            <div>
              <div class="vf-meta-label">Time Taken</div>
              <div class="vf-meta-value">{result.processing_time_s:.2f}s</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_face_crop_panel(frame_result: FrameResult) -> None:
    """Display the exact RGB face crop inspected by the classifier."""
    st.markdown("#### Face Crop Analyzed")
    st.image(frame_result.face.image, width="stretch")
    h, w = frame_result.face.image.shape[:2]
    x1, y1, x2, y2 = frame_result.face.bbox
    st.markdown(
        f'<div class="vf-mono vf-muted" style="font-size:0.78rem;">'
        f"Crop: {w}×{h} px · Box: ({x1}, {y1}, {x2}, {y2}) · "
        f"Detector conf: {frame_result.face.det_confidence:.2f}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_suspicious_frames(result: AnalysisResult, top_n: int = 5) -> None:
    """Render thumbnails of the top-N highest-scoring tracked face frames."""
    if not result.frames:
        return

    ranked = sorted(
        result.frames,
        key=lambda fr: (fr.fake_score, fr.face.timestamp_s),
        reverse=True,
    )[:top_n]

    st.markdown(f"#### Top {len(ranked)} Most Suspicious Frames")
    st.caption(
        "Highest-scoring tracked face crops ordered by model manipulation score "
        "(a high score is a screening signal, not proof)."
    )
    cols = st.columns(len(ranked))
    for rank, (col, fr) in enumerate(zip(cols, ranked), start=1):
        score_pct = fr.fake_score * 100.0
        if fr.fake_score < REAL_MAX:
            tone = "#2FBF71"
        elif fr.fake_score > FAKE_MIN:
            tone = "#EF5B5B"
        else:
            tone = "#F2B134"
        with col:
            st.image(fr.face.image, width="stretch")
            st.markdown(
                f'<div class="vf-mono" style="font-size:0.78rem; line-height:1.4;">'
                f'<span style="color:{tone}; font-weight:700;">#{rank} · {score_pct:.1f}%</span><br>'
                f'<span class="vf-muted">t={fr.face.timestamp_s:.2f}s · f={fr.face.frame_index}</span><br>'
                f'<span class="vf-muted">det={fr.face.det_confidence:.2f}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
