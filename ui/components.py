"""Reusable Streamlit UI components for VeriFace (light Manrope theme, zero ML imports)."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING

import streamlit as st

from src.config import (
    FAKE_MIN,
    REAL_MAX,
    VERDICT_INCONCLUSIVE,
    VERDICT_MANIPULATED,
    VERDICT_REAL,
)

if TYPE_CHECKING:
    from src.schemas import AnalysisResult, FrameResult

DEFAULT_MODEL_DISPLAY_NAME = "VeriFace fine-tuned"

# Clean light-theme inline SVG icons (colour is never the only signal).
_SVG_LOGO = (
    '<svg width="28" height="28" viewBox="0 0 32 32" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect x="1.5" y="1.5" width="29" height="29" rx="8" fill="#EEF3FE" stroke="#D2DFFB" stroke-width="1.5"/>'
    '<path d="M9.5 12.5V10a1 1 0 0 1 1-1h2.5M19 9h2.5a1 1 0 0 1 1 1v2.5'
    'M22.5 19.5V22a1 1 0 0 1-1 1H19M13 23h-2.5a1 1 0 0 1-1-1v-2.5" '
    'stroke="#2F5BEA" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="13.5" cy="14.5" r="1.2" fill="#2F5BEA"/>'
    '<circle cx="18.5" cy="14.5" r="1.2" fill="#2F5BEA"/>'
    '<path d="M13 18.7c1.1 1.1 4.9 1.1 6 0" stroke="#2F5BEA" stroke-width="1.7" stroke-linecap="round"/>'
    "</svg>"
)

_SVG_CHECK = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><path d="M8.5 12.5l2.3 2.3L15.8 9.5"/></svg>'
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
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2F5BEA" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4m0-4h.01"/></svg>'
)

_SVG_WARN_LG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#9A6400" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
    '<path d="M12 9v4m0 4h.01"/></svg>'
)

_SVG_ERROR_LG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#C4332F" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><path d="M15 9l-6 6M9 9l6 6"/></svg>'
)

_SVG_UPLOAD = (
    '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#56627A" '
    'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
    '<polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>'
)

_NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("home", "Home", "/"),
    ("analyze", "Analyze", "/Analyze"),
    ("report", "Model report", "/Model_Report"),
    ("how", "How it works", "/How_It_Works"),
    ("about", "About", "/About"),
)


def render_top_nav(active_page: str = "home") -> None:
    """Render the responsive horizontal top navigation bar (replaces sidebar)."""
    links_html = []
    for key, label, href in _NAV_ITEMS:
        cls = "vf-nav-link vf-nav-link-active" if key == active_page else "vf-nav-link"
        aria = ' aria-current="page"' if key == active_page else ""
        links_html.append(
            f'<a class="{cls}" href="{href}" target="_self"{aria}>{html.escape(label)}</a>'
        )
    st.markdown(
        f"""
        <nav class="vf-topnav" aria-label="Primary navigation">
          <a class="vf-brand" href="/" target="_self">
            {_SVG_LOGO}
            <span class="vf-brand-name">VeriFace</span>
          </a>
          <div class="vf-nav-links">
            {"".join(links_html)}
          </div>
        </nav>
        """,
        unsafe_allow_html=True,
    )


def render_brand_header(active_page: str = "home") -> None:
    """Backward-compatible wrapper rendering the top navigation bar."""
    render_top_nav(active_page=active_page)


def render_banner(title: str, body: str, kind: str = "info") -> None:
    """Render an accessible banner with explicit icon, heading, and left accent bar."""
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


def render_screening_note() -> None:
    """Short, accurate screening notice used across Home and Analyze."""
    st.markdown(
        f"""
        <div class="vf-screening-note" role="note">
          {_SVG_INFO}
          <span>
            <strong>Screening signal, not proof.</strong>
            Realistic AI images, AI-edited photos, and some face swaps can be missed.
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_experimental_notice() -> None:
    """Backward-compatible alias pointing to the updated screening note."""
    render_screening_note()


def render_limitations_note(*, include_proof_note: bool = False, include_privacy_note: bool = True) -> None:
    """Display the quiet page footer without repeating notes already shown above."""
    parts: list[str] = []
    if include_proof_note:
        parts.append("<strong>Screening signal, not proof.</strong> Scores do not prove authenticity or manipulation.")
    if include_privacy_note:
        parts.append("Uploaded files are processed temporarily and deleted after analysis.")
    if not parts:
        return
    st.markdown(
        f'<div class="vf-limit-note">{" ".join(parts)}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state() -> None:
    """Render a minimal pre-upload prompt below the drop area."""
    st.markdown(
        f"""
        <div class="vf-empty-state">
          {_SVG_UPLOAD}
          <div class="vf-empty-title">No file analyzed yet</div>
          <p class="vf-empty-body">
            Drop a photo or short video above to see the verdict scale, tracked face crop,
            video timeline, and downloadable JSON report.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_verdict_scale_html(score: float | None, *, show_label: bool = True) -> str:
    """Return HTML for the signature three-zone horizontal verdict scale.

    Zones dynamically reflect REAL_MAX (below 5%), Inconclusive (5 to 90%),
    and FAKE_MIN (above 90%).
    """
    real_pct = max(0.0, min(100.0, REAL_MAX * 100.0))
    fake_pct = max(real_pct, min(100.0, FAKE_MIN * 100.0))
    inc_pct = max(0.0, fake_pct - real_pct)
    tail_pct = max(0.0, 100.0 - fake_pct)

    pin_html = ""
    dot_marker_html = ""
    outer_cls = "vf-scale-track-outer vf-scale-track-outer-labeled" if (score is not None and show_label) else "vf-scale-track-outer"
    if score is not None:
        pct = max(0.0, min(100.0, float(score) * 100.0))
        pill_pct = max(8.0, min(92.0, pct))
        if show_label:
            pin_html = (
                f'<div class="vf-scale-pin" style="left:{pill_pct:.1f}%;">'
                f'<span class="vf-scale-pin-pill">{pct:.1f}%</span>'
                f"</div>"
            )
        dot_marker_html = f'<div class="vf-scale-marker" style="left:{pct:.1f}%;"></div>'

    real_lbl = f"Below {real_pct:.0f}% · Likely real"
    inc_lbl = f"{real_pct:.0f} to {fake_pct:.0f}% · Inconclusive"
    fake_lbl = f"Above {fake_pct:.0f}% · Likely AI-manipulated"

    return (
        f'<div class="vf-scale-wrap">'
        f'<div class="{outer_cls}">'
        f"{pin_html}"
        f'<div class="vf-scale-ends"><span>0%</span><span>100%</span></div>'
        f'<div class="vf-scale-track" role="img" aria-label="Verdict scale: {html.escape(real_lbl)}, {html.escape(inc_lbl)}, {html.escape(fake_lbl)}">'
        f'<div class="vf-scale-seg-real" style="width:{real_pct:.2f}%;"></div>'
        f'<div class="vf-scale-seg-inc" style="width:{inc_pct:.2f}%;"></div>'
        f'<div class="vf-scale-seg-fake" style="width:{tail_pct:.2f}%;"></div>'
        f"{dot_marker_html}"
        f"</div>"
        f'<div class="vf-scale-axis" aria-hidden="true">'
        f'<span class="vf-scale-tickline" style="left:{real_pct:.2f}%;"></span>'
        f'<span class="vf-scale-bound-lbl" style="left:{real_pct:.2f}%;">{real_pct:.0f}%</span>'
        f'<span class="vf-scale-tickline" style="left:{fake_pct:.2f}%;"></span>'
        f'<span class="vf-scale-bound-lbl" style="left:{fake_pct:.2f}%;">{fake_pct:.0f}%</span>'
        f"</div>"
        f"</div>"
        f'<div class="vf-scale-legend">'
        f'<span class="vf-scale-legend-item"><span class="vf-dot" style="background:#137A4B;"></span>{html.escape(real_lbl)}</span>'
        f'<span class="vf-scale-legend-item"><span class="vf-dot" style="background:#9A6400;"></span>{html.escape(inc_lbl)}</span>'
        f'<span class="vf-scale-legend-item"><span class="vf-dot" style="background:#C4332F;"></span>{html.escape(fake_lbl)}</span>'
        f"</div>"
        f"</div>"
    )


def render_verdict_scale(score: float | None, *, show_label: bool = True) -> None:
    """Render the signature horizontal three-zone verdict scale."""
    st.markdown(build_verdict_scale_html(score, show_label=show_label), unsafe_allow_html=True)


def _verdict_presentation(verdict: str, fake_score: float | None) -> tuple[str, str, str]:
    """Return (badge_class, svg_icon, plain_sentence) with locked honest wording."""
    if verdict == VERDICT_REAL:
        return (
            "vf-verdict-badge-real",
            _SVG_CHECK,
            "The model scores this face as likely real. Realistic AI images and subtle edits can still be missed.",
        )
    if verdict == VERDICT_MANIPULATED:
        return (
            "vf-verdict-badge-manipulated",
            _SVG_ALERT,
            "The model scores this as likely manipulated. Review the original source and context before drawing conclusions.",
        )
    if fake_score is None:
        return (
            "vf-verdict-badge-inconclusive",
            _SVG_HELP,
            "A score could not be produced for this file. See the message above for details.",
        )
    return (
        "vf-verdict-badge-inconclusive",
        _SVG_HELP,
        "The model score falls in the uncertain zone and cannot lean strongly either way.",
    )


def render_example_verdict_card() -> None:
    """Render the Home hero example verdict scale, clearly labelled as an example."""
    example_score = 0.38
    st.markdown(
        f"""
        <div class="vf-surface">
          <div class="vf-surface-label">
            {_SVG_INFO}
            <span>Example verdict scale (not a live result)</span>
          </div>
          <div class="vf-verdict-badge vf-verdict-badge-inconclusive">
            {_SVG_HELP}
            <span>Inconclusive</span>
          </div>
          <div class="vf-score-label">Example model score</div>
          <div class="vf-score-value">{example_score * 100:.1f}%</div>
          {build_verdict_scale_html(example_score, show_label=False)}
          <p class="vf-step-body" style="margin-top:12px;">
            Only scores below 5% or above 90% give a directional verdict. Scores between
            5% and 90% are flagged as inconclusive instead of forcing a guess.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_verdict_card(result: AnalysisResult) -> None:
    """Render the main Analyze verdict card with icon, score, verdict scale, and metadata."""
    badge_cls, icon_svg, sentence = _verdict_presentation(result.verdict, result.fake_score)
    score_text = "Not scored" if result.fake_score is None else f"{result.fake_score * 100:.1f}%"
    scale_html = build_verdict_scale_html(result.fake_score, show_label=False)

    st.markdown(
        f"""
        <div class="vf-verdict-card">
          <div class="vf-verdict-badge {badge_cls}">
            {icon_svg}
            <span>{html.escape(result.verdict)}</span>
          </div>
          <div class="vf-score-label">Model manipulation score</div>
          <div class="vf-score-value">{html.escape(score_text)}</div>
          {scale_html}
          <p class="vf-verdict-sentence">{html.escape(sentence)}</p>
          <div class="vf-meta-grid">
            <div>
              <div class="vf-meta-label">Model</div>
              <div class="vf-meta-value">{html.escape(DEFAULT_MODEL_DISPLAY_NAME)}</div>
            </div>
            <div>
              <div class="vf-meta-label">Faces found</div>
              <div class="vf-meta-value">{result.faces_found}</div>
            </div>
            <div>
              <div class="vf-meta-label">Time taken</div>
              <div class="vf-meta-value">{result.processing_time_s:.2f} s</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_face_crop_panel(frame_result: FrameResult) -> None:
    """Display the detected face crop alongside full-frame context note."""
    st.markdown("#### Detected face")
    st.image(frame_result.face.image, width="stretch")
    h, w = frame_result.face.image.shape[:2]
    st.markdown(
        f'<div class="vf-muted vf-tabular" style="font-size:0.84rem; margin-top:4px;">'
        f"Crop preview: {w} × {h} px · Detector confidence: {frame_result.face.det_confidence:.2f}"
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

    st.markdown(f"#### Top {len(ranked)} highest-scoring frames")
    st.caption("Tracked face previews ordered by frame score.")
    cols = st.columns(len(ranked))
    for rank, (col, fr) in enumerate(zip(cols, ranked), start=1):
        score_pct = fr.fake_score * 100.0
        if fr.fake_score < REAL_MAX:
            tone = "#137A4B"
        elif fr.fake_score > FAKE_MIN:
            tone = "#C4332F"
        else:
            tone = "#9A6400"
        with col:
            st.image(fr.face.image, width="stretch")
            st.markdown(
                f'<div class="vf-tabular" style="font-size:0.84rem; line-height:1.45; margin-top:4px;">'
                f'<span style="color:{tone}; font-weight:700;">#{rank} · {score_pct:.1f}%</span><br>'
                f'<span class="vf-muted">{fr.face.timestamp_s:.2f} s · Frame {fr.face.frame_index}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
