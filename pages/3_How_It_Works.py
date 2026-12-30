"""How it works page: plain-language pipeline walkthrough in the light Manrope theme."""

from __future__ import annotations

import streamlit as st

from ui.components import (
    build_verdict_scale_html,
    render_screening_note,
    render_top_nav,
)
from ui.theme import apply_theme

st.set_page_config(
    page_title="How it works — VeriFace",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='8' fill='%23EEF3FE' stroke='%23D2DFFB' stroke-width='2'/><path d='M9.5 12.5V10h2.5M20 10h2.5v2.5M22.5 19.5V22H20M12 22H9.5v-2.5' fill='none' stroke='%232F5BEA' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'/></svg>",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_theme()
render_top_nav(active_page="how")

st.markdown(
    """
    <div class="vf-page-intro">
      <h2>How it works</h2>
      <p class="vf-page-lead">
        VeriFace checks face photos and short videos using our fine-tuned model on the full
        frame, then shows a three-tier verdict instead of a forced yes or no.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Single "not proof" note on this page
render_screening_note()

st.markdown("### From upload to verdict")
st.markdown("")

row1 = st.columns(3, gap="large")
steps_row1 = [
    (
        "01",
        "Upload and validate",
        "VeriFace accepts JPG, PNG, WebP, MP4, MOV, AVI, MKV, and WebM files up to 50 MB (videos up to 30 seconds). Uploads are processed temporarily and deleted after analysis.",
    ),
    (
        "02",
        "Sample video frames",
        "For short videos, OpenCV picks evenly spaced frames (default 16, adjustable under Advanced settings) and converts colour channels to RGB.",
    ),
    (
        "03",
        "Detect and track the face",
        "MediaPipe locates the face and tracks the same primary person across sampled video frames so the timeline does not jump between people.",
    ),
]
for col, (num, title, body) in zip(row1, steps_row1):
    with col:
        st.markdown(
            f'<div class="vf-step-item">'
            f'<div class="vf-step-num">{num}</div>'
            f'<div class="vf-step-title">{title}</div>'
            f'<p class="vf-step-body">{body}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )

st.markdown("")
row2 = st.columns(3, gap="large")
steps_row2 = [
    (
        "04",
        "Score the full frame",
        "VeriFace fine-tuned (a Vision Transformer hosted privately on Hugging Face) scores the full RGB frame using its own aspect-preserving preprocessing.",
    ),
    (
        "05",
        "Aggregate video scores",
        "Per-frame video scores are combined with the median, which resists single blurry frames spiking a real clip. You still see the full timeline and top 5 frames.",
    ),
    (
        "06",
        "Place on the verdict scale",
        "Scores map into three bands set on validation data only: below 5%, 5 to 90%, and above 90% — avoiding forced guesses in the uncertain zone.",
    ),
]
for col, (num, title, body) in zip(row2, steps_row2):
    with col:
        st.markdown(
            f'<div class="vf-step-item">'
            f'<div class="vf-step-num">{num}</div>'
            f'<div class="vf-step-title">{title}</div>'
            f'<p class="vf-step-body">{body}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )

st.markdown('<div class="vf-steps-divider"></div>', unsafe_allow_html=True)
st.markdown("### The three-tier verdict scale")
st.markdown(
    f"""
    <div class="vf-surface" style="margin-top:12px;">
      <div class="vf-surface-label">Example verdict scale (not a live result)</div>
      {build_verdict_scale_html(0.38, show_label=True)}
      <ul class="vf-list-clean" style="margin-top:14px;">
        <li><strong>Below 5% (Likely Real):</strong> weak manipulation signal, though photorealistic AI images and subtle edits can still score low.</li>
        <li><strong>5 to 90% (Inconclusive):</strong> ambiguous score or too few valid face frames. Treat as needing human review and source verification.</li>
        <li><strong>Above 90% (Likely AI-Manipulated):</strong> strong manipulation signal. Harsh lighting or compression can still cause false alarms.</li>
      </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="vf-steps-divider"></div>', unsafe_allow_html=True)
st.markdown("### What scores cannot guarantee")
st.markdown(
    """
    <ul class="vf-list-clean">
      <li><strong>Calibration gap:</strong> a score reflects model similarity to manipulated training examples, not a guaranteed real-world probability.</li>
      <li><strong>Generalisation gap:</strong> unseen deepfake methods, generative photo edits (background, lighting, hairstyle), compression, and low light can reduce accuracy.</li>
      <li><strong>Multi-person clips:</strong> full-frame scoring inspects all visible people in the frame rather than isolating only the tracked face crop.</li>
      <li><strong>Real measured numbers:</strong> open Model report in the top navigation for confusion matrices, failure examples, and full disclosures generated by scripts/evaluate.py.</li>
    </ul>
    """,
    unsafe_allow_html=True,
)
