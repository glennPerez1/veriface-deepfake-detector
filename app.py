"""VeriFace landing page (light editorial theme, zero heavy ML imports)."""

from __future__ import annotations

import streamlit as st

from ui.components import (
    render_example_verdict_card,
    render_limitations_note,
    render_screening_note,
    render_top_nav,
)
from ui.theme import apply_theme

st.set_page_config(
    page_title="VeriFace — Face media screening",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='8' fill='%23EEF3FE' stroke='%23D2DFFB' stroke-width='2'/><path d='M9.5 12.5V10h2.5M20 10h2.5v2.5M22.5 19.5V22H20M12 22H9.5v-2.5' fill='none' stroke='%232F5BEA' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'/></svg>",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_theme()
render_top_nav(active_page="home")

# Hero: copy + CTA on the left, labelled example verdict scale on the right
hero_left, hero_right = st.columns([1.15, 1], gap="large")
with hero_left:
    st.markdown(
        """
        <div class="vf-hero-copy">
          <h1>Check face photos and short videos for signs of AI manipulation</h1>
          <p class="vf-hero-lead">
            Upload a photo or a clip up to 30 seconds. VeriFace uses our fine-tuned model
            to score the full frame, tracks the face in videos, and places the result on
            a three-tier verdict scale with a downloadable report.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cta_col, _ = st.columns([1.2, 1.8])
    with cta_col:
        if st.button("Analyze a file", type="primary", width="stretch"):
            st.switch_page("pages/1_Analyze.py")

with hero_right:
    render_example_verdict_card()

render_screening_note()

# Three steps — open editorial layout
st.markdown('<div class="vf-steps-divider"></div>', unsafe_allow_html=True)
st.markdown("### How a check works")
st.markdown("")

c1, c2, c3 = st.columns(3, gap="large")
steps = [
    (
        "01",
        "Upload a photo or video",
        "Drop a JPG, PNG, WebP, MP4, MOV, AVI, MKV, or WebM file to begin a screening check.",
    ),
    (
        "02",
        "Detect and track the face",
        "MediaPipe finds the face and tracks the same person across sampled video frames. Our fine-tuned model scores the full frame.",
    ),
    (
        "03",
        "Review the verdict scale",
        "See whether the score falls below 5%, between 5 and 90%, or above 90%, plus a timeline for videos and a JSON report.",
    ),
]
for col, (num, title, body) in zip((c1, c2, c3), steps):
    with col:
        st.markdown(
            f"""
            <div class="vf-step-item">
              <div class="vf-step-num">{num}</div>
              <div class="vf-step-title">{title}</div>
              <p class="vf-step-body">{body}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

render_limitations_note()
