"""VeriFace landing page (Streamlit entry point)."""

from __future__ import annotations

import streamlit as st

from ui.components import (
    render_brand_header,
    render_experimental_notice,
    render_limitations_note,
)
from ui.theme import apply_theme

st.set_page_config(
    page_title="VeriFace — Media Screening Lab",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='6' fill='%23131A26'/><path d='M9 12V9h3M20 9h3v3M23 20v3h-3M12 23H9v-3' fill='none' stroke='%234F8CFF' stroke-width='2.5'/></svg>",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_theme()
render_brand_header()

st.markdown(
    """
    <div class="vf-hero">
      <h1>Screen face media for signs of AI manipulation.</h1>
      <p>
        Upload a portrait image to locate the face, inspect the exact crop passed to the
        classifier, and review a calibrated three-tier verdict with a downloadable JSON report.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

cta_col, _ = st.columns([1, 3])
with cta_col:
    if st.button("Analyze Media", type="primary", width="stretch"):
        st.switch_page("pages/1_Analyze.py")

render_experimental_notice()

col1, col2, col3 = st.columns(3)
steps = [
    ("Step 01", "Upload", "Submit a face photo (JPG, PNG, or WebP). Files are validated and never stored permanently."),
    ("Step 02", "Detect face", "MediaPipe locates the face and crops with surrounding margin to preserve hairline and jaw cues."),
    ("Step 03", "Score", "A vision classifier scores the crop and maps it to Likely Real, Inconclusive, or Likely AI-Manipulated."),
]
for col, (num, title, body) in zip((col1, col2, col3), steps):
    with col:
        st.markdown(
            f"""
            <div class="vf-step-card">
              <div class="vf-step-num">{num}</div>
              <div class="vf-step-title">{title}</div>
              <p class="vf-step-body">{body}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

render_limitations_note()
