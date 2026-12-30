"""How It Works page: plain-language visual explanation of the VeriFace pipeline."""

from __future__ import annotations

import streamlit as st

from ui.components import render_banner, render_brand_header, render_limitations_note
from ui.theme import apply_theme

st.set_page_config(
    page_title="How It Works — VeriFace",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='6' fill='%23131A26'/><path d='M9 12V9h3M20 9h3v3M23 20v3h-3M12 23H9v-3' fill='none' stroke='%234F8CFF' stroke-width='2.5'/></svg>",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_theme()
render_brand_header()

st.markdown("## How It Works")
st.markdown(
    "VeriFace is a screening tool that checks face images and short videos for visual patterns "
    "linked to AI manipulation. It is built so a non-technical reader can see every step rather "
    "than trusting a black-box yes/no label."
)

render_banner(
    "Screening Aid, Not Proof",
    (
        "A score is an estimate from a machine learning model — never proof that media is "
        "authentic or manipulated. Always describe results as 'the model scores this as likely manipulated', "
        "never as absolute proof of forgery."
    ),
    kind="info",
)

st.markdown("### The Screening Pipeline")

row1 = st.columns(3, gap="medium")
steps_row1 = [
    (
        "Stage 01",
        "Upload & Validate",
        (
            "You upload a photo (JPG, PNG, WebP) or short video (MP4, MOV, AVI, MKV, WebM). "
            "VeriFace checks file type, readability, size (max 50 MB), and clip length (max 30 s). "
            "Uploads are stored only in temporary memory or a temp file and deleted immediately after analysis."
        ),
    ),
    (
        "Stage 02",
        "Sample Frames (Video Only)",
        (
            "Checking every single frame of a video would be slow. Instead, OpenCV picks N evenly spaced "
            "frames (default 16, adjustable from 8 to 32) — like spot-checking items along a factory line — "
            "and converts colour channels from BGR to RGB so the detector and classifier see true colours."
        ),
    ),
    (
        "Stage 03",
        "Detect Face & Track Person",
        (
            "MediaPipe Face Detector locates faces and draws a box with extra margin around the jaw and hairline. "
            "In multi-person videos, VeriFace tracks the same primary person across sampled frames so the score "
            "timeline does not jump between different people. Note: full-frame scoring passes the full RGB frame "
            "to the default classifier."
        ),
    ),
]
for col, (num, title, body) in zip(row1, steps_row1):
    with col:
        st.markdown(
            f'<div class="vf-step-card">'
            f'<div class="vf-step-num">{num}</div>'
            f'<div class="vf-step-title">{title}</div>'
            f'<p class="vf-step-body">{body}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )

st.markdown("")
row2 = st.columns(3, gap="medium")
steps_row2 = [
    (
        "Stage 04",
        "Score with a Vision Transformer",
        (
            "The default classifier is a fine-tuned Vision Transformer (ViT) hosted privately on Hugging Face. "
            "It breaks the image into small patches and compares lighting, texture, and blending consistency across "
            "the face and surroundings. VeriFace loads only one model at a time to stay inside hosting memory limits."
        ),
    ),
    (
        "Stage 05",
        "Combine Frame Scores (Video)",
        (
            "For videos, VeriFace combines the per-frame scores into one overall score using the median "
            "(the middle value). Median is more resistant than a simple average or peak score when a single "
            "blurry frame spikes briefly on a real video. You still see the full timeline and top 5 highest-scoring frames."
        ),
    ),
    (
        "Stage 06",
        "Map to Three Verdicts",
        (
            "Instead of forcing a risky yes/no answer, VeriFace uses three bands tuned on validation data only: "
            "Likely Real (below 5%), Inconclusive (5% to 90%), and Likely AI-Manipulated (above 90%). "
            "When visual evidence is ambiguous, the app says Inconclusive rather than guessing."
        ),
    ),
]
for col, (num, title, body) in zip(row2, steps_row2):
    with col:
        st.markdown(
            f'<div class="vf-step-card">'
            f'<div class="vf-step-num">{num}</div>'
            f'<div class="vf-step-title">{title}</div>'
            f'<p class="vf-step-body">{body}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )

st.markdown("### Why Three Verdicts?")
c_real, c_inc, c_fake = st.columns(3, gap="medium")
with c_real:
    st.markdown(
        '<div class="vf-verdict-card vf-verdict-real" style="height:100%;">'
        '<div class="vf-verdict-badge vf-verdict-badge-real">Likely Real (&lt; 5%)</div>'
        '<p class="vf-step-body">The model sees very weak signs of manipulation. '
        'Still, photorealistic edits and unseen AI tools can score low and be missed.</p></div>',
        unsafe_allow_html=True,
    )
with c_inc:
    st.markdown(
        '<div class="vf-verdict-card vf-verdict-inconclusive" style="height:100%;">'
        '<div class="vf-verdict-badge vf-verdict-badge-inconclusive">Inconclusive (5% – 90%)</div>'
        '<p class="vf-step-body">The score falls in the uncertain zone, or too few valid face frames '
        'were detected. Treat this as needing human review and source verification.</p></div>',
        unsafe_allow_html=True,
    )
with c_fake:
    st.markdown(
        '<div class="vf-verdict-card vf-verdict-manipulated" style="height:100%;">'
        '<div class="vf-verdict-badge vf-verdict-badge-manipulated">Likely AI-Manipulated (&gt; 90%)</div>'
        '<p class="vf-step-body">The model scores this strongly toward manipulation. '
        'Always verify the original source and context — compression or harsh lighting can trigger false alarms.</p></div>',
        unsafe_allow_html=True,
    )

st.markdown("### What VeriFace Cannot Guarantee")
st.markdown(
    """
- **Calibration gap:** A score like `85%` is not a guaranteed 85% real-world probability. It reflects how similar the image looks to manipulated examples seen during training and fine-tuning.
- **Generalisation gap:** Detectors lose accuracy on unfamiliar deepfake tools, generative edits (such as background, lighting, or hairstyle edits), heavy social-media compression, and poor lighting.
- **Multi-person clips:** In full-frame video scoring (`score_mode="full"`), the classifier inspects the whole RGB frame rather than isolating only the tracked face crop.
- **Where to see real numbers:** Open the **Model Report** page in the sidebar to inspect measured results, confusion matrices, failure examples, and full disclosures generated by `scripts/evaluate.py`.
"""
)

render_limitations_note()
