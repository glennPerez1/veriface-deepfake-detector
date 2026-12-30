"""About page: author, mentor, GitHub link, privacy note, licences, and credits."""

from __future__ import annotations

import streamlit as st

from ui.components import render_banner, render_brand_header, render_limitations_note
from ui.theme import apply_theme

st.set_page_config(
    page_title="About — VeriFace",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='6' fill='%23131A26'/><path d='M9 12V9h3M20 9h3v3M23 20v3h-3M12 23H9v-3' fill='none' stroke='%234F8CFF' stroke-width='2.5'/></svg>",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_theme()
render_brand_header()

st.markdown("## About VeriFace")

col_a, col_b = st.columns(2, gap="large")
with col_a:
    st.markdown(
        """
        <div class="vf-card" style="height:100%;">
          <div class="vf-step-num">Project Details</div>
          <div class="vf-step-title">Author &amp; Mentorship</div>
          <p class="vf-step-body" style="margin-bottom:12px;">
            Built as an honest, portfolio-ready forensic screening tool for face images and short videos,
            with transparent evaluation and failure reporting.
          </p>
          <div class="vf-meta-grid">
            <div>
              <div class="vf-meta-label">Author</div>
              <div class="vf-meta-value">Gagandeep Singh</div>
            </div>
            <div>
              <div class="vf-meta-label">Mentor</div>
              <div class="vf-meta-value">Priyanshi Patel</div>
            </div>
            <div>
              <div class="vf-meta-label">Source Code</div>
              <div class="vf-meta-value">
                <a href="https://github.com/glennPerez1/veriface-deepfake-detector" style="color:#4F8CFF; text-decoration:none;">
                  github.com/glennPerez1/veriface-deepfake-detector
                </a>
              </div>
            </div>
            <div>
              <div class="vf-meta-label">Code Licence</div>
              <div class="vf-meta-value">MIT (application code)</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_b:
    st.markdown(
        """
        <div class="vf-card" style="height:100%;">
          <div class="vf-step-num">Privacy &amp; Data Handling</div>
          <div class="vf-step-title">Temporary Processing by Default</div>
          <ul style="color:#94A3B8; font-size:0.9rem; line-height:1.6; padding-left:18px; margin:8px 0 0 0;">
            <li>Uploaded images are processed in memory and discarded after the session ends.</li>
            <li>Uploaded videos are written to a temporary file only during analysis and deleted immediately in a <code>finally:</code> block.</li>
            <li>VeriFace has no user accounts, no database, and does not save uploaded media or personal photos.</li>
            <li>JSON report downloads contain scores, timestamps, bounding boxes, and warnings — never raw pixels.</li>
            <li>Private Hugging Face access uses <code>HF_TOKEN</code> stored solely in Streamlit Secrets and never committed or logged.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

render_banner(
    "Private Model & Non-Commercial Notice",
    (
        "The default fine-tuned model (Glenn115/veriface-community-forensics-finetuned) is hosted "
        "in a PRIVATE Hugging Face repository for non-commercial research and portfolio use only. "
        "Do not redistribute its weights publicly or use it commercially."
    ),
    kind="warn",
)

st.markdown("### Credits & Licences")
credits_rows = [
    {
        "Component": "Application code",
        "Source": "glennPerez1/veriface-deepfake-detector",
        "Licence / Terms": "MIT License",
    },
    {
        "Component": "Default fine-tuned model",
        "Source": "Glenn115/veriface-community-forensics-finetuned (private)",
        "Licence / Terms": "Private · non-commercial research / portfolio only",
    },
    {
        "Component": "Base classifier (Model C)",
        "Source": "buildborderless/CommunityForensics-DeepfakeDet-ViT",
        "Licence / Terms": "MIT (backbone: Apache-2.0)",
    },
    {
        "Component": "Comparison Model A",
        "Source": "dima806/deepfake_vs_real_image_detection (ViT)",
        "Licence / Terms": "Public Hugging Face model (see upstream model card)",
    },
    {
        "Component": "Comparison Model B",
        "Source": "prithivMLmods/Deepfake-Detect-Siglip2 (SigLIP2)",
        "Licence / Terms": "Public Hugging Face model (see upstream model card)",
    },
    {
        "Component": "Face detection",
        "Source": "MediaPipe Face Detector (blaze_face_short_range.tflite)",
        "Licence / Terms": "Apache-2.0 (Google MediaPipe)",
    },
    {
        "Component": "Fine-tuning & eval data (not committed)",
        "Source": "ComplexDataLab/OpenFake & OpenFakeTiny",
        "Licence / Terms": "CC-BY-NC-4.0 (non-commercial)",
    },
    {
        "Component": "Fine-tuning & eval data (not committed)",
        "Source": "thenewsupercell/with_id_celeb-df-image-dataset (Celeb-DF mirror)",
        "Licence / Terms": "No mirror licence listed; upstream Celeb-DF gated terms apply",
    },
    {
        "Component": "Phase 6 smartphone video check (not committed)",
        "Source": "UniDataPro/deepfake-videos-dataset (public sample)",
        "Licence / Terms": "CC-BY-NC-ND-4.0 (non-commercial, no derivatives)",
    },
    {
        "Component": "Core libraries",
        "Source": "Streamlit, PyTorch (CPU), Hugging Face Transformers, OpenCV, Plotly, Pillow, NumPy",
        "Licence / Terms": "Upstream open-source licences",
    },
]
st.dataframe(credits_rows, width="stretch", hide_index=True)

st.markdown(
    """
    ### Contact & Usage Note
    Questions about the methodology, evaluation scripts, or limitations can be raised via the
    [GitHub repository](https://github.com/glennPerez1/veriface-deepfake-detector).
    Always treat VeriFace as a screening aid — never as standalone forensic proof.
    """
)

render_limitations_note()
