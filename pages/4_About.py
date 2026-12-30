"""About page: author, mentor Priyanshi Patel, GitHub, privacy, and credits."""

from __future__ import annotations

import html

import streamlit as st

from ui.components import render_banner, render_limitations_note, render_top_nav
from ui.theme import apply_theme

st.set_page_config(
    page_title="About — VeriFace",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='8' fill='%23EEF3FE' stroke='%23D2DFFB' stroke-width='2'/><path d='M9.5 12.5V10h2.5M20 10h2.5v2.5M22.5 19.5V22H20M12 22H9.5v-2.5' fill='none' stroke='%232F5BEA' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'/></svg>",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_theme()
render_top_nav(active_page="about")

st.markdown(
    """
    <div class="vf-page-intro">
      <h2>About VeriFace</h2>
      <p class="vf-page-lead">
        A portfolio screening tool for face photos and short videos, built with honest
        reporting and clear limitations.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("")
col_a, col_b = st.columns(2, gap="large")
with col_a:
    st.markdown(
        """
        <div class="vf-metric-tile" style="min-height:262px;">
          <div class="vf-step-num">Project</div>
          <div class="vf-step-title">Author and mentorship</div>
          <div class="vf-meta-grid-2" style="margin-top:16px;">
            <div>
              <div class="vf-meta-label">Author</div>
              <div class="vf-meta-value">Gagandeep Singh</div>
            </div>
            <div>
              <div class="vf-meta-label">Mentor</div>
              <div class="vf-meta-value">Priyanshi Patel</div>
            </div>
            <div>
              <div class="vf-meta-label">GitHub</div>
              <div class="vf-meta-value">
                <a class="vf-link" href="https://github.com/glennPerez1/veriface-deepfake-detector">
                  veriface-deepfake-detector
                </a>
              </div>
            </div>
            <div>
              <div class="vf-meta-label">Code licence</div>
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
        <div class="vf-metric-tile" style="min-height:262px;">
          <div class="vf-step-num">Privacy</div>
          <div class="vf-step-title">Temporary processing by default</div>
          <ul class="vf-list-clean">
            <li>Uploaded photos and short videos are processed temporarily and deleted after analysis.</li>
            <li>No user accounts, no database, and no stored personal media.</li>
            <li>Downloaded JSON reports contain scores, timestamps, bounding boxes, and warnings — never raw pixels.</li>
            <li>Private Hugging Face access uses HF_TOKEN from Streamlit Secrets and is never logged or committed.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("")
render_banner(
    "Private model and non-commercial use",
    (
        "VeriFace fine-tuned (Glenn115/veriface-community-forensics-finetuned) is hosted "
        "in a private Hugging Face repository for non-commercial research and portfolio use only. "
        "Do not redistribute its weights publicly or use it commercially."
    ),
    kind="warn",
)

st.markdown("### Credits and licences")
credits_rows = [
    {
        "Component": "Application code",
        "Source": "glennPerez1/veriface-deepfake-detector",
        "Licence / terms": "MIT License",
    },
    {
        "Component": "VeriFace fine-tuned (default model)",
        "Source": "Glenn115/veriface-community-forensics-finetuned (private)",
        "Licence / terms": "Private · non-commercial research / portfolio only",
    },
    {
        "Component": "Base classifier",
        "Source": "buildborderless/CommunityForensics-DeepfakeDet-ViT",
        "Licence / terms": "MIT (backbone: Apache-2.0)",
    },
    {
        "Component": "Face detection",
        "Source": "Google MediaPipe Face Detector (blaze_face_short_range.tflite)",
        "Licence / terms": "Apache-2.0",
    },
    {
        "Component": "Fine-tuning & eval data (not committed)",
        "Source": "ComplexDataLab/OpenFake & OpenFakeTiny",
        "Licence / terms": "CC-BY-NC-4.0 (non-commercial)",
    },
    {
        "Component": "Fine-tuning & eval data (not committed)",
        "Source": "thenewsupercell/with_id_celeb-df-image-dataset",
        "Licence / terms": "No mirror licence listed; upstream Celeb-DF gated terms apply",
    },
    {
        "Component": "Smartphone video check (not committed)",
        "Source": "UniDataPro/deepfake-videos-dataset (public sample)",
        "Licence / terms": "CC-BY-NC-ND-4.0 (non-commercial, no derivatives)",
    },
    {
        "Component": "Core libraries",
        "Source": "Streamlit, PyTorch (CPU), Transformers, OpenCV, Plotly, Pillow, NumPy",
        "Licence / terms": "Upstream open-source licences",
    },
]
rows_html = "".join(
    "<tr>"
    f'<td data-label="Component">{html.escape(r["Component"])}</td>'
    f'<td data-label="Source">{html.escape(r["Source"])}</td>'
    f'<td data-label="Licence / terms">{html.escape(r["Licence / terms"])}</td>'
    "</tr>"
    for r in credits_rows
)
st.markdown(
    f"""
    <div class="vf-table-wrap">
      <table class="vf-credits-table">
        <thead>
          <tr>
            <th style="width:27%;">Component</th>
            <th style="width:39%;">Source</th>
            <th style="width:34%;">Licence / terms</th>
          </tr>
        </thead>
        <tbody>{rows_html}</tbody>
      </table>
    </div>
    """,
    unsafe_allow_html=True,
)

# Single "not proof" note on this page; deletion already mentioned once in Privacy card above
render_limitations_note(include_proof_note=True, include_privacy_note=False)
