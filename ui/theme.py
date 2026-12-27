"""Streamlit theme configuration helper and CSS loader."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

_STYLES_PATH = Path(__file__).resolve().parent / "styles.css"

COLORS = {
    "background": "#0B0F17",
    "surface": "#131A26",
    "border": "#243044",
    "text": "#E8EDF5",
    "muted": "#94A3B8",
    "accent": "#4F8CFF",
    "real": "#2FBF71",
    "inconclusive": "#F2B134",
    "manipulated": "#EF5B5B",
}


def apply_theme() -> None:
    """Inject VeriFace's forensic-lab stylesheet once per Streamlit run."""
    if _STYLES_PATH.exists():
        css = _STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
