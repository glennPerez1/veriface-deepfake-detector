"""Streamlit theme configuration helper and CSS loader."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

_STYLES_PATH = Path(__file__).resolve().parent / "styles.css"

COLORS = {
    "background": "#F7F9FC",
    "surface": "#FFFFFF",
    "surface_subtle": "#F0F4FA",
    "border": "#E2E8F0",
    "text": "#101B33",
    "muted": "#56627A",
    "accent": "#2F5BEA",
    "real": "#137A4B",
    "inconclusive": "#9A6400",
    "manipulated": "#C4332F",
}


def apply_theme() -> None:
    """Inject VeriFace's light Manrope stylesheet once per Streamlit run."""
    if _STYLES_PATH.exists():
        css = _STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
