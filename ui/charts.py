"""Plotly charts for VeriFace (video score timeline and Phase 6 confusion matrix)."""

from __future__ import annotations

import plotly.graph_objects as go

from src.config import FAKE_MIN, REAL_MAX
from src.schemas import AnalysisResult
from ui.theme import COLORS


def build_video_timeline_chart(result: AnalysisResult) -> go.Figure:
    """Build an interactive Plotly timeline of per-frame manipulation scores.

    Shaded horizontal bands dynamically reflect src.config REAL_MAX and FAKE_MIN.
    """
    ordered = sorted(result.frames, key=lambda fr: (fr.face.timestamp_s, fr.face.frame_index))
    timestamps = [fr.face.timestamp_s for fr in ordered]
    scores_pct = [fr.fake_score * 100.0 for fr in ordered]
    frame_indices = [fr.face.frame_index for fr in ordered]
    det_confs = [fr.face.det_confidence for fr in ordered]

    real_pct = REAL_MAX * 100.0
    fake_pct = FAKE_MIN * 100.0

    fig = go.Figure()

    # Shaded verdict bands (color + explicit threshold labels)
    fig.add_hrect(
        y0=0,
        y1=real_pct,
        fillcolor="rgba(47, 191, 113, 0.14)",
        line_width=0,
        layer="below",
    )
    fig.add_hrect(
        y0=real_pct,
        y1=fake_pct,
        fillcolor="rgba(242, 177, 52, 0.08)",
        line_width=0,
        layer="below",
    )
    fig.add_hrect(
        y0=fake_pct,
        y1=100,
        fillcolor="rgba(239, 91, 91, 0.14)",
        line_width=0,
        layer="below",
    )

    fig.add_hline(
        y=real_pct,
        line_dash="dash",
        line_width=1,
        line_color=COLORS["real"],
        annotation_text=f"Likely Real < {real_pct:.0f}%",
        annotation_position="bottom right",
        annotation_font={"color": COLORS["real"], "size": 11, "family": "JetBrains Mono, monospace"},
    )
    fig.add_hline(
        y=fake_pct,
        line_dash="dash",
        line_width=1,
        line_color=COLORS["manipulated"],
        annotation_text=f"Likely AI-Manipulated > {fake_pct:.0f}%",
        annotation_position="top right",
        annotation_font={"color": COLORS["manipulated"], "size": 11, "family": "JetBrains Mono, monospace"},
    )

    customdata = list(zip(frame_indices, det_confs))
    fig.add_trace(
        go.Scatter(
            x=timestamps,
            y=scores_pct,
            mode="lines+markers",
            name="Manipulation score",
            line={"color": COLORS["accent"], "width": 2.5},
            marker={
                "size": 8,
                "color": [
                    COLORS["real"] if s < real_pct else (COLORS["manipulated"] if s > fake_pct else COLORS["inconclusive"])
                    for s in scores_pct
                ],
                "line": {"color": COLORS["background"], "width": 1.2},
            },
            customdata=customdata,
            hovertemplate=(
                "<b>%{x:.2f}s</b> (frame %{customdata[0]})<br>"
                "Model score: %{y:.1f}%<br>"
                "Detector conf: %{customdata[1]:.2f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["background"],
        font={"color": COLORS["text"], "family": "Inter, sans-serif", "size": 12},
        height=340,
        margin={"l": 56, "r": 24, "t": 28, "b": 48},
        xaxis={
            "title": "Timestamp (s)",
            "gridcolor": COLORS["border"],
            "zerolinecolor": COLORS["border"],
            "tickfont": {"family": "JetBrains Mono, monospace", "size": 11, "color": COLORS["muted"]},
        },
        yaxis={
            "title": "Model Manipulation Score (%)",
            "range": [-2, 102],
            "gridcolor": COLORS["border"],
            "zerolinecolor": COLORS["border"],
            "tickfont": {"family": "JetBrains Mono, monospace", "size": 11, "color": COLORS["muted"]},
        },
        showlegend=False,
        hoverlabel={
            "bgcolor": COLORS["surface"],
            "bordercolor": COLORS["border"],
            "font": {"color": COLORS["text"], "family": "JetBrains Mono, monospace", "size": 12},
        },
    )
    return fig
