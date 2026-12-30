"""Plotly charts for VeriFace (video score timeline and confusion matrices)."""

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

    # Soft light-theme verdict bands (colour + explicit text labels)
    fig.add_hrect(
        y0=0,
        y1=real_pct,
        fillcolor="rgba(19, 122, 75, 0.10)",
        line_width=0,
        layer="below",
    )
    fig.add_hrect(
        y0=real_pct,
        y1=fake_pct,
        fillcolor="rgba(154, 100, 0, 0.06)",
        line_width=0,
        layer="below",
    )
    fig.add_hrect(
        y0=fake_pct,
        y1=100,
        fillcolor="rgba(196, 51, 47, 0.10)",
        line_width=0,
        layer="below",
    )

    fig.add_hline(
        y=real_pct,
        line_dash="dash",
        line_width=1,
        line_color=COLORS["real"],
        annotation_text=f"Likely real below {real_pct:.0f}%",
        annotation_position="top right",
        annotation_yshift=14,
        annotation_font={"color": COLORS["real"], "size": 11, "family": "Manrope, sans-serif"},
    )
    fig.add_hline(
        y=fake_pct,
        line_dash="dash",
        line_width=1,
        line_color=COLORS["manipulated"],
        annotation_text=f"Likely AI-manipulated above {fake_pct:.0f}%",
        annotation_position="top right",
        annotation_font={"color": COLORS["manipulated"], "size": 11, "family": "Manrope, sans-serif"},
    )

    customdata = list(zip(frame_indices, det_confs))
    fig.add_trace(
        go.Scatter(
            x=timestamps,
            y=scores_pct,
            mode="lines+markers",
            name="Frame score",
            line={"color": COLORS["accent"], "width": 2.5},
            marker={
                "size": 8,
                "color": [
                    COLORS["real"] if s < real_pct else (COLORS["manipulated"] if s > fake_pct else COLORS["inconclusive"])
                    for s in scores_pct
                ],
                "line": {"color": COLORS["surface"], "width": 1.5},
            },
            customdata=customdata,
            hovertemplate=(
                "<b>%{x:.2f} s</b> (frame %{customdata[0]})<br>"
                "Model score: %{y:.1f}%<br>"
                "Detector confidence: %{customdata[1]:.2f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["surface"],
        font={"color": COLORS["text"], "family": "Manrope, sans-serif", "size": 12},
        height=340,
        margin={"l": 56, "r": 24, "t": 28, "b": 48},
        xaxis={
            "title": "Timestamp (s)",
            "gridcolor": COLORS["border"],
            "zerolinecolor": COLORS["border"],
            "tickfont": {"family": "Manrope, sans-serif", "size": 11, "color": COLORS["muted"]},
        },
        yaxis={
            "title": "Model score (%)",
            "range": [-2, 102],
            "gridcolor": COLORS["border"],
            "zerolinecolor": COLORS["border"],
            "tickfont": {"family": "Manrope, sans-serif", "size": 11, "color": COLORS["muted"]},
        },
        showlegend=False,
        hoverlabel={
            "bgcolor": COLORS["surface"],
            "bordercolor": COLORS["border"],
            "font": {"color": COLORS["text"], "family": "Manrope, sans-serif", "size": 12},
        },
    )
    return fig


def build_binary_confusion_matrix_chart(
    cm: dict[str, int],
    title: str,
) -> go.Figure:
    """Build an interactive 2x2 Plotly confusion matrix (Fake = positive class)."""
    tn = int(cm["tn"])
    fp = int(cm["fp"])
    fn = int(cm["fn"])
    tp = int(cm["tp"])

    z = [[tn, fp], [fn, tp]]
    total_real = max(1, tn + fp)
    total_fake = max(1, fn + tp)
    max_val = max(1, tn, fp, fn, tp)
    text = [
        [f"TN<br><b>{tn}</b><br>{tn / total_real * 100:.1f}%", f"FP<br><b>{fp}</b><br>{fp / total_real * 100:.1f}%"],
        [f"FN<br><b>{fn}</b><br>{fn / total_fake * 100:.1f}%", f"TP<br><b>{tp}</b><br>{tp / total_fake * 100:.1f}%"],
    ]
    text_colors = [
        [
            "#FFFFFF" if v > max_val * 0.52 else COLORS["text"]
            for v in row
        ]
        for row in z
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted real", "Predicted fake"],
            y=["Actual real", "Actual fake"],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 13, "family": "Manrope, sans-serif"},
            colorscale=[
                [0.0, "#F0F4FA"],
                [0.5, "#9BB3F5"],
                [1.0, "#2F5BEA"],
            ],
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra></extra>",
        )
    )
    # Apply readable per-cell text color via annotations so contrast is always high.
    fig.update_traces(texttemplate="")
    for r_idx, row in enumerate(text):
        for c_idx, cell_html in enumerate(row):
            fig.add_annotation(
                x=c_idx,
                y=r_idx,
                text=cell_html,
                showarrow=False,
                font={"size": 13, "family": "Manrope, sans-serif", "color": text_colors[r_idx][c_idx]},
            )
    fig.update_layout(
        title={"text": title, "font": {"size": 14, "color": COLORS["text"], "family": "Manrope, sans-serif"}, "x": 0.02},
        paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["surface"],
        font={"color": COLORS["text"], "family": "Manrope, sans-serif", "size": 12},
        height=290,
        margin={"l": 92, "r": 20, "t": 44, "b": 46},
        xaxis={"side": "bottom", "tickfont": {"family": "Manrope, sans-serif", "size": 11, "color": COLORS["muted"]}},
        yaxis={"autorange": "reversed", "tickfont": {"family": "Manrope, sans-serif", "size": 11, "color": COLORS["muted"]}},
        hoverlabel={
            "bgcolor": COLORS["surface"],
            "bordercolor": COLORS["border"],
            "font": {"color": COLORS["text"], "family": "Manrope, sans-serif", "size": 12},
        },
    )
    return fig


def build_three_verdict_matrix_chart(
    verdict_counts: dict[str, dict[str, int]],
    title: str,
) -> go.Figure:
    """Build an interactive 2x3 Plotly matrix for Likely Real / Inconclusive / Likely AI-Manipulated."""
    verdict_order = ["Likely Real", "Inconclusive", "Likely AI-Manipulated"]
    real_row = [int(verdict_counts["real"].get(v, 0)) for v in verdict_order]
    fake_row = [int(verdict_counts["fake"].get(v, 0)) for v in verdict_order]
    real_tot = max(1, sum(real_row))
    fake_tot = max(1, sum(fake_row))

    z = [real_row, fake_row]
    max_val = max(1, *(real_row + fake_row))
    text = [
        [f"<b>{v}</b><br>{v / real_tot * 100:.1f}%" for v in real_row],
        [f"<b>{v}</b><br>{v / fake_tot * 100:.1f}%" for v in fake_row],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Likely real", "Inconclusive", "Likely AI-manip."],
            y=["Actual real", "Actual fake"],
            colorscale=[
                [0.0, "#F0F4FA"],
                [0.5, "#9BB3F5"],
                [1.0, "#2F5BEA"],
            ],
            showscale=False,
            hovertemplate="%{y}<br>Verdict: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    for r_idx, row in enumerate(text):
        for c_idx, cell_html in enumerate(row):
            fg = "#FFFFFF" if z[r_idx][c_idx] > max_val * 0.52 else COLORS["text"]
            fig.add_annotation(
                x=c_idx,
                y=r_idx,
                text=cell_html,
                showarrow=False,
                font={"size": 12, "family": "Manrope, sans-serif", "color": fg},
            )
    fig.update_layout(
        title={"text": title, "font": {"size": 14, "color": COLORS["text"], "family": "Manrope, sans-serif"}, "x": 0.02},
        paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["surface"],
        font={"color": COLORS["text"], "family": "Manrope, sans-serif", "size": 12},
        height=260,
        margin={"l": 92, "r": 20, "t": 44, "b": 46},
        xaxis={"side": "bottom", "tickfont": {"family": "Manrope, sans-serif", "size": 10.5, "color": COLORS["muted"]}},
        yaxis={"autorange": "reversed", "tickfont": {"family": "Manrope, sans-serif", "size": 11, "color": COLORS["muted"]}},
        hoverlabel={
            "bgcolor": COLORS["surface"],
            "bordercolor": COLORS["border"],
            "font": {"color": COLORS["text"], "family": "Manrope, sans-serif", "size": 12},
        },
    )
    return fig
