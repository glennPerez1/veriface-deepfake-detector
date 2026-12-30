"""Model Report page: metrics, confusion matrices, before/after table, video checks, and failure cases.

Reads strictly from real saved outputs written by scripts/evaluate.py under reports/.
No metrics are hardcoded or invented in the UI layer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import REPORTS_DIR
from ui.charts import build_binary_confusion_matrix_chart, build_three_verdict_matrix_chart
from ui.components import render_banner, render_brand_header, render_limitations_note
from ui.theme import apply_theme

st.set_page_config(
    page_title="Model Report — VeriFace",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='6' fill='%23131A26'/><path d='M9 12V9h3M20 9h3v3M23 20v3h-3M12 23H9v-3' fill='none' stroke='%234F8CFF' stroke-width='2.5'/></svg>",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_theme()
render_brand_header()


def _load_metrics(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or "after_finetuned" not in data:
        return None
    return data


def _metric_card_html(title: str, m: dict[str, Any], tv: dict[str, Any]) -> str:
    return (
        f'<div class="vf-card" style="height:100%;">'
        f'<div class="vf-step-num">{title}</div>'
        f'<div class="vf-score-label">ROC-AUC (Binary)</div>'
        f'<div class="vf-score-value" style="font-size:2rem; margin-bottom:12px;">{m["roc_auc"]:.4f}</div>'
        f'<div class="vf-meta-grid">'
        f'<div><div class="vf-meta-label">FPR @{m["threshold"]:.2f}</div>'
        f'<div class="vf-meta-value">{m["fpr"]:.4f}</div></div>'
        f'<div><div class="vf-meta-label">Recall @{m["threshold"]:.2f}</div>'
        f'<div class="vf-meta-value">{m["recall"]:.4f}</div></div>'
        f'<div><div class="vf-meta-label">F1 @{m["threshold"]:.2f}</div>'
        f'<div class="vf-meta-value">{m["f1"]:.4f}</div></div>'
        f'<div><div class="vf-meta-label">Inconclusive</div>'
        f'<div class="vf-meta-value">{tv["inconclusive_count"]}/{tv["count"]} ({tv["inconclusive_rate"] * 100:.1f}%)</div></div>'
        f"</div></div>"
    )


metrics_path = REPORTS_DIR / "metrics.json"
cm_png_path = REPORTS_DIR / "confusion_matrix.png"
failure_md_path = REPORTS_DIR / "failure_cases.md"
accuracy_md_path = REPORTS_DIR / "accuracy_notes.md"

st.markdown("## Model Report")

metrics = _load_metrics(metrics_path)
if metrics is None:
    render_banner(
        "No Evaluation Report Found",
        "Run `scripts/evaluate.py` to generate `reports/metrics.json`, `reports/confusion_matrix.png`, and failure analysis from real evaluation outputs.",
        kind="warn",
    )
    render_limitations_note()
    st.stop()

# Prominent disclosure that the 108-image benchmark was evaluated more than once
render_banner(
    "Repeated-Evaluation Disclosure",
    metrics["repeated_evaluation_disclosure"],
    kind="warn",
)

# Model & threshold summary
thr = metrics["thresholds"]
st.markdown(
    f'<div class="vf-card">'
    f'<div class="vf-meta-grid" style="border-top:none; padding-top:0;">'
    f'<div><div class="vf-meta-label">Default Model</div>'
    f'<div class="vf-meta-value">{metrics["models"]["default_model_id"]}</div></div>'
    f'<div><div class="vf-meta-label">Base Comparison</div>'
    f'<div class="vf-meta-value">{metrics["models"]["base_model_id"]}</div></div>'
    f'<div><div class="vf-meta-label">Validation Thresholds</div>'
    f'<div class="vf-meta-value">bin={thr["binary_threshold"]:.2f} · real&lt;{thr["real_max"]:.2f} · fake&gt;{thr["fake_min"]:.2f}</div></div>'
    f'<div><div class="vf-meta-label">Keep Decision</div>'
    f'<div class="vf-meta-value">{"KEEP" if metrics["keep_decision"]["keep_fine_tuned"] else "REJECT"}</div></div>'
    f"</div></div>",
    unsafe_allow_html=True,
)

# Key metric cards
st.markdown("### Default Model — 108-Image Benchmark Summary")
c1, c2, c3 = st.columns(3, gap="medium")
with c1:
    st.markdown(
        _metric_card_html(
            f"Overall (n={metrics['after_finetuned']['overall']['count']})",
            metrics["after_finetuned"]["overall"],
            metrics["three_verdict"]["overall"],
        ),
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        _metric_card_html(
            f"Face Swaps (n={metrics['after_finetuned']['face_swaps']['count']})",
            metrics["after_finetuned"]["face_swaps"],
            metrics["three_verdict"]["face_swaps"],
        ),
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        _metric_card_html(
            f"AI Faces (n={metrics['after_finetuned']['ai_faces']['count']})",
            metrics["after_finetuned"]["ai_faces"],
            metrics["three_verdict"]["ai_faces"],
        ),
        unsafe_allow_html=True,
    )

# Before vs After Fine-Tuning table
st.markdown("### Before vs After Fine-Tuning")
st.caption(
    f"Base model evaluated at threshold {thr['base_comparison_threshold']:.2f}; "
    f"fine-tuned default evaluated at validation-selected threshold {thr['binary_threshold']:.2f} "
    f"(chosen on validation split n={metrics['validation']['val_count']})."
)
ba_rows = []
for key, label in [
    ("overall", "Overall (n=108)"),
    ("face_swaps", "Face Swaps (n=54)"),
    ("ai_faces", "AI Faces (n=54)"),
]:
    bm = metrics["before_base"][key]
    am = metrics["after_finetuned"][key]
    vm = metrics["validation"]["metrics"][key]
    ba_rows.append(
        {
            "Subset": label,
            "Val AUC (n=262)": f"{vm['roc_auc']:.4f}",
            "Base AUC": f"{bm['roc_auc']:.4f}",
            "Fine-Tuned AUC": f"{am['roc_auc']:.4f}",
            "Base FPR": f"{bm['fpr']:.4f}",
            "Fine-Tuned FPR": f"{am['fpr']:.4f}",
            "Base Recall": f"{bm['recall']:.4f}",
            "Fine-Tuned Recall": f"{am['recall']:.4f}",
            "Base F1": f"{bm['f1']:.4f}",
            "Fine-Tuned F1": f"{am['f1']:.4f}",
        }
    )
st.dataframe(ba_rows, width="stretch", hide_index=True)

# Three-verdict counts table
st.markdown("### Three-Verdict Counts")
st.caption(
    f"Using locked bands: Likely Real (< {thr['real_max']:.2f}), "
    f"Inconclusive ({thr['real_max']:.2f}–{thr['fake_min']:.2f}), "
    f"Likely AI-Manipulated (> {thr['fake_min']:.2f})."
)
tv_rows = []
for key, label in [("overall", "Overall"), ("face_swaps", "Face Swaps"), ("ai_faces", "AI Faces")]:
    tv = metrics["three_verdict"][key]
    tv_rows.append(
        {
            "Subset": label,
            "Actual": f"Real ({tv['real_total']})",
            "Likely Real": tv["real"]["Likely Real"],
            "Inconclusive": tv["real"]["Inconclusive"],
            "Likely AI-Manipulated": tv["real"]["Likely AI-Manipulated"],
            "Strict Rate": f"FPR {tv['strict_fpr']:.4f}",
        }
    )
    tv_rows.append(
        {
            "Subset": label,
            "Actual": f"Fake ({tv['fake_total']})",
            "Likely Real": tv["fake"]["Likely Real"],
            "Inconclusive": tv["fake"]["Inconclusive"],
            "Likely AI-Manipulated": tv["fake"]["Likely AI-Manipulated"],
            "Strict Rate": f"Recall {tv['strict_recall']:.4f} / FNR {tv['strict_fnr']:.4f}",
        }
    )
st.dataframe(tv_rows, width="stretch", hide_index=True)

# Interactive Plotly Confusion Matrices
st.markdown("### Confusion Matrices (Interactive)")
bcol1, bcol2, bcol3 = st.columns(3, gap="small")
with bcol1:
    st.plotly_chart(
        build_binary_confusion_matrix_chart(metrics["before_base"]["overall"], "Base Overall (@0.50)"),
        width="stretch",
        config={"displayModeBar": False},
    )
with bcol2:
    st.plotly_chart(
        build_binary_confusion_matrix_chart(metrics["after_finetuned"]["overall"], f"Fine-Tuned Overall (@{thr['binary_threshold']:.2f})"),
        width="stretch",
        config={"displayModeBar": False},
    )
with bcol3:
    st.plotly_chart(
        build_binary_confusion_matrix_chart(metrics["after_finetuned"]["face_swaps"], f"Fine-Tuned Swaps (@{thr['binary_threshold']:.2f})"),
        width="stretch",
        config={"displayModeBar": False},
    )

tcol1, tcol2, tcol3 = st.columns(3, gap="small")
with tcol1:
    st.plotly_chart(
        build_three_verdict_matrix_chart(metrics["three_verdict"]["overall"], "3-Verdict: Overall"),
        width="stretch",
        config={"displayModeBar": False},
    )
with tcol2:
    st.plotly_chart(
        build_three_verdict_matrix_chart(metrics["three_verdict"]["face_swaps"], "3-Verdict: Face Swaps"),
        width="stretch",
        config={"displayModeBar": False},
    )
with tcol3:
    st.plotly_chart(
        build_three_verdict_matrix_chart(metrics["three_verdict"]["ai_faces"], "3-Verdict: AI Faces"),
        width="stretch",
        config={"displayModeBar": False},
    )

if cm_png_path.exists():
    with st.expander("View static PNG export (`reports/confusion_matrix.png`)"):
        st.image(str(cm_png_path), width="stretch")

# Video mode & aggregation comparisons
st.markdown("### Video Mode & Aggregation Comparisons")
p6 = metrics.get("phase6_fullframe_video_comparison")
if p6:
    st.markdown(f"**Phase 6 Full-Frame Smartphone Test — `{p6['dataset']}`**")
    st.caption(p6["note"])
    p6_sum_rows = []
    for mode_name, aggs in p6["summary"].items():
        for agg_name, s in aggs.items():
            rv = s["real_verdicts"]
            fv = s["fake_verdicts"]
            p6_sum_rows.append(
                {
                    "Mode": mode_name,
                    "Aggregation": agg_name,
                    "ROC-AUC": f"{s['roc_auc']:.4f}",
                    "Mean Real": f"{s['real_mean_score']:.4f}",
                    "Mean Fake": f"{s['fake_mean_score']:.4f}",
                    "Real (R/I/M)": f"{rv['Likely Real']}/{rv['Inconclusive']}/{rv['Likely AI-Manipulated']}",
                    "Fake (R/I/M)": f"{fv['Likely Real']}/{fv['Inconclusive']}/{fv['Likely AI-Manipulated']}",
                }
            )
    st.dataframe(p6_sum_rows, width="stretch", hide_index=True)

    with st.expander("Per-video scores and confound notes (Phase 6 smartphone pairs)"):
        pv_rows = [
            {
                "Mode": v["mode"],
                "Pair": v["pair_id"],
                "Truth": v["truth"],
                "Res": v["resolution"],
                "Mean": f"{v['mean']:.4f}" if v["mean"] is not None else "N/A",
                "Median": f"{v['median']:.4f}" if v["median"] is not None else "N/A",
                "Top-K": f"{v['top_k']:.4f}" if v["top_k"] is not None else "N/A",
                "Verdict (Med)": v["verdict_median"],
                "Confound Note": v["confound_note"],
            }
            for v in p6["videos"]
        ]
        st.dataframe(pv_rows, width="stretch", hide_index=True)

p5 = metrics.get("phase5_video_comparison")
if p5:
    with st.expander("Phase 5 comparison (Celeb-DF validation crops + Intel real clips)"):
        st.caption(p5["note"])
        st.dataframe(p5["rows"], width="stretch", hide_index=True)

# Initial 4-model selection check
ms = metrics.get("initial_model_selection")
if ms:
    st.markdown("### Initial Baseline Model Selection (Historical Context)")
    st.caption(
        f"120 images ({ms['dataset_summary']['tuning_count']} tuning / "
        f"{ms['dataset_summary']['test_count']} test once). "
        f"Selected `{ms['selected_model_id']}` at margin `{ms['selected_margin']}` "
        f"(tuning AUC {ms['tuning_auc']:.4f} -> one-time test AUC {ms['test_roc_auc']:.4f}, "
        f"FPR {ms['test_binary']['fpr']:.4f}, Recall {ms['test_binary']['recall']:.4f})."
    )
    st.dataframe(ms["tuning_best_per_model"], width="stretch", hide_index=True)

# Failure Cases (at least 6 real cases)
cases = metrics.get("failure_cases", [])
st.markdown(f"### Failure & Edge Cases ({len(cases)} Real Examples)")
st.caption(
    "No benchmark images are committed to the repo. Scores and metadata come directly from "
    "saved 108-image evaluation outputs generated by `scripts/evaluate.py`."
)
fc_table = [
    {
        "ID": c["case_id"],
        "File": c["filename"],
        "Truth": c["truth"],
        "Subtype / Generator": f"{c['subtype']} ({c['generator']})",
        "Res": c["resolution"],
        "Base Score": f"{c['base_score']:.4f}" if c["base_score"] is not None else "N/A",
        "Fine-Tuned": f"{c['finetuned_score']:.4f}",
        "Verdict": c["finetuned_verdict"],
        "Category": c["category"],
    }
    for c in cases
]
st.dataframe(fc_table, width="stretch", hide_index=True)

for c in cases:
    with st.expander(f"{c['case_id']} · {c['filename']} — {c['category']}"):
        base_str = f"{c['base_score']:.4f}" if c["base_score"] is not None else "N/A"
        st.markdown(
            f"- **Ground truth:** `{c['truth']}` (`{c['subtype']}`, generator: `{c['generator']}`)\n"
            f"- **Source:** `{c['source_dataset']}` (`{c['source_id']}`)\n"
            f"- **Resolution / Detector confidence:** `{c['resolution']}` · `{c['det_confidence']}`\n"
            f"- **Scores:** Base `{base_str}` -> Fine-Tuned `{c['finetuned_score']:.4f}` (**{c['finetuned_verdict']}**)\n"
            f"- **Likely reason:** {c['likely_reason']}"
        )

# Limitations & Notes
st.markdown("### Limitations & Licensing Notes")
for item in metrics.get("limitations", []):
    st.markdown(f"- {item}")

if accuracy_md_path.exists():
    with st.expander("Full generated report (`reports/accuracy_notes.md`)"):
        st.markdown(accuracy_md_path.read_text(encoding="utf-8"))

if failure_md_path.exists():
    with st.expander("Full failure-case log (`reports/failure_cases.md`)"):
        st.markdown(failure_md_path.read_text(encoding="utf-8"))

render_limitations_note()
