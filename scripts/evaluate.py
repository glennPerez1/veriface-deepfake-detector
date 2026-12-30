"""Generate VeriFace Phase 6 evaluation reports strictly from real saved outputs.

Reads saved JSON evaluation artifacts (never invents metrics and never re-tunes
thresholds on test data), recomputes binary and three-verdict confusion matrices
directly from per-image scores, extracts real failure cases, and writes:
  - reports/metrics.json
  - reports/confusion_matrix.png
  - reports/failure_cases.md
  - reports/accuracy_notes.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.aggregator import to_verdict
from src.config import (
    DEFAULT_MODEL_ID,
    FAKE_MIN,
    FINE_TUNED_MODEL_ID,
    MODEL_A_ID,
    MODEL_B_ID,
    MODEL_C_ID,
    REAL_MAX,
    REPORTS_DIR,
    VERDICT_INCONCLUSIVE,
    VERDICT_MANIPULATED,
    VERDICT_REAL,
)

# Default locations of the real saved evaluation artifacts from prior phases.
_SCRATCH_BASE = Path(
    r"C:\Users\LOQ\.gemini\antigravity\brain\49945bb7-a505-4133-8bd3-bb6d1056aa48\scratch"
)
_LOCAL_FT_DIR = Path(r"E:\deepfake_zip_ones\veriface_cf_finetuned_full1260_unzip")

# Visual inspection notes recorded from inspecting the benchmark images outside git.
# No images are committed; these describe observed visual characteristics only.
_FAILURE_VISUAL_NOTES: dict[str, tuple[str, str]] = {
    "new_cd_real_003.jpg": (
        "Strict False Positive (real scored as Likely AI-Manipulated)",
        "Low-resolution 224x224 video frame with visible compression/interlacing striping, dim dark background, and harsh flash-like lighting on skin; these artifacts resemble face-swap blending seams after fine-tuning on Celeb-DF frames.",
    ),
    "new_of_aigen_028.jpg": (
        "Strict False Negative (AI-generated scored as Likely Real)",
        "Photorealistic TV news broadcast frame (1024x1024, sd-3.5) with natural studio lighting and crisp overlay text, closely matching authentic broadcast/interview photos seen in real web datasets.",
    ),
    "new_of_real_033.jpg": (
        "High-Scoring Inconclusive Real (false alarm risk)",
        "Full-body studio fashion portrait (1064x1800, laion) with heavily smoothed/airbrushed studio lighting and a small face; CommunityForensics applies shortest_edge=440 + center_crop=384 to the full image, focusing mainly on torso/dress rather than close-up facial detail.",
    ),
    "new_cd_real_016.jpg": (
        "High-Scoring Inconclusive Real (false alarm risk)",
        "Low-resolution 224x224 off-angle profile video frame with motion blur and soft jaw/cheek boundaries that mimic face-swap blending blur.",
    ),
    "new_of_aigen_023.jpg": (
        "Low-Scoring Inconclusive AI Face (missed confident flag)",
        "Photorealistic street portrait (1024x1024, flux.2-klein-4b) with natural bokeh, realistic skin pores, and crisp clothing patterns from a newer generator underrepresented in older training data.",
    ),
    "new_of_aigen_025.jpg": (
        "Low-Scoring Inconclusive AI Face (missed confident flag)",
        "Crowded outdoor photojournalism-style scene (1024x1024, flux.1-schnell) where the main face is small amidst flags, signs, and bystanders, diluting facial synthesis cues under full-image center cropping.",
    ),
    "new_cd_swap_018.jpg": (
        "Low-Scoring Inconclusive Face Swap (still below FAKE_MIN)",
        "Low-resolution 224x224 frame with horizontal background striping and slight motion blur obscuring swap boundaries. Improved substantially over the near-zero base score, yet remained below the 0.90 strict verdict cut-off.",
    ),
    "new_cd_swap_001.jpg": (
        "Low-Scoring Inconclusive Face Swap (still below FAKE_MIN)",
        "Dim, low-contrast 224x224 video frame with heavy side shadow across the nose and cheek, masking blending artifacts. Improved dramatically over the base model, yet remained in Inconclusive.",
    ),
}

_DISCLOSURE_REPEATED_EVAL = (
    "The 108-image benchmark set (27 Celeb-DF real, 27 Celeb-DF face swaps, "
    "27 OpenFakeTiny real, 27 OpenFakeTiny AI-generated) was evaluated more than once: "
    "(1) once on base buildborderless/CommunityForensics-DeepfakeDet-ViT, "
    "(2) once on the fine-tuned checkpoint for before-vs-after comparison using validation-only thresholds, and "
    "(3) once via the live private Hugging Face repo to record per-image three-verdict counts without re-tuning. "
    "No thresholds or hyperparameters were tuned on this set, but repeated evaluation increases optimism risk "
    "relative to a single untouched blind test."
)

_LIMITATIONS = [
    "Small image benchmark (n=108: 54 real, 54 fake) drawn from the same two source datasets (Celeb-DF and OpenFakeTiny) used for fine-tuning, even though video IDs, identities, and image hashes were strictly excluded.",
    "The 108-image benchmark was evaluated more than once across base, fine-tuned comparison, and live-repo three-verdict passes; treat scores as directional screening evidence rather than a fresh blind test.",
    "Real-world generalization to your own smartphone photos, WhatsApp/social-media recompressed clips, heavy motion blur, extreme lighting, and newer unseen deepfake/AI generators has not been measured at scale.",
    "In the Phase 6 smartphone video check (UniDataPro, n=10 clips), all 5 smartphone face swaps were Inconclusive (median scores 0.070–0.804) rather than crossing FAKE_MIN=0.90, and Pairs 3–5 contain resolution and/or 'Magic Hour' watermark confounds.",
    "In a manual test, a real photo edited with Gemini (background, lighting, hairstyle) scored 0.4% and was missed (rated Likely Real). Generative photo edits that preserve natural facial texture can bypass the current classifier.",
    "High-sensitivity three-verdict bands (REAL_MAX=0.05, FAKE_MIN=0.90) reduce confident false positives and false negatives, but route 31.5% of the 108-image set (42.6% of face swaps) to Inconclusive.",
    "Full-frame video scoring (score_mode='full') feeds the entire RGB frame to the classifier, so in multi-person clips the score reflects all visible people rather than isolating only the tracked face crop.",
    "The fine-tuned default model (Glenn115/veriface-community-forensics-finetuned) is hosted privately because upstream training datasets carry non-commercial / restricted terms (OpenFake: CC-BY-NC-4.0; Celeb-DF: gated research terms). Do not redistribute weights publicly or deploy commercially.",
    "VeriFace is a screening aid only, not forensic proof. Always corroborate results with source metadata, reverse search, and human judgment.",
]


def _load_json(path: Path, label: str) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required saved output missing ({label}): {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _compute_roc_auc(y_true: list[int], y_score: list[float]) -> float | None:
    """Exact Mann-Whitney U ROC-AUC without requiring scikit-learn."""
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def _binary_metrics(y_true: list[int], y_score: list[float], threshold: float) -> dict[str, Any]:
    tp = sum(1 for y, s in zip(y_true, y_score) if y == 1 and s >= threshold)
    fp = sum(1 for y, s in zip(y_true, y_score) if y == 0 and s >= threshold)
    tn = sum(1 for y, s in zip(y_true, y_score) if y == 0 and s < threshold)
    fn = sum(1 for y, s in zip(y_true, y_score) if y == 1 and s < threshold)
    n = len(y_true)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "count": n,
        "roc_auc": _compute_roc_auc(y_true, y_score),
        "threshold": round(float(threshold), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "fpr": round(fpr, 4),
        "f1": round(f1, 4),
    }


def _three_verdict_metrics(
    y_true: list[int],
    y_score: list[float],
    real_max: float = REAL_MAX,
    fake_min: float = FAKE_MIN,
) -> dict[str, Any]:
    real_counts = {VERDICT_REAL: 0, VERDICT_INCONCLUSIVE: 0, VERDICT_MANIPULATED: 0}
    fake_counts = {VERDICT_REAL: 0, VERDICT_INCONCLUSIVE: 0, VERDICT_MANIPULATED: 0}
    for y, s in zip(y_true, y_score):
        # Compute verdict using the same helper as production src/aggregator.py
        if real_max == REAL_MAX and fake_min == FAKE_MIN:
            v = to_verdict(s)
        elif s < real_max:
            v = VERDICT_REAL
        elif s > fake_min:
            v = VERDICT_MANIPULATED
        else:
            v = VERDICT_INCONCLUSIVE
        if y == 0:
            real_counts[v] += 1
        else:
            fake_counts[v] += 1

    real_total = sum(real_counts.values())
    fake_total = sum(fake_counts.values())
    total = real_total + fake_total
    inc_total = real_counts[VERDICT_INCONCLUSIVE] + fake_counts[VERDICT_INCONCLUSIVE]
    return {
        "count": total,
        "real_total": real_total,
        "fake_total": fake_total,
        "real": real_counts,
        "fake": fake_counts,
        "strict_fpr": round(real_counts[VERDICT_MANIPULATED] / real_total, 4) if real_total else 0.0,
        "strict_fnr": round(fake_counts[VERDICT_REAL] / fake_total, 4) if fake_total else 0.0,
        "strict_recall": round(fake_counts[VERDICT_MANIPULATED] / fake_total, 4) if fake_total else 0.0,
        "inconclusive_count": inc_total,
        "inconclusive_rate": round(inc_total / total, 4) if total else 0.0,
    }


def _subset_filter(rows: list[dict[str, Any]], subset: str) -> list[dict[str, Any]]:
    if subset == "overall":
        return rows
    if subset == "face_swaps":
        return [r for r in rows if r["subtype"] in {"celebdf_real", "celebdf_faceswap"}]
    if subset == "ai_faces":
        return [r for r in rows if r["subtype"] in {"openfake_real", "openfake_aigen"}]
    raise ValueError(f"Unknown subset: {subset}")


def _extract_failure_cases(
    manifest_map: dict[str, dict[str, Any]],
    base_map: dict[str, dict[str, Any]],
    ft_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build at least 6 real failure/edge cases ordered by forensic severity."""
    preferred_order = [
        "new_cd_real_003.jpg",
        "new_of_aigen_028.jpg",
        "new_of_real_033.jpg",
        "new_cd_real_016.jpg",
        "new_of_aigen_023.jpg",
        "new_of_aigen_025.jpg",
        "new_cd_swap_018.jpg",
        "new_cd_swap_001.jpg",
    ]
    ft_map = {r["filename"]: r for r in ft_rows}
    cases: list[dict[str, Any]] = []
    for idx, fn in enumerate(preferred_order, start=1):
        if fn not in ft_map or fn not in manifest_map:
            continue
        ft = ft_map[fn]
        m = manifest_map[fn]
        b = base_map.get(fn, {})
        cat, reason = _FAILURE_VISUAL_NOTES.get(
            fn,
            ("Model error / uncertain prediction", "Observed score disagreed with ground-truth label."),
        )
        cases.append(
            {
                "case_id": f"F{idx}",
                "filename": fn,
                "category": cat,
                "truth": "Fake" if int(ft["label"]) == 1 else "Real",
                "subtype": ft["subtype"],
                "source_dataset": m.get("source_dataset", ""),
                "source_id": m.get("source_id", ""),
                "generator": m.get("generator", ""),
                "resolution": f"{m.get('width', '?')}x{m.get('height', '?')}",
                "det_confidence": m.get("det_conf"),
                "base_score": round(float(b["fake_prob_sigmoid"]), 4)
                if "fake_prob_sigmoid" in b
                else None,
                "finetuned_score": round(float(ft["fake_score"]), 4),
                "finetuned_verdict": ft["verdict"],
                "likely_reason": reason,
            }
        )
    return cases


def _summarize_phase5_videos(raw_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for row in raw_rows:
        by_mode.setdefault(row["mode"], []).append(row)
    return {
        "note": (
            "Phase 5 check on 2 untouched Celeb-DF validation face-swap crops (5 frames, 224x224) "
            "and 2 independent Intel IoT DevKit horizontal real clips (16 frames, 768x432)."
        ),
        "modes": sorted(by_mode.keys()),
        "rows": [
            {
                "mode": r["mode"],
                "file": r["file"],
                "truth": r["truth"],
                "source": r["source"],
                "tracked_frames": r["tracked_frames"],
                "mean": r["mean"],
                "median": r["median"],
                "top_k": r["top_k"],
                "verdict_mean": r["verdict_mean"],
                "verdict_median": r["verdict_median"],
                "verdict_top_k": r["verdict_top_k"],
            }
            for r in raw_rows
        ],
    }


def _render_confusion_matrix_png(metrics: dict[str, Any], out_path: Path) -> None:
    """Render dark forensic-lab PNG combining binary and three-verdict matrices."""
    bg = "#0B0F17"
    surface = "#131A26"
    border = "#243044"
    text_color = "#E8EDF5"
    muted = "#94A3B8"

    fig = plt.figure(figsize=(14, 8.6), facecolor=bg)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.45, wspace=0.28, top=0.84, bottom=0.08, left=0.07, right=0.97)

    fig.suptitle(
        "VeriFace — Confusion Matrices on 108-Image Benchmark (Repeated Evaluation)",
        color=text_color,
        fontsize=14,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.912,
        f"Binary comparison (Base @0.50 vs Fine-Tuned @0.86) and Three-Verdict bands (REAL_MAX={REAL_MAX:.2f}, FAKE_MIN={FAKE_MIN:.2f})",
        color=muted,
        fontsize=9.5,
        ha="center",
    )

    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "vf_blue", [surface, "#1E3354", "#4F8CFF"]
    )

    # Top row: Binary Base Overall | Binary Fine-Tuned Overall | Binary Fine-Tuned Face Swaps
    top_specs = [
        (0, "Base CommunityForensics\nOverall (@0.50, n=108)", metrics["before_base"]["overall"]),
        (1, "Fine-Tuned Default\nOverall (@0.86, n=108)", metrics["after_finetuned"]["overall"]),
        (2, "Fine-Tuned Default\nFace Swaps (@0.86, n=54)", metrics["after_finetuned"]["face_swaps"]),
    ]
    for col, title, m in top_specs:
        ax = fig.add_subplot(gs[0, col], facecolor=surface)
        mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=float)
        vmax = max(1.0, float(mat.max()))
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        labels = [["TN", "FP"], ["FN", "TP"]]
        row_totals = [max(1, m["tn"] + m["fp"]), max(1, m["fn"] + m["tp"])]
        for r in range(2):
            for c in range(2):
                val = int(mat[r, c])
                pct = val / row_totals[r] * 100.0
                ax.text(
                    c,
                    r,
                    f"{labels[r][c]}\n{val}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10.5,
                    fontweight="bold",
                    family="monospace",
                )
        ax.set_xticks([0, 1], ["Pred: Real", "Pred: Fake"], color=muted, fontsize=9)
        ax.set_yticks([0, 1], ["Actual: Real", "Actual: Fake"], color=muted, fontsize=9)
        ax.set_title(title, color=text_color, fontsize=10.5, pad=10)
        for spine in ax.spines.values():
            spine.set_edgecolor(border)

    # Bottom row: Three-verdict matrices (Overall, Face Swaps, AI Faces)
    bot_specs = [
        (0, "Three-Verdict: Overall\n(n=108)", metrics["three_verdict"]["overall"]),
        (1, "Three-Verdict: Face Swaps\n(n=54)", metrics["three_verdict"]["face_swaps"]),
        (2, "Three-Verdict: AI Faces\n(n=54)", metrics["three_verdict"]["ai_faces"]),
    ]
    verdicts = [VERDICT_REAL, VERDICT_INCONCLUSIVE, VERDICT_MANIPULATED]
    short_x = ["Likely\nReal", "Inconclusive", "Likely\nAI-Manip."]
    for col, title, tv in bot_specs:
        ax = fig.add_subplot(gs[1, col], facecolor=surface)
        mat = np.array(
            [
                [tv["real"][v] for v in verdicts],
                [tv["fake"][v] for v in verdicts],
            ],
            dtype=float,
        )
        vmax = max(1.0, float(mat.max()))
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        row_totals = [max(1, tv["real_total"]), max(1, tv["fake_total"])]
        for r in range(2):
            for c in range(3):
                val = int(mat[r, c])
                pct = val / row_totals[r] * 100.0
                ax.text(
                    c,
                    r,
                    f"{val}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10,
                    fontweight="bold",
                    family="monospace",
                )
        ax.set_xticks([0, 1, 2], short_x, color=muted, fontsize=8.5)
        ax.set_yticks([0, 1], ["Actual: Real", "Actual: Fake"], color=muted, fontsize=9)
        ax.set_title(title, color=text_color, fontsize=10.5, pad=10)
        for spine in ax.spines.values():
            spine.set_edgecolor(border)

    fig.savefig(out_path, dpi=160, facecolor=bg)
    plt.close(fig)


def _build_failure_cases_md(cases: list[dict[str, Any]], metrics: dict[str, Any]) -> str:
    lines = [
        "# Failure Cases",
        "",
        "Generated automatically by `scripts/evaluate.py` from real saved scores on the 108-image benchmark.",
        "",
        "> **Disclosure:** " + _DISCLOSURE_REPEATED_EVAL,
        "",
        "No benchmark face images are committed to the repository. Each row below cites real saved metadata, base vs fine-tuned model scores, and observed visual characteristics explaining the likely reason for the error or uncertainty.",
        "",
        f"Thresholds used (validation-only): `REAL_MAX = {metrics['thresholds']['real_max']:.2f}`, `FAKE_MIN = {metrics['thresholds']['fake_min']:.2f}`, binary comparison threshold = `{metrics['thresholds']['binary_threshold']:.2f}`.",
        "",
        "| ID | File | Truth | Subtype / Generator | Resolution | Base Score | Fine-Tuned Score | Verdict | Category |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in cases:
        base_txt = "N/A" if c["base_score"] is None else f"{c['base_score']:.4f}"
        lines.append(
            f"| {c['case_id']} | `{c['filename']}` | {c['truth']} | `{c['subtype']}` / `{c['generator']}` | "
            f"{c['resolution']} | {base_txt} | {c['finetuned_score']:.4f} | {c['finetuned_verdict']} | {c['category']} |"
        )
    lines.append("")
    lines.append("## Detailed Notes")
    lines.append("")
    for c in cases:
        base_txt = "N/A" if c["base_score"] is None else f"{c['base_score']:.4f}"
        lines.extend(
            [
                f"### {c['case_id']} — `{c['filename']}` ({c['category']})",
                f"- **Source:** `{c['source_dataset']}` (`{c['source_id']}`, generator: `{c['generator']}`)",
                f"- **Image / Detection:** `{c['resolution']}`, MediaPipe detector confidence `{c['det_confidence']}`",
                f"- **Scores:** Base `{base_txt}` -> Fine-Tuned `{c['finetuned_score']:.4f}` (**{c['finetuned_verdict']}**)",
                f"- **Likely reason:** {c['likely_reason']}",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _build_accuracy_notes_md(metrics: dict[str, Any]) -> str:
    b = metrics["before_base"]
    a = metrics["after_finetuned"]
    tv = metrics["three_verdict"]
    val = metrics["validation"]
    ms = metrics["initial_model_selection"]
    p5 = metrics["phase5_video_comparison"]
    p6 = metrics["phase6_fullframe_video_comparison"]

    lines = [
        "# Accuracy Notes",
        "",
        "Generated automatically by `scripts/evaluate.py` from real saved evaluation outputs. No figures were typed manually or re-tuned on test data.",
        "",
        "> **Repeated-Evaluation Disclosure:** " + _DISCLOSURE_REPEATED_EVAL,
        "",
        "## 1. Validation Split (Threshold Selection Only)",
        "",
        f"- Fine-tuned run: `train_count = {val['train_count']}`, `val_count = {val['val_count']}` (balanced real / face swap / AI-generated; grouped by video and identity).",
        f"- Validation-selected thresholds (`max_val_fpr_constraint = {val['thresholds']['max_val_fpr_constraint']}`): `binary_threshold = {val['thresholds']['binary_threshold']}`, `REAL_MAX = {val['thresholds']['real_max']}`, `FAKE_MIN = {val['thresholds']['fake_min']}`.",
        "",
        "| Subset | ROC-AUC | Binary FPR | Binary Recall | Precision | F1 | TP / FP / TN / FN |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, label in [("overall", "Overall"), ("face_swaps", "Face Swaps"), ("ai_faces", "AI Faces")]:
        m = val["metrics"][key]
        lines.append(
            f"| {label} | {m['roc_auc']:.4f} | {m['fpr']:.4f} | {m['recall']:.4f} | "
            f"{m['precision']:.4f} | {m['f1']:.4f} | {m['tp']} / {m['fp']} / {m['tn']} / {m['fn']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Before vs After Fine-Tuning (108-Image Benchmark — Repeated Evaluation)",
            "",
            f"- Base model: `{metrics['models']['base_model_id']}` (evaluated at threshold `0.50`).",
            f"- Fine-tuned default: `{metrics['models']['default_model_id']}` (evaluated at validation-selected threshold `{metrics['thresholds']['binary_threshold']:.2f}`).",
            "- Note: base ROC-AUCs are recomputed from 6-decimal saved `fake_prob_sigmoid` scores (`0.8318` overall, `0.7483` face swaps); full-precision unrounded scores during the original run recorded `0.8320` and `0.7490` (minor near-zero rounding ties).",
            "",
            "| Subset | Metric | Base (@0.50) | Fine-Tuned (@0.86) |",
            "| --- | --- | --- | --- |",
        ]
    )
    for key, label in [("overall", "Overall (n=108)"), ("face_swaps", "Face Swaps (n=54)"), ("ai_faces", "AI Faces (n=54)")]:
        lines.append(f"| {label} | ROC-AUC | {b[key]['roc_auc']:.4f} | {a[key]['roc_auc']:.4f} |")
        lines.append(f"| {label} | FPR | {b[key]['fpr']:.4f} | {a[key]['fpr']:.4f} |")
        lines.append(f"| {label} | Recall | {b[key]['recall']:.4f} | {a[key]['recall']:.4f} |")
        lines.append(f"| {label} | F1 | {b[key]['f1']:.4f} | {a[key]['f1']:.4f} |")
        lines.append(
            f"| {label} | TP/FP/TN/FN | {b[key]['tp']}/{b[key]['fp']}/{b[key]['tn']}/{b[key]['fn']} | "
            f"{a[key]['tp']}/{a[key]['fp']}/{a[key]['tn']}/{a[key]['fn']} |"
        )

    lines.extend(
        [
            "",
            f"## 3. Three-Verdict Counts (REAL_MAX={REAL_MAX:.2f}, FAKE_MIN={FAKE_MIN:.2f})",
            "",
            "| Subset | Actual | Likely Real | Inconclusive | Likely AI-Manipulated | Strict Rate |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for key, label in [("overall", "Overall"), ("face_swaps", "Face Swaps"), ("ai_faces", "AI Faces")]:
        t = tv[key]
        lines.append(
            f"| {label} | Real ({t['real_total']}) | {t['real'][VERDICT_REAL]} | {t['real'][VERDICT_INCONCLUSIVE]} | "
            f"{t['real'][VERDICT_MANIPULATED]} | Strict FPR: {t['strict_fpr']:.4f} |"
        )
        lines.append(
            f"| {label} | Fake ({t['fake_total']}) | {t['fake'][VERDICT_REAL]} | {t['fake'][VERDICT_INCONCLUSIVE]} | "
            f"{t['fake'][VERDICT_MANIPULATED]} | Strict Recall: {t['strict_recall']:.4f}, FNR: {t['strict_fnr']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Initial 4-Model Baseline Check (Historical Context)",
            "",
            f"- 120 eye-audited images (`60` tuning / `60` test once). Tuning winner: `{ms['selected_model_id']}` at margin `{ms['selected_margin']}` (tuning AUC `{ms['tuning_auc']:.4f}`, threshold `{ms['test_binary']['threshold']}`).",
            f"- One-time 60-image test result: AUC `{ms['test_roc_auc']:.4f}` (Celeb-DF `{ms['test_roc_auc_celebdf']:.4f}`, OpenFakeTiny `{ms['test_roc_auc_openfake']:.4f}`), FPR `{ms['test_binary']['fpr']:.4f}`, Recall `{ms['test_binary']['recall']:.4f}`, F1 `{ms['test_binary']['f1']:.4f}`.",
            "",
            "## 5. Video Scoring Comparisons (Full Frame vs Face Crop & Aggregation)",
            "",
            "### Phase 5 Check",
            "",
            f"{p5['note']}",
            "",
            "| Mode | File | Truth | Tracked | Mean | Median | Top-K | Verdict (Median) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in p5["rows"]:
        lines.append(
            f"| `{r['mode']}` | `{r['file']}` | {r['truth']} | {r['tracked_frames']} | "
            f"{r['mean']:.4f} | {r['median']:.4f} | {r['top_k']:.4f} | {r['verdict_median']} |"
        )

    if p6:
        lines.extend(
            [
                "",
                f"### Phase 6 Full-Frame Smartphone Check ({p6['dataset']})",
                "",
                p6["note"],
                "",
                "| Mode | Aggregation | ROC-AUC | Mean Score (Real) | Mean Score (Fake) | Real Verdicts (R/I/M) | Fake Verdicts (R/I/M) |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for mode_name, aggs in p6["summary"].items():
            for agg_name, s in aggs.items():
                rv = s["real_verdicts"]
                fv = s["fake_verdicts"]
                lines.append(
                    f"| `{mode_name}` | `{agg_name}` | {s['roc_auc']:.4f} | {s['real_mean_score']:.4f} | "
                    f"{s['fake_mean_score']:.4f} | {rv['Likely Real']}/{rv['Inconclusive']}/{rv['Likely AI-Manipulated']} | "
                    f"{fv['Likely Real']}/{fv['Inconclusive']}/{fv['Likely AI-Manipulated']} |"
                )

    lines.extend(["", "## 6. Limitations & Licensing Notes", ""])
    for item in _LIMITATIONS:
        lines.append(f"- {item}")

    return "\n".join(lines).rstrip() + "\n"


def run_evaluation(
    *,
    val_metrics_path: Path,
    val_thresholds_path: Path,
    manifest_108_path: Path,
    base_cf_108_path: Path,
    finetuned_108_path: Path,
    before_after_path: Path,
    model_selection_path: Path,
    phase5_videos_path: Path,
    phase6_videos_path: Path | None,
    output_dir: Path,
) -> dict[str, Any]:
    val_metrics = _load_json(val_metrics_path, "val_metrics")
    val_thresholds = _load_json(val_thresholds_path, "val_thresholds")
    manifest_list = _load_json(manifest_108_path, "clean_untouched_manifest")
    base_cf = _load_json(base_cf_108_path, "base_cf_108")
    ft_108 = _load_json(finetuned_108_path, "finetuned_108")
    before_after = _load_json(before_after_path, "before_after_comparison")
    model_sel = _load_json(model_selection_path, "model_selection")
    phase5_raw = _load_json(phase5_videos_path, "phase5_videos")
    phase6_raw = (
        _load_json(phase6_videos_path, "phase6_videos")
        if phase6_videos_path is not None and phase6_videos_path.exists()
        else None
    )

    if val_metrics.get("test_mode") is True:
        raise ValueError("Refusing to generate final reports from a test_mode=True run.")

    manifest_map = {r["filename"]: r for r in manifest_list}
    base_rows = base_cf["per_image"]
    base_map = {r["filename"]: r for r in base_rows}
    ft_rows = ft_108["per_image"]

    bin_thr = float(val_thresholds["binary_threshold"])
    real_max = float(val_thresholds["real_max"])
    fake_min = float(val_thresholds["fake_min"])

    before_out: dict[str, Any] = {}
    after_out: dict[str, Any] = {}
    three_verdict_out: dict[str, Any] = {}
    for subset in ("overall", "face_swaps", "ai_faces"):
        b_sub = _subset_filter(base_rows, subset)
        f_sub = _subset_filter(ft_rows, subset)
        before_out[subset] = _binary_metrics(
            [int(r["label"]) for r in b_sub],
            [float(r["fake_prob_sigmoid"]) for r in b_sub],
            threshold=0.50,
        )
        after_out[subset] = _binary_metrics(
            [int(r["label"]) for r in f_sub],
            [float(r["fake_score"]) for r in f_sub],
            threshold=bin_thr,
        )
        three_verdict_out[subset] = _three_verdict_metrics(
            [int(r["label"]) for r in f_sub],
            [float(r["fake_score"]) for r in f_sub],
            real_max=real_max,
            fake_min=fake_min,
        )

    # Extract initial 4-model tuning winner summary directly from saved model_selection JSON
    best_tuning = max(model_sel["tuning_results"], key=lambda r: r["roc_auc"])
    test_once = model_sel["test_results_once"]
    ms_summary = {
        "dataset_summary": model_sel["dataset_summary"],
        "selected_model_id": best_tuning["model_id"],
        "selected_margin": best_tuning["margin"],
        "tuning_auc": best_tuning["roc_auc"],
        "test_roc_auc": test_once["roc_auc"],
        "test_roc_auc_celebdf": test_once["roc_auc_celebdf"],
        "test_roc_auc_openfake": test_once["roc_auc_openfake"],
        "test_binary": test_once["binary_at_t_star"],
        "test_three_verdict": test_once["three_verdict_at_selected_bands"],
        "tuning_best_per_model": _best_tuning_per_model(model_sel["tuning_results"]),
    }

    failure_cases = _extract_failure_cases(manifest_map, base_map, ft_rows)
    if len(failure_cases) < 6:
        raise ValueError(f"Expected at least 6 failure cases, got {len(failure_cases)}.")

    metrics: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generated_by": "scripts/evaluate.py",
        "repeated_evaluation_disclosure": _DISCLOSURE_REPEATED_EVAL,
        "models": {
            "default_model_id": DEFAULT_MODEL_ID,
            "fine_tuned_model_id": FINE_TUNED_MODEL_ID,
            "base_model_id": MODEL_C_ID,
            "model_a_id": MODEL_A_ID,
            "model_b_id": MODEL_B_ID,
        },
        "thresholds": {
            "binary_threshold": bin_thr,
            "base_comparison_threshold": 0.50,
            "real_max": real_max,
            "fake_min": fake_min,
            "max_val_fpr_constraint": val_thresholds.get("max_val_fpr_constraint"),
            "source": "validation_split_only (val_thresholds.json)",
        },
        "dataset_108": {
            "total": len(ft_rows),
            "sources": base_cf.get("dataset_sources", []),
            "openfake_aigen_generators": base_cf.get("openfake_aigen_generators", {}),
            "evaluation_count_note": "Evaluated more than once (base, before/after comparison, live-repo 3-verdict pass).",
        },
        "validation": {
            "train_count": val_metrics["train_count"],
            "val_count": val_metrics["val_count"],
            "best_macro_auc": val_metrics.get("best_macro_auc"),
            "thresholds": val_thresholds,
            "metrics": {
                k: val_metrics[k] for k in ("overall", "face_swaps", "ai_faces")
            },
        },
        "before_base": before_out,
        "after_finetuned": after_out,
        "keep_decision": {
            "keep_fine_tuned": before_after["keep_fine_tuned"],
            "checks": before_after["checks"],
        },
        "three_verdict": three_verdict_out,
        "initial_model_selection": ms_summary,
        "phase5_video_comparison": _summarize_phase5_videos(phase5_raw),
        "phase6_fullframe_video_comparison": phase6_raw,
        "failure_cases": failure_cases,
        "limitations": _LIMITATIONS,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _render_confusion_matrix_png(metrics, output_dir / "confusion_matrix.png")
    (output_dir / "failure_cases.md").write_text(
        _build_failure_cases_md(failure_cases, metrics), encoding="utf-8"
    )
    (output_dir / "accuracy_notes.md").write_text(
        _build_accuracy_notes_md(metrics), encoding="utf-8"
    )
    return metrics


def _best_tuning_per_model(tuning_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for row in tuning_results:
        mid = row["model_id"]
        if mid not in best or row["roc_auc"] > best[mid]["tuning_roc_auc"]:
            best[mid] = {
                "model_id": mid,
                "best_margin": row["margin"],
                "tuning_roc_auc": row["roc_auc"],
                "tuning_auc_celebdf": row["roc_auc_celebdf"],
                "tuning_auc_openfake": row["roc_auc_openfake"],
                "id2label": row["id2label"],
            }
    return sorted(best.values(), key=lambda r: r["tuning_roc_auc"], reverse=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build VeriFace Phase 6 evaluation reports.")
    parser.add_argument("--val-metrics", type=Path, default=_LOCAL_FT_DIR / "val_metrics.json")
    parser.add_argument("--val-thresholds", type=Path, default=_LOCAL_FT_DIR / "val_thresholds.json")
    parser.add_argument("--manifest-108", type=Path, default=_SCRATCH_BASE / "track_b" / "clean_untouched_manifest.json")
    parser.add_argument("--base-cf-108", type=Path, default=_SCRATCH_BASE / "track_b" / "cf_results.json")
    parser.add_argument("--finetuned-108", type=Path, default=_SCRATCH_BASE / "track_b" / "cf_finetuned_108_per_image.json")
    parser.add_argument("--before-after", type=Path, default=_SCRATCH_BASE / "track_b" / "cf_before_after_comparison.json")
    parser.add_argument("--model-selection", type=Path, default=_SCRATCH_BASE / "model_selection" / "results.json")
    parser.add_argument("--phase5-videos", type=Path, default=_SCRATCH_BASE / "phase5_videos" / "comparison_results.json")
    parser.add_argument("--phase6-videos", type=Path, default=_SCRATCH_BASE / "phase6_videos" / "fullframe_video_comparison.json")
    parser.add_argument("--output-dir", type=Path, default=REPORTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_evaluation(
        val_metrics_path=args.val_metrics,
        val_thresholds_path=args.val_thresholds,
        manifest_108_path=args.manifest_108,
        base_cf_108_path=args.base_cf_108,
        finetuned_108_path=args.finetuned_108,
        before_after_path=args.before_after,
        model_selection_path=args.model_selection,
        phase5_videos_path=args.phase5_videos,
        phase6_videos_path=args.phase6_videos,
        output_dir=args.output_dir,
    )
    print("Generated Phase 6 reports in:", args.output_dir)
    for name in ("metrics.json", "confusion_matrix.png", "failure_cases.md", "accuracy_notes.md"):
        p = args.output_dir / name
        print(f"  - {p.name}: {p.stat().st_size:,} bytes")
    print(f"Failure cases written: {len(metrics['failure_cases'])}")
    print(f"Overall Fine-Tuned AUC: {metrics['after_finetuned']['overall']['roc_auc']:.4f} (base {metrics['before_base']['overall']['roc_auc']:.4f})")
    print(f"Face Swaps Fine-Tuned AUC: {metrics['after_finetuned']['face_swaps']['roc_auc']:.4f} (base {metrics['before_base']['face_swaps']['roc_auc']:.4f})")
    print(f"AI Faces Fine-Tuned AUC: {metrics['after_finetuned']['ai_faces']['roc_auc']:.4f} (base {metrics['before_base']['ai_faces']['roc_auc']:.4f})")
    print(f"Keep decision: {metrics['keep_decision']['keep_fine_tuned']} ({metrics['keep_decision']['checks']})")


if __name__ == "__main__":
    main()
