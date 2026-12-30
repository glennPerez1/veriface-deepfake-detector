"""Verdict band mapping and temporal score aggregation."""

from __future__ import annotations

import math
import statistics
from typing import Literal, Sequence

from src.config import (
    FAKE_MIN,
    REAL_MAX,
    TOP_K_FRACTION,
    VERDICT_INCONCLUSIVE,
    VERDICT_MANIPULATED,
    VERDICT_REAL,
)
from src.schemas import Verdict

AggMethod = Literal["mean", "median", "top_k"]


def to_verdict(score: float | None) -> Verdict:
    """Map a fake score in [0, 1] to one of the three VeriFace verdicts.

    Args:
        score: Probability-like fake score from the classifier or aggregator.
            Returns 'Inconclusive' when None or non-finite.
    """
    if score is None or not math.isfinite(score):
        return VERDICT_INCONCLUSIVE  # type: ignore[return-value]
    if score < REAL_MAX:
        return VERDICT_REAL  # type: ignore[return-value]
    if score > FAKE_MIN:
        return VERDICT_MANIPULATED  # type: ignore[return-value]
    return VERDICT_INCONCLUSIVE  # type: ignore[return-value]


def aggregate_scores(
    scores: Sequence[float],
    *,
    method: AggMethod = "top_k",
    top_k_fraction: float = TOP_K_FRACTION,
) -> float:
    """Aggregate frame-level fake scores into a single video score in [0, 1].

    Args:
        scores: Non-empty sequence of finite fake scores.
        method: 'mean', 'median', or 'top_k' (average of highest ceil(N * top_k_fraction) scores).
        top_k_fraction: Fraction in (0, 1] used when method == 'top_k'.
    """
    if not scores:
        raise ValueError("Cannot aggregate an empty sequence of scores.")
    if not (0.0 < top_k_fraction <= 1.0):
        raise ValueError(f"top_k_fraction must be in (0, 1], got {top_k_fraction}.")

    vals = [float(s) for s in scores]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("All scores must be finite numbers.")

    if method == "mean":
        result = sum(vals) / len(vals)
    elif method == "median":
        result = float(statistics.median(vals))
    elif method == "top_k":
        k = max(1, math.ceil(len(vals) * top_k_fraction))
        top_vals = sorted(vals, reverse=True)[:k]
        result = sum(top_vals) / len(top_vals)
    else:
        raise ValueError(f"Unknown aggregation method '{method}'. Expected 'mean', 'median', or 'top_k'.")

    return max(0.0, min(1.0, float(result)))


def compare_aggregations(
    scores: Sequence[float],
    *,
    top_k_fraction: float = TOP_K_FRACTION,
) -> dict[str, float]:
    """Compute mean, median, and top-k aggregated scores for side-by-side comparison."""
    return {
        "mean": aggregate_scores(scores, method="mean", top_k_fraction=top_k_fraction),
        "median": aggregate_scores(scores, method="median", top_k_fraction=top_k_fraction),
        "top_k": aggregate_scores(scores, method="top_k", top_k_fraction=top_k_fraction),
    }
