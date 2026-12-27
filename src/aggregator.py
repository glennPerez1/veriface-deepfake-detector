"""Verdict band mapping and (Phase 5) temporal score aggregation."""

from __future__ import annotations

import math
from typing import Sequence

from src.config import (
    FAKE_MIN,
    REAL_MAX,
    VERDICT_INCONCLUSIVE,
    VERDICT_MANIPULATED,
    VERDICT_REAL,
)
from src.schemas import Verdict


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


def aggregate_scores(scores: Sequence[float]) -> float:
    """Aggregate frame-level fake scores into one video score. Implemented in Phase 5."""
    raise NotImplementedError("aggregate_scores() will be implemented in Phase 5.")
