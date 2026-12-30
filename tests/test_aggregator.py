"""Tests for src.aggregator (Phase 5)."""

from __future__ import annotations

import pytest

from src.aggregator import aggregate_scores, compare_aggregations, to_verdict
from src.config import FAKE_MIN, REAL_MAX, VERDICT_INCONCLUSIVE, VERDICT_MANIPULATED, VERDICT_REAL


def test_aggregate_scores_mean_median_top_k() -> None:
    scores = [0.1, 0.2, 0.3, 0.4, 0.9, 1.0]
    assert aggregate_scores(scores, method="mean") == pytest.approx(2.9 / 6.0)
    assert aggregate_scores(scores, method="median") == pytest.approx(0.35)
    # ceil(6 * 0.3) = ceil(1.8) = 2 -> mean(1.0, 0.9) = 0.95
    assert aggregate_scores(scores, method="top_k", top_k_fraction=0.3) == pytest.approx(0.95)


def test_compare_aggregations_returns_all_three() -> None:
    scores = [0.02, 0.03, 0.04, 0.92, 0.98]
    out = compare_aggregations(scores, top_k_fraction=0.3)
    assert set(out.keys()) == {"mean", "median", "top_k"}
    # top_k is most sensitive to brief suspicious bursts
    assert out["top_k"] > out["mean"] > out["median"]
    assert out["median"] == pytest.approx(0.04)


def test_aggregate_scores_validation_errors() -> None:
    with pytest.raises(ValueError):
        aggregate_scores([])
    with pytest.raises(ValueError):
        aggregate_scores([0.5], top_k_fraction=0.0)
    with pytest.raises(ValueError):
        aggregate_scores([0.5], top_k_fraction=1.5)
    with pytest.raises(ValueError):
        aggregate_scores([0.5, float("nan")], method="mean")
    with pytest.raises(ValueError):
        aggregate_scores([0.5], method="unknown")  # type: ignore[arg-type]


def test_to_verdict_matches_config_thresholds() -> None:
    assert to_verdict(REAL_MAX - 0.01) == VERDICT_REAL
    assert to_verdict(REAL_MAX) == VERDICT_INCONCLUSIVE
    assert to_verdict(FAKE_MIN) == VERDICT_INCONCLUSIVE
    assert to_verdict(FAKE_MIN + 0.01) == VERDICT_MANIPULATED
