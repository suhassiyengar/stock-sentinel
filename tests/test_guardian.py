"""Unit tests for Model 3 (Silent Guardian) using an injected mock classifier."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from src.models.guardian import SilentGuardian


def _build_mock_classifier(
    score_lookup: dict[str, dict[str, float]],
    preserve_unsorted: bool = False,
):
    """Build a deterministic zero-shot mock classifier matching HF pipeline signature."""

    def mock_classifier(
        text: str,
        candidate_labels: list[str],
        multi_label: bool = False,
    ) -> dict[str, Any]:
        expected_labels = settings.GUARDIAN_THREAT_LABELS + settings.GUARDIAN_SAFE_LABELS
        assert candidate_labels == expected_labels
        assert multi_label is False

        scores_by_label = score_lookup[text]
        pairs = [(label, scores_by_label[label]) for label in candidate_labels]
        if not preserve_unsorted:
            pairs.sort(key=lambda pair: pair[1], reverse=True)

        return {
            "sequence": text,
            "labels": [label for label, _ in pairs],
            "scores": [score for _, score in pairs],
        }

    return mock_classifier


def _make_scores(
    military: float = 0.02,
    central_bank: float = 0.02,
    crash: float = 0.02,
    macro_shock: float = 0.02,
    routine_market: float = 0.40,
    listicle: float = 0.30,
    political_world: float = 0.22,
) -> dict[str, float]:
    """Create a complete label-to-score map matching configured Guardian labels."""
    return {
        settings.GUARDIAN_THREAT_LABELS[0]: military,
        settings.GUARDIAN_THREAT_LABELS[1]: central_bank,
        settings.GUARDIAN_THREAT_LABELS[2]: crash,
        settings.GUARDIAN_THREAT_LABELS[3]: macro_shock,
        settings.GUARDIAN_SAFE_LABELS[0]: routine_market,
        settings.GUARDIAN_SAFE_LABELS[1]: listicle,
        settings.GUARDIAN_SAFE_LABELS[2]: political_world,
    }


def test_score_headline_sums_threats_and_maps_thresholds() -> None:
    """Verify threat probability summation, 1.0 cap, and GREEN/YELLOW/RED mapping."""
    lookup = {
        "Top 5 stocks that crashed 20% this year and could rebound": _make_scores(
            military=0.02,
            central_bank=0.03,
            crash=0.14,
            macro_shock=0.06,
            routine_market=0.15,
            listicle=0.55,
            political_world=0.05,
        ),
        "Boundary yellow headline on inflation surprise": _make_scores(
            military=0.05,
            central_bank=0.10,
            crash=0.05,
            macro_shock=0.30,
            routine_market=0.35,
            listicle=0.05,
            political_world=0.10,
        ),
        "High yellow warning split across macro and banking risk": _make_scores(
            military=0.10,
            central_bank=0.22344,
            crash=0.15,
            macro_shock=0.32,
            routine_market=0.10,
            listicle=0.05,
            political_world=0.05656,
        ),
        "Boundary red alert split across banking and crash": _make_scores(
            military=0.20,
            central_bank=0.35,
            crash=0.15,
            macro_shock=0.10,
            routine_market=0.10,
            listicle=0.05,
            political_world=0.05,
        ),
        "Capped red alert exceeding 1.0 raw sum": _make_scores(
            military=0.40,
            central_bank=0.30,
            crash=0.25,
            macro_shock=0.10,
            routine_market=0.0,
            listicle=0.0,
            political_world=0.0,
        ),
    }

    guardian = SilentGuardian(classifier=_build_mock_classifier(lookup))

    green = guardian.score_headline(
        "Top 5 stocks that crashed 20% this year and could rebound"
    )
    assert green == {
        "status": "GREEN",
        "threat_score": 0.25,
        "top_threat_label": settings.GUARDIAN_THREAT_LABELS[2],
        "top_label": settings.GUARDIAN_SAFE_LABELS[1],
        "top_score": 0.55,
    }

    yellow_boundary = guardian.score_headline(
        "Boundary yellow headline on inflation surprise"
    )
    assert yellow_boundary["status"] == "YELLOW"
    assert yellow_boundary["threat_score"] == 0.5
    assert yellow_boundary["top_threat_label"] == settings.GUARDIAN_THREAT_LABELS[3]
    assert yellow_boundary["top_label"] == settings.GUARDIAN_SAFE_LABELS[0]

    yellow_high = guardian.score_headline(
        "High yellow warning split across macro and banking risk"
    )
    assert yellow_high["status"] == "YELLOW"
    assert yellow_high["threat_score"] == 0.7934
    assert yellow_high["top_threat_label"] == settings.GUARDIAN_THREAT_LABELS[3]
    assert yellow_high["top_score"] == 0.32

    red_boundary = guardian.score_headline(
        "Boundary red alert split across banking and crash"
    )
    assert red_boundary["status"] == "RED"
    assert red_boundary["threat_score"] == 0.8
    assert red_boundary["top_threat_label"] == settings.GUARDIAN_THREAT_LABELS[1]

    red_capped = guardian.score_headline("Capped red alert exceeding 1.0 raw sum")
    assert red_capped["status"] == "RED"
    assert red_capped["threat_score"] == 1.0
    assert red_capped["top_threat_label"] == settings.GUARDIAN_THREAT_LABELS[0]

    empty = guardian.score_headline("   ")
    assert empty["status"] == "GREEN"
    assert empty["threat_score"] == 0.0


def test_score_headline_handles_unsorted_classifier_outputs() -> None:
    """Verify threat sum and top labels are computed correctly even if unsorted."""
    headline = "Emergency central bank swap line activated"
    lookup = {
        headline: _make_scores(
            military=0.05,
            central_bank=0.55,
            crash=0.20,
            macro_shock=0.06,
            routine_market=0.06,
            listicle=0.04,
            political_world=0.04,
        )
    }
    guardian = SilentGuardian(
        classifier=_build_mock_classifier(lookup, preserve_unsorted=True)
    )

    result = guardian.score_headline(headline)
    assert result["status"] == "RED"
    assert result["threat_score"] == 0.86
    assert result["top_threat_label"] == settings.GUARDIAN_THREAT_LABELS[1]
    assert result["top_label"] == settings.GUARDIAN_THREAT_LABELS[1]


def test_evaluate_batch_escalates_overall_status_to_highest_severity() -> None:
    """Verify evaluate_batch escalates RED > YELLOW > GREEN and records trigger."""
    lookup = {
        "Tech stocks edge higher in light trading": _make_scores(
            routine_market=0.72, listicle=0.10, political_world=0.10
        ),
        "Hotter-than-expected CPI jump rattles bond yields": _make_scores(
            military=0.03,
            central_bank=0.15,
            crash=0.08,
            macro_shock=0.42,
            routine_market=0.22,
            listicle=0.05,
            political_world=0.05,
        ),
        "Breaking military attack closes key oil strait": _make_scores(
            military=0.65,
            central_bank=0.05,
            crash=0.12,
            macro_shock=0.11,
            routine_market=0.03,
            listicle=0.02,
            political_world=0.02,
        ),
    }

    guardian = SilentGuardian(classifier=_build_mock_classifier(lookup))

    empty_summary = guardian.evaluate_batch([])
    assert empty_summary == {
        "overall_status": "GREEN",
        "trigger_headline": None,
        "max_threat_score": 0.0,
        "results": [],
    }

    green_summary = guardian.evaluate_batch(
        [{"source": "cnbc_world", "title": "Tech stocks edge higher in light trading"}]
    )
    assert green_summary["overall_status"] == "GREEN"
    assert green_summary["max_threat_score"] == 0.08
    assert green_summary["trigger_headline"] == "Tech stocks edge higher in light trading"

    yellow_summary = guardian.evaluate_batch(
        [
            {"source": "cnbc_world", "title": "Tech stocks edge higher in light trading"},
            {
                "source": "bbc_world",
                "text": "Hotter-than-expected CPI jump rattles bond yields",
            },
        ]
    )
    assert yellow_summary["overall_status"] == "YELLOW"
    assert yellow_summary["max_threat_score"] == 0.68
    assert (
        yellow_summary["trigger_headline"]
        == "Hotter-than-expected CPI jump rattles bond yields"
    )
    assert len(yellow_summary["results"]) == 2

    red_summary = guardian.evaluate_batch(
        [
            {"source": "cnbc_world", "title": "Tech stocks edge higher in light trading"},
            {
                "source": "bbc_world",
                "title": "Hotter-than-expected CPI jump rattles bond yields",
            },
            {
                "source": "cnbc_world",
                "title": "Breaking military attack closes key oil strait",
            },
        ]
    )
    assert red_summary["overall_status"] == "RED"
    assert red_summary["max_threat_score"] == 0.93
    assert (
        red_summary["trigger_headline"]
        == "Breaking military attack closes key oil strait"
    )
    assert [r["status"] for r in red_summary["results"]] == ["GREEN", "YELLOW", "RED"]
