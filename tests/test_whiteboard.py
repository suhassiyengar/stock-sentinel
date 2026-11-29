"""Unit tests for the shared Whiteboard state manager."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from src.state.whiteboard import Whiteboard


def test_atomic_read_and_write_initializes_default_file(tmp_path: Path) -> None:
    """Verify Whiteboard initializes missing files atomically with default schema."""
    wb_path = tmp_path / "nested" / "whiteboard.json"
    wb = Whiteboard(path=wb_path)

    initial = wb.read()
    assert wb_path.exists()
    assert initial == {
        "global_status": {
            "status": "GREEN",
            "threat_score": 0.0,
            "trigger_headline": None,
            "top_threat_label": None,
            "updated_at_utc": None,
            "expires_at_utc": None,
        },
        "company_signals": {},
    }

    now = datetime(2026, 11, 29, 8, 0, 0, tzinfo=timezone.utc)
    updated = wb.update_global_status(
        status="YELLOW",
        threat_score=0.55,
        trigger_headline="CPI inflation surprises to upside",
        top_threat_label=settings.GUARDIAN_THREAT_LABELS[3],
        now_utc=now,
    )

    assert updated["status"] == "YELLOW"
    assert updated["threat_score"] == 0.55
    persisted = json.loads(wb_path.read_text(encoding="utf-8"))
    assert persisted["global_status"] == updated
    assert persisted["company_signals"] == {}
    assert [p.name for p in wb_path.parent.iterdir()] == ["whiteboard.json"]


def test_cooldown_blocks_downgrade_and_refreshes_on_equal_or_higher(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify RED status resists GREEN/YELLOW downgrades until cooldown expires."""
    monkeypatch.setattr(settings, "GUARDIAN_COOLDOWN_MINUTES", 15)
    wb = Whiteboard(path=tmp_path / "whiteboard.json")

    t0 = datetime(2026, 11, 29, 8, 0, 0, tzinfo=timezone.utc)
    initial_red = wb.update_global_status(
        status="RED",
        threat_score=0.92,
        trigger_headline="Breaking military attack hits key strait",
        top_threat_label=settings.GUARDIAN_THREAT_LABELS[0],
        now_utc=t0,
    )
    assert initial_red["expires_at_utc"] == (t0 + timedelta(minutes=15)).isoformat()

    green_attempt = wb.update_global_status(
        status="GREEN",
        threat_score=0.05,
        trigger_headline="Routine market wrap",
        top_threat_label=settings.GUARDIAN_THREAT_LABELS[0],
        now_utc=t0 + timedelta(minutes=5),
    )
    assert green_attempt == initial_red

    yellow_attempt = wb.update_global_status(
        status="YELLOW",
        threat_score=0.61,
        trigger_headline="Oil prices spike 7%",
        top_threat_label=settings.GUARDIAN_THREAT_LABELS[3],
        now_utc=t0 + timedelta(minutes=10),
    )
    assert yellow_attempt == initial_red

    refreshed_red = wb.update_global_status(
        status="RED",
        threat_score=0.96,
        trigger_headline="Exchange trading halted across region",
        top_threat_label=settings.GUARDIAN_THREAT_LABELS[2],
        now_utc=t0 + timedelta(minutes=10),
    )
    assert refreshed_red["status"] == "RED"
    assert refreshed_red["threat_score"] == 0.96
    assert refreshed_red["trigger_headline"] == "Exchange trading halted across region"
    assert (
        refreshed_red["expires_at_utc"]
        == (t0 + timedelta(minutes=25)).isoformat()
    )


def test_immediate_escalation_from_yellow_to_red(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify active YELLOW status immediately escalates when a RED threat arrives."""
    monkeypatch.setattr(settings, "GUARDIAN_COOLDOWN_MINUTES", 15)
    wb = Whiteboard(path=tmp_path / "whiteboard.json")

    t0 = datetime(2026, 11, 29, 8, 0, 0, tzinfo=timezone.utc)
    wb.update_global_status(
        status="YELLOW",
        threat_score=0.58,
        trigger_headline="Unexpected 50bps rate hike announced",
        top_threat_label=settings.GUARDIAN_THREAT_LABELS[3],
        now_utc=t0,
    )

    t1 = t0 + timedelta(minutes=2)
    escalated = wb.update_global_status(
        status="RED",
        threat_score=0.91,
        trigger_headline="Major bank collapses into emergency receivership",
        top_threat_label=settings.GUARDIAN_THREAT_LABELS[1],
        now_utc=t1,
    )
    assert escalated["status"] == "RED"
    assert escalated["threat_score"] == 0.91
    assert (
        escalated["trigger_headline"]
        == "Major bank collapses into emergency receivership"
    )
    assert escalated["expires_at_utc"] == (t1 + timedelta(minutes=15)).isoformat()


def test_auto_expiration_resets_to_green_after_cooldown(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify expired RED/YELLOW alerts automatically reset to GREEN."""
    monkeypatch.setattr(settings, "GUARDIAN_COOLDOWN_MINUTES", 15)
    wb = Whiteboard(path=tmp_path / "whiteboard.json")

    t0 = datetime(2026, 11, 29, 8, 0, 0, tzinfo=timezone.utc)
    wb.update_global_status(
        status="RED",
        threat_score=0.90,
        trigger_headline="Circuit breakers halt trading",
        top_threat_label=settings.GUARDIAN_THREAT_LABELS[2],
        now_utc=t0,
    )

    still_active = wb.get_global_status(now_utc=t0 + timedelta(minutes=14, seconds=59))
    assert still_active["status"] == "RED"

    expired = wb.get_global_status(now_utc=t0 + timedelta(minutes=15, seconds=1))
    assert expired["status"] == "GREEN"
    assert expired["threat_score"] == 0.0
    assert expired["trigger_headline"] is None
    assert expired["top_threat_label"] is None
    assert expired["expires_at_utc"] is None
    assert wb.read()["global_status"]["status"] == "GREEN"
