"""Shared whiteboard state tracking system risk posture (GREEN/YELLOW/RED)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings

SEVERITY_RANK: dict[str, int] = {
    "GREEN": 0,
    "YELLOW": 1,
    "RED": 2,
}


def _default_global_status() -> dict[str, Any]:
    """Return a fresh default GREEN global_status structure."""
    return {
        "status": "GREEN",
        "threat_score": 0.0,
        "trigger_headline": None,
        "top_threat_label": None,
        "updated_at_utc": None,
        "expires_at_utc": None,
    }


def _default_state() -> dict[str, Any]:
    """Return a fresh default whiteboard state dictionary."""
    return {
        "global_status": _default_global_status(),
        "company_signals": {},
    }


def _ensure_utc(dt: datetime | None) -> datetime:
    """Normalize a datetime to UTC or return the current UTC time."""
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_utc(timestamp: str | None) -> datetime | None:
    """Parse an ISO-8601 string into a UTC datetime, returning None if invalid."""
    if not timestamp:
        return None
    try:
        parsed = datetime.fromisoformat(timestamp)
    except (TypeError, ValueError):
        return None
    return _ensure_utc(parsed)


def _is_active_alert(global_status: dict[str, Any], current_utc: datetime) -> bool:
    """Return True if a stored YELLOW or RED alert has not yet expired."""
    stored_status = str(global_status.get("status", "GREEN")).upper()
    if SEVERITY_RANK.get(stored_status, 0) <= 0:
        return False
    expires_dt = _parse_utc(global_status.get("expires_at_utc"))
    if expires_dt is None:
        return False
    return current_utc < expires_dt


class Whiteboard:
    """Atomic JSON-backed shared state between Model 3, Model 1, and Model 2."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path is not None else None

    def _get_path(self) -> Path:
        """Resolve the whiteboard JSON file path."""
        if self._path is not None:
            return self._path
        return Path(settings.WHITEBOARD_PATH)

    def read(self) -> dict[str, Any]:
        """Read and return the whiteboard state, creating defaults if missing."""
        target_path = self._get_path()
        if not target_path.exists():
            state = _default_state()
            self._write_atomic(state)
            return state

        with target_path.open("r", encoding="utf-8") as handle:
            state = json.load(handle)

        if "global_status" not in state or not isinstance(state["global_status"], dict):
            state["global_status"] = _default_global_status()
        if "company_signals" not in state or not isinstance(
            state["company_signals"], dict
        ):
            state["company_signals"] = {}
        return state

    def _write_atomic(self, state: dict[str, Any]) -> None:
        """Atomically persist state via temp file write and os.replace."""
        target_path = self._get_path()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target_path.parent,
                prefix=f".{target_path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                json.dump(state, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target_path)
        except Exception:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

    def update_global_status(
        self,
        status: str,
        threat_score: float,
        trigger_headline: str | None,
        top_threat_label: str | None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Update global risk status while enforcing cooldown and immediate escalation."""
        normalized_status = status.upper()
        if normalized_status not in SEVERITY_RANK:
            raise ValueError(f"Unsupported whiteboard status: {status}")

        current_utc = _ensure_utc(now_utc)
        state = self.read()
        current_global = state["global_status"]
        current_status = str(current_global.get("status", "GREEN")).upper()
        current_rank = SEVERITY_RANK.get(current_status, 0)
        new_rank = SEVERITY_RANK[normalized_status]

        if _is_active_alert(current_global, current_utc) and new_rank < current_rank:
            return current_global

        expires_at_utc: str | None = None
        if new_rank > 0:
            expires_at_utc = (
                current_utc + timedelta(minutes=settings.GUARDIAN_COOLDOWN_MINUTES)
            ).isoformat()

        updated_global = {
            "status": normalized_status,
            "threat_score": round(float(threat_score), 4),
            "trigger_headline": trigger_headline,
            "top_threat_label": top_threat_label,
            "updated_at_utc": current_utc.isoformat(),
            "expires_at_utc": expires_at_utc,
        }
        state["global_status"] = updated_global
        self._write_atomic(state)
        return updated_global

    def get_global_status(self, now_utc: datetime | None = None) -> dict[str, Any]:
        """Return current global_status, auto-resetting expired alerts to GREEN."""
        current_utc = _ensure_utc(now_utc)
        state = self.read()
        current_global = state["global_status"]
        current_status = str(current_global.get("status", "GREEN")).upper()

        if SEVERITY_RANK.get(current_status, 0) > 0 and not _is_active_alert(
            current_global, current_utc
        ):
            reset_global = _default_global_status()
            reset_global["updated_at_utc"] = current_utc.isoformat()
            state["global_status"] = reset_global
            self._write_atomic(state)
            return reset_global

        return current_global
