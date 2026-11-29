"""Live 15-second runner loop for Model 3 (Silent Guardian)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings
from src.cleaning.text_cleaner import NewsCleaner
from src.ingestion.global_news import fetch_all_feeds
from src.models.guardian import SilentGuardian
from src.state.whiteboard import Whiteboard


def run_cycle(
    cleaner: NewsCleaner,
    guardian: SilentGuardian,
    whiteboard: Whiteboard,
    ignore_age: bool = False,
) -> dict[str, Any]:
    """Execute one fetch-clean-score-whiteboard cycle and log a one-line status."""
    cycle_start = time.perf_counter()

    raw_items = fetch_all_feeds()
    cleaned_items, _ = cleaner.clean_batch(raw_items, ignore_age=ignore_age)

    if cleaned_items:
        summary = guardian.evaluate_batch(cleaned_items)
        top_result = max(
            summary["results"], key=lambda result: float(result["threat_score"])
        )
        current_status = whiteboard.update_global_status(
            status=summary["overall_status"],
            threat_score=summary["max_threat_score"],
            trigger_headline=summary["trigger_headline"],
            top_threat_label=top_result["top_threat_label"] or None,
        )
    else:
        current_status = whiteboard.get_global_status()

    elapsed = time.perf_counter() - cycle_start
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(
        f"[{now_str}] scored={len(cleaned_items)} duration={elapsed:.2f}s "
        f"status={current_status['status']} score={float(current_status['threat_score']):.4f}",
        flush=True,
    )

    return {
        "scored_count": len(cleaned_items),
        "elapsed_seconds": elapsed,
        "global_status": current_status,
    }


def run_loop(once: bool = False, ignore_age: bool = False) -> None:
    """Initialize components once and poll feeds every GUARDIAN_POLL_INTERVAL_SECONDS."""
    cleaner = NewsCleaner()
    guardian = SilentGuardian()
    whiteboard = Whiteboard()

    try:
        while True:
            cycle_result = run_cycle(
                cleaner=cleaner,
                guardian=guardian,
                whiteboard=whiteboard,
                ignore_age=ignore_age,
            )
            if once:
                break
            sleep_seconds = max(
                0.0,
                settings.GUARDIAN_POLL_INTERVAL_SECONDS
                - cycle_result["elapsed_seconds"],
            )
            time.sleep(sleep_seconds)
    except KeyboardInterrupt:
        print("Silent Guardian runner stopped cleanly.", flush=True)


def main() -> None:
    """Parse CLI arguments and launch the live Silent Guardian runner."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Run the live Model 3 (Silent Guardian) global news monitor."
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single fetch/score cycle and exit.",
    )
    parser.add_argument(
        "--ignore-age",
        action="store_true",
        help="Skip the 30-minute freshness filter when cleaning headlines.",
    )
    args = parser.parse_args()

    run_loop(once=args.once, ignore_age=args.ignore_age)


if __name__ == "__main__":
    main()
