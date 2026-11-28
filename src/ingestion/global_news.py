"""Global macro and market news ingestion (RSS / Yahoo News) for Model 3."""

from __future__ import annotations

import calendar
import json
import logging
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import feedparser
import requests

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings

logger = logging.getLogger(__name__)

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
}

RAW_OUTPUT_FILENAME = "global_news_raw.jsonl"


def _format_published_utc(published_parsed: time.struct_time | None) -> str | None:
    """Convert feedparser's UTC struct_time into an ISO-8601 UTC string."""
    if not published_parsed:
        return None
    try:
        timestamp = calendar.timegm(published_parsed)
        return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError):
        return None


def _extract_entry(
    source: str, entry: Any, fetched_at_utc: str
) -> dict[str, str | None]:
    """Extract raw news fields from a single feedparser entry."""
    return {
        "source": source,
        "title": entry.get("title") or "",
        "summary": entry.get("summary") or "",
        "link": entry.get("link") or "",
        "published_utc": _format_published_utc(entry.get("published_parsed")),
        "fetched_at_utc": fetched_at_utc,
    }


def _fetch_single_feed(source: str, url: str) -> list[dict[str, str | None]]:
    """Fetch and parse a single RSS feed URL, returning raw entry dicts."""
    try:
        response = requests.get(
            url,
            headers=DEFAULT_HEADERS,
            timeout=settings.REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.Timeout as exc:
        logger.error("Timeout fetching feed '%s' (%s): %s", source, url, exc)
        return []
    except requests.HTTPError as exc:
        logger.error("HTTP error fetching feed '%s' (%s): %s", source, url, exc)
        return []
    except requests.RequestException as exc:
        logger.error("Request error fetching feed '%s' (%s): %s", source, url, exc)
        return []

    raw_payload = (
        response.content
        if getattr(response, "content", None) is not None
        else response.text
    )

    try:
        parsed = feedparser.parse(raw_payload)
    except Exception as exc:
        logger.error("Failed to parse feed '%s' (%s): %s", source, url, exc)
        return []

    entries = parsed.get("entries", [])
    if parsed.get("bozo"):
        bozo_exc = parsed.get("bozo_exception")
        if not entries:
            logger.error("Malformed feed '%s' (%s): %s", source, url, bozo_exc)
            return []
        logger.warning(
            "Feed '%s' (%s) parsed with bozo warning (%s); extracting %d entries.",
            source,
            url,
            bozo_exc,
            len(entries),
        )

    fetched_at_utc = datetime.now(timezone.utc).isoformat()
    return [_extract_entry(source, entry, fetched_at_utc) for entry in entries]


def fetch_all_feeds() -> list[dict]:
    """Fetch all configured global news RSS feeds and return extracted items."""
    all_items: list[dict] = []
    for source, url in settings.GLOBAL_NEWS_FEEDS.items():
        all_items.extend(_fetch_single_feed(source, url))
    return all_items


def save_raw_items(items: list[dict]) -> Path:
    """Append raw fetched news items as JSON lines to global_news_raw.jsonl."""
    raw_dir = Path(settings.RAW_DATA_DIR)
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path = raw_dir / RAW_OUTPUT_FILENAME

    with output_path.open("a", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    return output_path


def run_poller() -> None:
    """Poll global news feeds every POLL_INTERVAL_SECONDS until interrupted."""
    logger.info(
        "Starting global news poller (interval=%ss).",
        settings.POLL_INTERVAL_SECONDS,
    )
    try:
        while True:
            items = fetch_all_feeds()
            output_path = save_raw_items(items)
            logger.info("Saved %d items to %s.", len(items), output_path)
            time.sleep(settings.POLL_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        logger.info("Global news poller stopped cleanly.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    fetched_items = fetch_all_feeds()
    saved_path = save_raw_items(fetched_items)

    counts = Counter(item["source"] for item in fetched_items)
    print(f"Fetched {len(fetched_items)} total items -> {saved_path}")
    for feed_name in settings.GLOBAL_NEWS_FEEDS:
        print(f"  - {feed_name}: {counts.get(feed_name, 0)}")

    print("\nSample entries:")
    if not fetched_items:
        print("  (none)")
    else:
        for idx, sample in enumerate(fetched_items[:2], start=1):
            print(f"--- Sample {idx} ---")
            print(json.dumps(sample, indent=2, ensure_ascii=True))
