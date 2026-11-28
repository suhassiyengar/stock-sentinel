"""Deduplication, freshness filtering, and text normalization for ingested news."""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import deque
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings

RAW_INPUT_FILENAME = "global_news_raw.jsonl"
CLEANED_OUTPUT_FILENAME = "global_news_cleaned.jsonl"
DEFAULT_CACHE_SIZE = 500

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"\b(?:http\S+|www\S+)", flags=re.IGNORECASE)
_WIRE_PREFIX_RE = re.compile(
    r"^(?:"
    r"\(?(?:reuters|ap|associated\s+press|cnbc|bloomberg|wsj|bbc|afp|pti|ani|et\s+markets)\)?"
    r"\s*[-–—:]\s*"
    r"|update(?:\s+\d+)?\s*[-–—:]\s*"
    r"|(?:breaking(?:\s+news)?|exclusive|corrected|factbox|wrapup(?:\s+\d+)?)\s*[-–—:]\s*"
    r")+",
    flags=re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")
_SEPARATOR_PUNCT_RE = re.compile(r"[-–—/]+")
_NON_WORD_RE = re.compile(r"[^\w\s]|_")


def clean_text(text: str) -> str:
    """Normalize raw news text by removing HTML, URLs, wire prefixes, and extra whitespace."""
    if not text:
        return ""

    cleaned = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    cleaned = _WIRE_PREFIX_RE.sub("", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_for_dedup(text: str) -> str:
    """Lowercase text, strip punctuation, and collapse whitespace for deduplication."""
    if not text:
        return ""

    normalized = text.lower()
    normalized = _SEPARATOR_PUNCT_RE.sub(" ", normalized)
    normalized = _NON_WORD_RE.sub("", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def is_fresh(
    published_utc: str | None,
    max_age_minutes: int,
    now_utc: datetime | None = None,
) -> bool:
    """Return True if published_utc is within max_age_minutes (or missing/unparseable)."""
    if not published_utc:
        return True

    try:
        published_dt = datetime.fromisoformat(published_utc)
    except (TypeError, ValueError):
        return True

    if published_dt.tzinfo is None:
        published_dt = published_dt.replace(tzinfo=timezone.utc)
    else:
        published_dt = published_dt.astimezone(timezone.utc)

    if now_utc is None:
        reference_dt = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        reference_dt = now_utc.replace(tzinfo=timezone.utc)
    else:
        reference_dt = now_utc.astimezone(timezone.utc)

    return (reference_dt - published_dt) <= timedelta(minutes=max_age_minutes)


def is_noise(title: str, link: str) -> bool:
    """Return True if title or link matches any configured noise pattern."""
    title_lower = (title or "").lower()
    link_lower = (link or "").lower()

    return any(
        pattern.lower() in title_lower
        for pattern in settings.NOISE_TITLE_PATTERNS
    ) or any(
        pattern.lower() in link_lower
        for pattern in settings.NOISE_URL_PATTERNS
    )


class NewsCleaner:
    """Cleans, freshness-filters, and deduplicates raw news records."""

    def __init__(
        self,
        max_cache_size: int = DEFAULT_CACHE_SIZE,
        max_age_minutes: int | None = None,
        similarity_threshold: float | None = None,
    ) -> None:
        self._seen_titles: deque[str] = deque(maxlen=max_cache_size)
        self._max_age_minutes = max_age_minutes
        self._similarity_threshold = similarity_threshold

    def is_duplicate(self, title: str) -> bool:
        """Check whether title matches or closely resembles a previously seen headline."""
        normalized = normalize_for_dedup(title)
        if not normalized:
            return False

        if normalized in self._seen_titles:
            return True

        threshold = (
            self._similarity_threshold
            if self._similarity_threshold is not None
            else settings.DEDUP_SIMILARITY_THRESHOLD
        )
        for seen_title in self._seen_titles:
            if SequenceMatcher(None, normalized, seen_title).ratio() >= threshold:
                return True

        self._seen_titles.append(normalized)
        return False

    def _clean_item_with_reason(
        self, raw_item: dict, ignore_age: bool = False
    ) -> tuple[dict | None, str | None]:
        """Clean a single raw item and return (cleaned_item, drop_reason)."""
        max_age = (
            self._max_age_minutes
            if self._max_age_minutes is not None
            else settings.MAX_NEWS_AGE_MINUTES
        )
        if not ignore_age and not is_fresh(raw_item.get("published_utc"), max_age):
            return None, "stale"

        clean_title = clean_text(raw_item.get("title") or "")
        clean_summary = clean_text(raw_item.get("summary") or "")
        if not clean_title:
            return None, "empty"

        link = (raw_item.get("link") or "").strip()
        if is_noise(clean_title, link):
            return None, "noise"

        if self.is_duplicate(clean_title):
            return None, "duplicate"

        if clean_summary and clean_summary.lower() not in clean_title.lower():
            separator = " " if clean_title.endswith((".", "?", "!")) else ". "
            combined_text = f"{clean_title}{separator}{clean_summary}"
        else:
            combined_text = clean_title

        cleaned_item = {
            "source": raw_item.get("source") or "",
            "title": clean_title,
            "summary": clean_summary,
            "text": combined_text,
            "link": link,
            "published_utc": raw_item.get("published_utc"),
            "fetched_at_utc": raw_item.get("fetched_at_utc"),
        }
        return cleaned_item, None

    def clean_item(self, raw_item: dict, ignore_age: bool = False) -> dict | None:
        """Clean, freshness-check, and deduplicate a single raw news record."""
        cleaned_item, _ = self._clean_item_with_reason(raw_item, ignore_age=ignore_age)
        return cleaned_item

    def clean_batch(
        self, raw_items: list[dict], ignore_age: bool = False
    ) -> tuple[list[dict], dict[str, int]]:
        """Clean a batch of raw items and return (cleaned_items, stats)."""
        cleaned_items: list[dict] = []
        stats: dict[str, int] = {
            "total_raw": len(raw_items),
            "kept": 0,
            "dropped_stale": 0,
            "dropped_noise": 0,
            "dropped_duplicate": 0,
            "dropped_empty": 0,
        }

        for raw_item in raw_items:
            cleaned_item, reason = self._clean_item_with_reason(
                raw_item, ignore_age=ignore_age
            )
            if reason is None and cleaned_item is not None:
                cleaned_items.append(cleaned_item)
                stats["kept"] += 1
            elif reason == "stale":
                stats["dropped_stale"] += 1
            elif reason == "noise":
                stats["dropped_noise"] += 1
            elif reason == "duplicate":
                stats["dropped_duplicate"] += 1
            elif reason == "empty":
                stats["dropped_empty"] += 1

        return cleaned_items, stats


def _load_raw_jsonl(raw_path: Path) -> list[dict]:
    """Read raw news records from a JSONL file."""
    items: list[dict] = []
    with raw_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                items.append(json.loads(stripped))
    return items


def _write_cleaned_jsonl(cleaned_path: Path, items: list[dict]) -> None:
    """Write cleaned news records to a JSONL file in overwrite mode."""
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    with cleaned_path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Clean, freshness-filter, and deduplicate raw global news."
    )
    parser.add_argument(
        "--ignore-age",
        action="store_true",
        help="Skip the 30-minute freshness filter when testing on older saved files.",
    )
    args = parser.parse_args()

    raw_file = Path(settings.RAW_DATA_DIR) / RAW_INPUT_FILENAME
    cleaned_file = Path(settings.CLEANED_DATA_DIR) / CLEANED_OUTPUT_FILENAME

    if not raw_file.exists():
        print(f"Raw input file not found: {raw_file}")
        sys.exit(1)

    raw_records = _load_raw_jsonl(raw_file)
    cleaner = NewsCleaner()
    cleaned_records, batch_stats = cleaner.clean_batch(
        raw_records, ignore_age=args.ignore_age
    )
    _write_cleaned_jsonl(cleaned_file, cleaned_records)

    print(f"Cleaned output written to: {cleaned_file}")
    print("Stats summary:")
    for key, value in batch_stats.items():
        print(f"  - {key}: {value}")

    print("\nSample cleaned items:")
    if not cleaned_records:
        print("  (none)")
    else:
        for idx, sample in enumerate(cleaned_records[:2], start=1):
            print(f"--- Sample {idx} ---")
            print(json.dumps(sample, indent=2, ensure_ascii=True))
