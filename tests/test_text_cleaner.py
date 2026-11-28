"""Unit tests for text cleaning, freshness filtering, and deduplication."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from src.cleaning.text_cleaner import (
    NewsCleaner,
    clean_text,
    is_fresh,
    is_noise,
    normalize_for_dedup,
)


def test_clean_text_strips_html_entities_urls_and_wire_prefixes() -> None:
    """Verify clean_text removes HTML tags, unescapes entities, strips URLs and prefixes."""
    raw = (
        "  <p>Reuters - M&amp;M &amp; L&amp;T rally after "
        "<b>strong</b> earnings</p>\nRead more at https://example.com/story?id=1 "
        "or www.example.com/live  "
    )
    assert clean_text(raw) == "M&M & L&T rally after strong earnings Read more at or"

    assert clean_text("AP - Central bank pauses rate hikes") == "Central bank pauses rate hikes"
    assert clean_text("cnbc - Tech stocks rebound") == "Tech stocks rebound"
    assert clean_text("UPDATE 1-Automaker cuts EV prices") == "Automaker cuts EV prices"
    assert clean_text("BREAKING: Oil surges 4% on supply risk") == "Oil surges 4% on supply risk"
    assert clean_text("Apple beats Q4 earnings expectations") == "Apple beats Q4 earnings expectations"


def test_normalize_for_dedup_lowercases_and_removes_punctuation() -> None:
    """Verify normalize_for_dedup standardizes headlines for matching."""
    headline = "U.S.-China talks: Fed's outlook & market reaction!"
    assert normalize_for_dedup(headline) == "us china talks feds outlook market reaction"


def test_is_fresh_handles_recent_stale_none_and_unparseable_timestamps() -> None:
    """Verify freshness filter keeps recent/missing/invalid timestamps and drops stale ones."""
    now = datetime(2026, 11, 28, 17, 0, 0, tzinfo=timezone.utc)

    fresh_ts = (now - timedelta(minutes=10)).isoformat()
    stale_ts = (now - timedelta(hours=2)).isoformat()
    z_ts = "2026-11-28T16:45:00Z"

    assert is_fresh(fresh_ts, max_age_minutes=30, now_utc=now) is True
    assert is_fresh(z_ts, max_age_minutes=30, now_utc=now) is True
    assert is_fresh(stale_ts, max_age_minutes=30, now_utc=now) is False
    assert is_fresh(None, max_age_minutes=30, now_utc=now) is True
    assert is_fresh("not-a-valid-timestamp", max_age_minutes=30, now_utc=now) is True


def test_news_cleaner_exact_and_near_duplicate_detection(monkeypatch) -> None:
    """Verify exact and near-duplicate headline detection across sources."""
    monkeypatch.setattr(settings, "DEDUP_SIMILARITY_THRESHOLD", 0.75)

    cleaner = NewsCleaner()
    assert cleaner.is_duplicate("Global stocks rally as inflation cools faster than expected") is False
    assert cleaner.is_duplicate("Reuters - Global stocks rally as inflation cools faster than expected!") is True
    assert cleaner.is_duplicate("Global stocks rally after inflation cools faster than expected") is True
    assert cleaner.is_duplicate("Oil prices decline on higher US inventory report") is False


def test_clean_batch_stats_and_combined_text(monkeypatch) -> None:
    """Verify clean_batch filters stale/empty/duplicate items and builds combined text."""
    monkeypatch.setattr(settings, "MAX_NEWS_AGE_MINUTES", 30)
    monkeypatch.setattr(settings, "DEDUP_SIMILARITY_THRESHOLD", 0.75)

    now = datetime.now(timezone.utc)
    fresh_iso = (now - timedelta(minutes=5)).isoformat()
    stale_iso = (now - timedelta(hours=2)).isoformat()

    raw_items = [
        {
            "source": "cnbc_world",
            "title": "CNBC - Markets climb on earnings",
            "summary": "<p>Technology shares led gains &amp; lifted indices.</p>",
            "link": "https://example.com/1",
            "published_utc": fresh_iso,
            "fetched_at_utc": now.isoformat(),
        },
        {
            "source": "bbc_world",
            "title": "Markets climb on strong earnings",
            "summary": "Duplicate event from another outlet.",
            "link": "https://example.com/2",
            "published_utc": fresh_iso,
            "fetched_at_utc": now.isoformat(),
        },
        {
            "source": "et_markets",
            "title": "Old macro headline",
            "summary": "This should be dropped when ignore_age is False.",
            "link": "https://example.com/3",
            "published_utc": stale_iso,
            "fetched_at_utc": now.isoformat(),
        },
        {
            "source": "yahoo_finance",
            "title": "   https://example.com/only-url   ",
            "summary": "Empty title after cleaning.",
            "link": "https://example.com/4",
            "published_utc": None,
            "fetched_at_utc": now.isoformat(),
        },
        {
            "source": "yahoo_finance",
            "title": "Gold hits record high",
            "summary": "Gold hits record high",
            "link": "https://example.com/5",
            "published_utc": None,
            "fetched_at_utc": now.isoformat(),
        },
    ]

    cleaner = NewsCleaner()
    cleaned, stats = cleaner.clean_batch(raw_items, ignore_age=False)

    assert stats == {
        "total_raw": 5,
        "kept": 2,
        "dropped_stale": 1,
        "dropped_noise": 0,
        "dropped_duplicate": 1,
        "dropped_empty": 1,
    }
    assert len(cleaned) == 2
    assert set(cleaned[0].keys()) == {
        "source",
        "title",
        "summary",
        "text",
        "link",
        "published_utc",
        "fetched_at_utc",
    }
    assert cleaned[0]["title"] == "Markets climb on earnings"
    assert cleaned[0]["text"] == (
        "Markets climb on earnings. Technology shares led gains & lifted indices."
    )
    assert cleaned[1]["text"] == "Gold hits record high"

    # Verify ignore_age=True retains older items when seen in a fresh cleaner.
    age_ignored_cleaner = NewsCleaner()
    cleaned_ignored, ignored_stats = age_ignored_cleaner.clean_batch(
        raw_items, ignore_age=True
    )
    assert ignored_stats["dropped_stale"] == 0
    assert ignored_stats["kept"] == 3
    assert any(item["title"] == "Old macro headline" for item in cleaned_ignored)


def test_is_noise_matches_title_and_url_patterns() -> None:
    """Verify is_noise matches configured title and URL substrings case-insensitively."""
    assert (
        is_noise(
            "HDFC Bank Share Price Highlights: HDFC Bank Stock Price History",
            "https://example.com/markets/hdfc-bank",
        )
        is True
    )
    assert (
        is_noise(
            "Company Market Update",
            "https://economictimes.indiatimes.com/markets/stocks/stock-liveblog/ril.cms",
        )
        is True
    )
    assert (
        is_noise(
            "TCS Share Price Today",
            "https://EXAMPLE.COM/STOCK-LIVEBLOG/tcs.cms",
        )
        is True
    )
    assert (
        is_noise(
            "Central bank signals steady policy path",
            "https://example.com/news/central-bank-policy",
        )
        is False
    )


def test_clean_batch_drops_noise_and_counts_dropped_noise() -> None:
    """Verify noise items are dropped and tallied under dropped_noise in batch stats."""
    raw_items = [
        {
            "source": "et_markets",
            "title": "HDFC Bank Share Price Highlights: HDFC Bank Stock Price History",
            "summary": "",
            "link": "https://example.com/markets/hdfc",
            "published_utc": None,
            "fetched_at_utc": None,
        },
        {
            "source": "et_markets",
            "title": "Reliance Industries Market Tracker",
            "summary": "",
            "link": "https://economictimes.indiatimes.com/markets/stocks/stock-liveblog/ril.cms",
            "published_utc": None,
            "fetched_at_utc": None,
        },
        {
            "source": "cnbc_world",
            "title": "Oil prices decline on higher inventory build",
            "summary": "Crude futures slipped after weekly supply data.",
            "link": "https://www.cnbc.com/oil-prices-decline.html",
            "published_utc": None,
            "fetched_at_utc": None,
        },
    ]

    cleaner = NewsCleaner()
    cleaned, stats = cleaner.clean_batch(raw_items, ignore_age=True)

    assert stats == {
        "total_raw": 3,
        "kept": 1,
        "dropped_stale": 0,
        "dropped_noise": 2,
        "dropped_duplicate": 0,
        "dropped_empty": 0,
    }
    assert len(cleaned) == 1
    assert cleaned[0]["title"] == "Oil prices decline on higher inventory build"


def test_clean_item_avoids_double_punctuation_when_joining_summary() -> None:
    """Verify titles ending with '.', '?', or '!' join cleanly with a single space."""
    cases = [
        (
            "Spain Votes: Will Sanchez's big gamble pay off?",
            "Voters head to the polls on Sunday.",
            "Spain Votes: Will Sanchez's big gamble pay off? Voters head to the polls on Sunday.",
        ),
        (
            "Tech hiring slows across the U.S.",
            "New payroll data points to cooler demand.",
            "Tech hiring slows across the U.S. New payroll data points to cooler demand.",
        ),
        (
            "Circuit breaker halts trading!",
            "Volatile futures triggered an automatic pause.",
            "Circuit breaker halts trading! Volatile futures triggered an automatic pause.",
        ),
    ]

    cleaner = NewsCleaner()
    for idx, (title, summary, expected_text) in enumerate(cases):
        cleaned = cleaner.clean_item(
            {
                "source": "cnbc_world",
                "title": title,
                "summary": summary,
                "link": f"https://example.com/article/{idx}",
                "published_utc": None,
                "fetched_at_utc": None,
            },
            ignore_age=True,
        )
        assert cleaned is not None
        assert cleaned["text"] == expected_text
        assert ".." not in cleaned["text"]
        assert "?." not in cleaned["text"]
        assert "!." not in cleaned["text"]
