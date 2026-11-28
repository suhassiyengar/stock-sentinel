"""Unit tests for global news RSS ingestion."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from src.ingestion.global_news import fetch_all_feeds, save_raw_items

MINIMAL_RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Mock Financial Feed</title>
    <link>https://example.com</link>
    <description>Mock RSS feed for ingestion tests</description>
    <item>
      <title>Global Equities Rally on Cooling Inflation</title>
      <link>https://example.com/news/1</link>
      <description>Major benchmarks gained in early session trading.</description>
      <pubDate>Sat, 28 Nov 2026 12:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Headline Without Summary Or PubDate</title>
      <link>https://example.com/news/2</link>
    </item>
  </channel>
</rss>
"""


def _make_mock_response(content: bytes, status_error: Exception | None = None) -> MagicMock:
    """Create a mock requests.Response object."""
    response = MagicMock()
    response.content = content
    response.text = content.decode("utf-8", errors="replace")
    if status_error is not None:
        response.raise_for_status.side_effect = status_error
    else:
        response.raise_for_status.return_value = None
    return response


def test_fetch_all_feeds_returns_expected_schema(monkeypatch) -> None:
    """Verify fetch_all_feeds parses RSS entries into the expected dictionary schema."""
    monkeypatch.setattr(
        settings,
        "GLOBAL_NEWS_FEEDS",
        {"mock_source": "https://example.com/rss.xml"},
    )
    captured_kwargs: dict = {}

    def fake_get(url: str, **kwargs) -> MagicMock:
        captured_kwargs["url"] = url
        captured_kwargs.update(kwargs)
        return _make_mock_response(MINIMAL_RSS_XML.encode("utf-8"))

    monkeypatch.setattr(requests, "get", fake_get)

    items = fetch_all_feeds()

    assert captured_kwargs["url"] == "https://example.com/rss.xml"
    assert "User-Agent" in captured_kwargs["headers"]
    assert captured_kwargs["timeout"] == settings.REQUEST_TIMEOUT_SECONDS
    assert len(items) == 2

    expected_keys = {
        "source",
        "title",
        "summary",
        "link",
        "published_utc",
        "fetched_at_utc",
    }
    for item in items:
        assert set(item.keys()) == expected_keys
        parsed_fetched = datetime.fromisoformat(item["fetched_at_utc"])
        assert parsed_fetched.tzinfo == timezone.utc

    assert items[0]["source"] == "mock_source"
    assert items[0]["title"] == "Global Equities Rally on Cooling Inflation"
    assert items[0]["summary"] == "Major benchmarks gained in early session trading."
    assert items[0]["link"] == "https://example.com/news/1"
    assert items[0]["published_utc"] == "2026-11-28T12:00:00+00:00"

    assert items[1]["source"] == "mock_source"
    assert items[1]["title"] == "Headline Without Summary Or PubDate"
    assert items[1]["summary"] == ""
    assert items[1]["link"] == "https://example.com/news/2"
    assert items[1]["published_utc"] is None


def test_fetch_all_feeds_handles_failed_and_malformed_feeds(
    monkeypatch, caplog
) -> None:
    """Verify timeouts, HTTP errors, and malformed feeds do not crash polling."""
    monkeypatch.setattr(
        settings,
        "GLOBAL_NEWS_FEEDS",
        {
            "timeout_feed": "https://example.com/timeout.xml",
            "http_error_feed": "https://example.com/500.xml",
            "malformed_feed": "https://example.com/bad.xml",
            "healthy_feed": "https://example.com/ok.xml",
        },
    )

    def fake_get(url: str, **kwargs) -> MagicMock:
        if url.endswith("timeout.xml"):
            raise requests.Timeout("Read timed out")
        if url.endswith("500.xml"):
            return _make_mock_response(
                b"Server Error",
                status_error=requests.HTTPError("500 Server Error"),
            )
        if url.endswith("bad.xml"):
            return _make_mock_response(b"<html><body>not valid xml<<>")
        return _make_mock_response(MINIMAL_RSS_XML.encode("utf-8"))

    monkeypatch.setattr(requests, "get", fake_get)

    with caplog.at_level(logging.ERROR):
        items = fetch_all_feeds()

    assert len(items) == 2
    assert all(item["source"] == "healthy_feed" for item in items)
    error_messages = "\n".join(
        rec.getMessage() for rec in caplog.records if rec.levelno >= logging.ERROR
    )
    assert "timeout_feed" in error_messages
    assert "http_error_feed" in error_messages
    assert "malformed_feed" in error_messages


def test_save_raw_items_creates_dir_and_appends_jsonl(monkeypatch, tmp_path) -> None:
    """Verify save_raw_items creates missing raw directories and appends JSON lines."""
    raw_dir = tmp_path / "nested" / "raw"
    monkeypatch.setattr(settings, "RAW_DATA_DIR", str(raw_dir))

    first_batch = [{"source": "s1", "title": "First"}]
    second_batch = [{"source": "s2", "title": "Second"}]

    out_path = save_raw_items(first_batch)
    save_raw_items(second_batch)

    assert out_path == raw_dir / "global_news_raw.jsonl"
    assert out_path.exists()

    lines = out_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == first_batch + second_batch
