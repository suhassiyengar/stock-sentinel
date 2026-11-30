"""Company OHLCV, fundamentals, and company-news ingestion for Model 1 (Surveyor)."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import feedparser
import requests
import yfinance as yf

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings

try:
    from src.cleaning.text_cleaner import clean_text
except ImportError:
    def clean_text(text: str) -> str:
        """Fallback whitespace normalizer if text_cleaner is unavailable."""
        return " ".join((text or "").split())

logger = logging.getLogger(__name__)

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
}

FUNDAMENTAL_KEYS: tuple[str, ...] = (
    "longName",
    "sector",
    "industry",
    "marketCap",
    "currentPrice",
    "trailingPE",
    "forwardPE",
    "priceToBook",
    "debtToEquity",
    "returnOnEquity",
    "revenueGrowth",
    "earningsGrowth",
    "profitMargins",
    "beta",
    "fiftyTwoWeekHigh",
    "fiftyTwoWeekLow",
)

NEWS_CSV_FIELDNAMES = ["title", "published", "link", "source"]


def _sanitize_json_value(value: Any) -> Any:
    """Convert non-finite floats or scalar wrappers for strict JSON output."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _extract_source_name(entry: Any) -> str:
    """Extract readable publisher name from a feedparser entry source field."""
    raw_source = entry.get("source")
    if isinstance(raw_source, dict):
        return str(raw_source.get("title") or raw_source.get("href") or "").strip()
    return str(raw_source or "").strip()


def fetch_and_save_ohlcv(
    ticker: str,
    period: str,
    output_dir: Path,
) -> int:
    """Fetch daily OHLCV history via yfinance and write to CSV."""
    ohlcv_path = output_dir / f"{ticker}_ohlcv.csv"
    try:
        history = yf.Ticker(ticker).history(period=period, interval="1d")
        if history is None or history.empty:
            logger.warning("No OHLCV rows returned for %s (period=%s).", ticker, period)
            ohlcv_path.write_text("", encoding="utf-8")
            return 0
        history.to_csv(ohlcv_path)
        return int(len(history))
    except Exception as exc:
        logger.error("Failed to fetch OHLCV for %s: %s", ticker, exc)
        return 0


def fetch_and_save_fundamentals(
    ticker: str,
    output_dir: Path,
) -> tuple[dict[str, Any], int]:
    """Fetch key fundamentals via yfinance.Ticker.info and write to JSON."""
    fundamentals_path = output_dir / f"{ticker}_fundamentals.json"
    info: dict[str, Any] = {}
    try:
        raw_info = yf.Ticker(ticker).info
        if isinstance(raw_info, dict):
            info = raw_info
    except Exception as exc:
        logger.error("Failed to fetch fundamentals for %s: %s", ticker, exc)

    fundamentals = {
        key: _sanitize_json_value(info.get(key)) for key in FUNDAMENTAL_KEYS
    }
    with fundamentals_path.open("w", encoding="utf-8") as handle:
        json.dump(fundamentals, handle, indent=2, ensure_ascii=False, allow_nan=False)

    retrieved_count = sum(1 for value in fundamentals.values() if value is not None)
    return fundamentals, retrieved_count


def fetch_and_save_company_news(
    ticker: str,
    company_name: str,
    news_limit: int,
    output_dir: Path,
) -> int:
    """Fetch Google News RSS headlines for a company and write to CSV."""
    news_path = output_dir / f"{ticker}_news.csv"
    query = quote_plus(f"{company_name} stock NSE")
    rss_url = (
        f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
    )

    rows: list[dict[str, str]] = []
    try:
        response = requests.get(
            rss_url,
            headers=DEFAULT_HEADERS,
            timeout=settings.REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        raw_payload = (
            response.content
            if getattr(response, "content", None) is not None
            else response.text
        )
        parsed = feedparser.parse(raw_payload)
        entries = parsed.get("entries", [])[:news_limit]

        for entry in entries:
            cleaned_title = clean_text(entry.get("title") or "")
            if not cleaned_title:
                continue
            rows.append(
                {
                    "title": cleaned_title,
                    "published": str(
                        entry.get("published") or entry.get("updated") or ""
                    ).strip(),
                    "link": str(entry.get("link") or "").strip(),
                    "source": _extract_source_name(entry),
                }
            )
    except Exception as exc:
        logger.error("Failed to fetch company news for %s (%s): %s", ticker, company_name, exc)

    with news_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=NEWS_CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    return len(rows)


def ingest_companies(
    tickers: list[str],
    period: str,
    news_limit: int,
    output_dir: Path,
) -> list[dict[str, Any]]:
    """Fetch OHLCV, fundamentals, and company news for all requested tickers."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for raw_ticker in tickers:
        ticker = raw_ticker.strip().upper()
        if not ticker:
            continue

        ohlcv_rows = fetch_and_save_ohlcv(ticker, period=period, output_dir=output_dir)
        fundamentals, fundamentals_count = fetch_and_save_fundamentals(
            ticker, output_dir=output_dir
        )

        watchlist_entry = settings.SURVEYOR_WATCHLIST.get(ticker, {})
        company_name = (
            watchlist_entry.get("name")
            or fundamentals.get("longName")
            or ticker.split(".")[0]
        )
        news_rows = fetch_and_save_company_news(
            ticker=ticker,
            company_name=str(company_name),
            news_limit=news_limit,
            output_dir=output_dir,
        )

        summary_rows.append(
            {
                "ticker": ticker,
                "company": str(company_name),
                "ohlcv_rows": ohlcv_rows,
                "fundamentals": f"{fundamentals_count}/{len(FUNDAMENTAL_KEYS)}",
                "news_rows": news_rows,
            }
        )

    return summary_rows


def print_summary_table(
    summary_rows: list[dict[str, Any]], output_dir: Path
) -> None:
    """Print a concise summary table of ingested company datasets."""
    print(f"\nCompany data saved to: {output_dir}\n")
    header = (
        f"{'Ticker':<15} | {'Company':<22} | "
        f"{'OHLCV Rows':>10} | {'Fundamentals':>12} | {'News Rows':>9}"
    )
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        print(
            f"{row['ticker']:<15} | {row['company'][:22]:<22} | "
            f"{row['ohlcv_rows']:>10} | {row['fundamentals']:>12} | "
            f"{row['news_rows']:>9}"
        )


def main() -> None:
    """Parse CLI flags and run Model 1 company data ingestion."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Ingest OHLCV, fundamentals, and company news for Model 1 (Surveyor)."
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Space-separated tickers (defaults to SURVEYOR_WATCHLIST keys).",
    )
    parser.add_argument(
        "--period",
        type=str,
        default="2y",
        help="yfinance OHLCV history period (default: 2y).",
    )
    parser.add_argument(
        "--news-limit",
        type=int,
        default=25,
        help="Maximum company news headlines per ticker (default: 25).",
    )
    args = parser.parse_args()

    if args.news_limit < 0:
        parser.error("--news-limit must be >= 0.")

    target_tickers = (
        args.tickers
        if args.tickers is not None
        else list(settings.SURVEYOR_WATCHLIST.keys())
    )
    output_dir = Path(settings.COMPANY_DATA_DIR)

    summary_rows = ingest_companies(
        tickers=target_tickers,
        period=args.period,
        news_limit=args.news_limit,
        output_dir=output_dir,
    )
    print_summary_table(summary_rows, output_dir=output_dir)


if __name__ == "__main__":
    main()
