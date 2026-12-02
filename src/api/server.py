"""FastAPI server exposing Model 1 (Company Surveyor) live sizing and projections."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import sys
import tempfile
import threading
import time as py_time
from contextlib import asynccontextmanager
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings
from config.settings import (
    BULL_CORE_ALLOCATION,
    MAX_SECTOR_WEIGHT,
    MIN_REBALANCE_TURNOVER,
    NEUTRAL_MIN_COMPOSITE_SCORE,
    NEUTRAL_MIN_FUND_SCORE,
    NEUTRAL_SATELLITE_ALLOCATION,
    REBALANCE_DRIFT_BAND,
)
from src.features.company_features import FINANCIAL_SECTOR_TICKERS, _to_clean_float
from src.ingestion.company_data import (
    DEFAULT_HISTORY_START,
    fetch_and_save_company_news,
    fetch_and_save_fundamentals,
    fetch_and_save_ohlcv,
)
from src.models.surveyor import (
    BEAR_REGIME_CAPITAL_CAP,
    MAX_STOCK_WEIGHT,
    CompanySurveyor,
    _compute_annualized_vol_20d,
    _compute_nifty_features,
    _fetch_nifty_raw,
    _load_raw_ohlcv,
    _normalize_date_index,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_HTML_PATH = PROJECT_ROOT / "frontend" / "index.html"
SIGNALS_JSON_PATH = PROJECT_ROOT / settings.CLEANED_DATA_DIR / "surveyor_signals.json"
MIN_SELECTED_STOCKS = 3
OPTIMAL_MAX_STOCK_WEIGHT = 0.40
MIN_HORIZON_DAYS = 5
MAX_HORIZON_DAYS = 60
DEFAULT_HORIZON_DAYS = 20
REFRESH_INTERVAL_SECONDS = 180
CLOSED_MARKET_SLEEP_SECONDS = 60
IST = timezone(timedelta(hours=5, minutes=30))
NSE_OPEN_TIME = time(9, 15)
NSE_CLOSE_TIME = time(15, 30)

AllocationMode = Literal["optimal", "inv_vol_nifty_cap", "equal_weight"]

refresh_lock = asyncio.Lock()
_CACHE_LOCK = threading.Lock()
_STATUS_LOCK = threading.Lock()
_SURVEYOR_INIT_LOCK = threading.Lock()
_FULL_REFRESH_THREAD_LOCK = threading.Lock()
_SCAN_CACHE: dict[str, Any] = {}
_SURVEYOR_SINGLETON: CompanySurveyor | None = None
post_close_synced = False
_REFRESH_STATUS: dict[str, Any] = {
    "updated_at": None,
    "is_refreshing": False,
}


def is_nse_market_open(now_ist: datetime | None = None) -> bool:
    """Return True only during NSE equity market hours (Mon-Fri, 09:15-15:30 IST)."""
    if now_ist is None:
        current = datetime.now(IST)
    elif now_ist.tzinfo is None:
        current = now_ist.replace(tzinfo=IST)
    else:
        current = now_ist.astimezone(IST)
    return (
        current.weekday() < 5
        and NSE_OPEN_TIME <= current.time() <= NSE_CLOSE_TIME
    )


def _set_refreshing(flag: bool) -> None:
    """Update shared refresh-in-progress state safely across threads."""
    with _STATUS_LOCK:
        _REFRESH_STATUS["is_refreshing"] = flag


def _get_surveyor(nifty_features: pd.DataFrame) -> CompanySurveyor:
    """Reuse loaded FinBERT pipeline across refreshes while updating Nifty data."""
    global _SURVEYOR_SINGLETON
    with _SURVEYOR_INIT_LOCK:
        if _SURVEYOR_SINGLETON is None:
            _SURVEYOR_SINGLETON = CompanySurveyor(nifty_features=nifty_features)
        else:
            _SURVEYOR_SINGLETON._nifty_features = nifty_features
            _SURVEYOR_SINGLETON._nifty_bounds = None
        return _SURVEYOR_SINGLETON


def _extract_market_stats(ohlcv_df: pd.DataFrame) -> dict[str, Any]:
    """Compute close, 20d volatility, and cleaned historical close series."""
    empty_stats: dict[str, Any] = {
        "close": None,
        "vol_20d": None,
        "close_series": pd.Series(dtype=float),
    }
    if ohlcv_df is None or ohlcv_df.empty or "Close" not in ohlcv_df.columns:
        return empty_stats

    close_series = pd.to_numeric(ohlcv_df["Close"], errors="coerce").dropna().astype(float)
    if close_series.empty:
        return empty_stats

    return {
        "close": float(close_series.iloc[-1]),
        "vol_20d": _compute_annualized_vol_20d(ohlcv_df),
        "close_series": close_series,
    }


def _probability_weighted_return(
    stats: dict[str, Any],
    tech_score: float,
    horizon_days: int,
) -> float:
    """Compute SVM_RBF probability-weighted forward expected return over horizon_days."""
    close_series = stats.get("close_series")
    if close_series is None or close_series.empty or len(close_series) <= horizon_days:
        return 0.0

    fwd_returns = close_series.pct_change(horizon_days).shift(-horizon_days).dropna()
    if fwd_returns.empty:
        return 0.0

    pos_returns = fwd_returns[fwd_returns > 0.0]
    neg_returns = fwd_returns[fwd_returns <= 0.0]
    mu_up = float(pos_returns.mean()) if not pos_returns.empty else 0.0
    mu_down = float(neg_returns.mean()) if not neg_returns.empty else 0.0
    p = max(0.0, min(1.0, float(tech_score) / 100.0))
    return (p * mu_up) + ((1.0 - p) * mu_down)


def _extract_nifty_regime(nifty_features: pd.DataFrame | None) -> dict[str, Any]:
    """Determine ^NSEI BULL/BEAR status vs 200-SMA from latest Nifty row."""
    if nifty_features is None or nifty_features.empty:
        return {
            "state": "BULL",
            "close": None,
            "sma_200": None,
            "below_sma200": False,
        }

    latest_row = nifty_features.iloc[-1]
    nifty_close = _to_clean_float(latest_row.get("nifty_close"))
    nifty_sma200 = _to_clean_float(latest_row.get("nifty_sma200"))

    below = (
        nifty_close is not None
        and nifty_sma200 is not None
        and nifty_close < nifty_sma200
    )
    return {
        "state": "BEAR" if below else "BULL",
        "close": round(nifty_close, 2) if nifty_close is not None else None,
        "sma_200": round(nifty_sma200, 2) if nifty_sma200 is not None else None,
        "below_sma200": below,
    }


def _load_ohlcv_and_nifty() -> tuple[
    dict[str, pd.DataFrame],
    dict[str, dict[str, Any]],
    pd.DataFrame | None,
]:
    """Load watchlist OHLCV files, compute per-ticker market stats, and fetch ^NSEI once."""
    tickers = list(settings.SURVEYOR_WATCHLIST.keys())
    ohlcv_by_ticker: dict[str, pd.DataFrame] = {}
    market_stats: dict[str, dict[str, Any]] = {}
    min_dates: list[pd.Timestamp] = []
    max_dates: list[pd.Timestamp] = []

    for ticker in tickers:
        df = _load_raw_ohlcv(ticker)
        ohlcv_by_ticker[ticker] = df
        market_stats[ticker] = _extract_market_stats(df)
        if not df.empty:
            norm_dates = _normalize_date_index(df.index)
            min_dates.append(norm_dates.min())
            max_dates.append(norm_dates.max())

    nifty_features: pd.DataFrame | None = None
    if min_dates and max_dates:
        nifty_raw = _fetch_nifty_raw(min(min_dates), max(max_dates))
        nifty_features = _compute_nifty_features(nifty_raw)

    return ohlcv_by_ticker, market_stats, nifty_features


def _fetch_live_inputs_atomically(
    tickers: list[str],
) -> tuple[
    dict[str, pd.DataFrame],
    dict[str, dict[str, Any]],
    pd.DataFrame,
    dict[str, Any],
]:
    """Fetch fresh yfinance prices and Google News RSS for all tickers before committing to disk."""
    company_dir = Path(settings.COMPANY_DATA_DIR)
    company_dir.mkdir(parents=True, exist_ok=True)

    ohlcv_by_ticker: dict[str, pd.DataFrame] = {}
    market_stats: dict[str, dict[str, Any]] = {}
    staged_writes: list[tuple[Path, str]] = []
    min_dates: list[pd.Timestamp] = []
    max_dates: list[pd.Timestamp] = []

    with tempfile.TemporaryDirectory() as tmp_dir_name:
        staging_dir = Path(tmp_dir_name)
        for idx, ticker in enumerate(tickers):
            ohlcv_rows = fetch_and_save_ohlcv(
                ticker, start=DEFAULT_HISTORY_START, output_dir=staging_dir
            )
            staged_ohlcv = staging_dir / f"{ticker}_ohlcv.csv"
            if ohlcv_rows <= 0 or not staged_ohlcv.exists():
                raise RuntimeError(f"Failed to fetch yfinance OHLCV for {ticker}.")

            ohlcv_df = pd.read_csv(staged_ohlcv, index_col=0, parse_dates=True)
            if ohlcv_df.empty:
                raise RuntimeError(f"Empty OHLCV DataFrame returned for {ticker}.")

            ohlcv_by_ticker[ticker] = ohlcv_df
            market_stats[ticker] = _extract_market_stats(ohlcv_df)
            norm_dates = _normalize_date_index(ohlcv_df.index)
            min_dates.append(norm_dates.min())
            max_dates.append(norm_dates.max())
            staged_writes.append(
                (company_dir / f"{ticker}_ohlcv.csv", staged_ohlcv.read_text(encoding="utf-8"))
            )

            watchlist_entry = settings.SURVEYOR_WATCHLIST.get(ticker, {})
            company_name = str(watchlist_entry.get("name") or ticker.split(".")[0])

            dest_fund = company_dir / f"{ticker}_fundamentals.json"
            if not dest_fund.exists() or dest_fund.stat().st_size == 0:
                fetch_and_save_fundamentals(ticker, output_dir=staging_dir)
                staged_fund = staging_dir / f"{ticker}_fundamentals.json"
                if staged_fund.exists():
                    staged_writes.append(
                        (dest_fund, staged_fund.read_text(encoding="utf-8"))
                    )

            if idx > 0:
                py_time.sleep(random.uniform(1.0, 1.6))
            news_rows = fetch_and_save_company_news(
                ticker=ticker,
                company_name=company_name,
                news_limit=25,
                output_dir=staging_dir,
            )
            staged_news = staging_dir / f"{ticker}_news.csv"
            dest_news = company_dir / f"{ticker}_news.csv"
            if staged_news.exists() and (news_rows > 0 or not dest_news.exists()):
                staged_writes.append(
                    (dest_news, staged_news.read_text(encoding="utf-8"))
                )

    if not min_dates or not max_dates:
        raise RuntimeError("No valid watchlist OHLCV dates available.")

    nifty_raw = _fetch_nifty_raw(min(min_dates), max(max_dates))
    nifty_features = _compute_nifty_features(nifty_raw)
    nifty_details = _extract_nifty_regime(nifty_features)

    for dest_path, content in staged_writes:
        dest_path.write_text(content, encoding="utf-8")

    return ohlcv_by_ticker, market_stats, nifty_features, nifty_details


def run_full_refresh() -> dict[str, Any]:
    """Run live price + news ingestion and CompanySurveyor scan, swapping cache atomically."""
    with _FULL_REFRESH_THREAD_LOCK:
        _set_refreshing(True)
        try:
            tickers = list(settings.SURVEYOR_WATCHLIST.keys())
            ohlcv_by_ticker, market_stats, nifty_features, nifty_details = (
                _fetch_live_inputs_atomically(tickers)
            )
            surveyor = _get_surveyor(nifty_features)
            results = [
                surveyor.evaluate_company(
                    ticker,
                    ohlcv_df=ohlcv_by_ticker[ticker],
                    save_features=True,
                )
                for ticker in tickers
            ]
            if len(results) != len(tickers):
                raise RuntimeError("Incomplete surveyor evaluation across watchlist.")

            updated_at = datetime.now(timezone.utc).isoformat()
            SIGNALS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
            SIGNALS_JSON_PATH.write_text(
                json.dumps(results, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            cache_payload = {
                "results": results,
                "market_stats": market_stats,
                "nifty_details": nifty_details,
                "refreshed_at_utc": updated_at,
                "updated_at": updated_at,
            }
            with _CACHE_LOCK:
                _SCAN_CACHE.clear()
                _SCAN_CACHE.update(cache_payload)
            with _STATUS_LOCK:
                _REFRESH_STATUS["updated_at"] = updated_at
            return dict(cache_payload)
        finally:
            _set_refreshing(False)


def _try_load_saved_scan() -> dict[str, Any] | None:
    """Hydrate payload from saved surveyor_signals.json if matching active watchlist."""
    if not SIGNALS_JSON_PATH.exists() or SIGNALS_JSON_PATH.stat().st_size == 0:
        return None
    try:
        saved_results = json.loads(SIGNALS_JSON_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(saved_results, list) or not saved_results:
        return None

    expected_tickers = list(settings.SURVEYOR_WATCHLIST.keys())
    by_ticker = {
        str(row.get("ticker", "")).upper(): row
        for row in saved_results
        if isinstance(row, dict) and row.get("ticker")
    }
    if not set(expected_tickers).issubset(set(by_ticker.keys())):
        return None

    ordered_results = [by_ticker[t] for t in expected_tickers]
    _, market_stats, nifty_features = _load_ohlcv_and_nifty()
    nifty_details = _extract_nifty_regime(nifty_features)
    updated_at = (
        ordered_results[0].get("evaluated_at_utc")
        or datetime.now(timezone.utc).isoformat()
    )

    return {
        "results": ordered_results,
        "market_stats": market_stats,
        "nifty_details": nifty_details,
        "refreshed_at_utc": updated_at,
        "updated_at": updated_at,
    }


def _ensure_cache() -> dict[str, Any]:
    """Return populated scan cache, loading JSON snapshot or running full live refresh."""
    with _CACHE_LOCK:
        if _SCAN_CACHE:
            return dict(_SCAN_CACHE)

    loaded = _try_load_saved_scan()
    if loaded is not None:
        with _CACHE_LOCK:
            if not _SCAN_CACHE:
                _SCAN_CACHE.update(loaded)
            cached = dict(_SCAN_CACHE)
        with _STATUS_LOCK:
            if _REFRESH_STATUS["updated_at"] is None:
                _REFRESH_STATUS["updated_at"] = cached.get("updated_at")
        return cached

    return run_full_refresh()


def _horizon_risk_profile(horizon_days: int) -> str:
    """Classify investment horizon into qualitative risk profile band."""
    if horizon_days <= 15:
        return "Fast / High Risk"
    if horizon_days <= 30:
        return "Balanced"
    return "Steady / Lower Risk"


def _compute_horizon_projection(
    capital: float,
    allocations: list[dict[str, Any]],
    market_stats: dict[str, dict[str, Any]],
    horizon_days: int,
) -> dict[str, float]:
    """Project probability-weighted portfolio value, P&L, and +/-0.5 sigma range."""
    expected_pnl = 0.0
    half_sigma_band = 0.0
    time_scale = math.sqrt(horizon_days / 252.0)

    for item in allocations:
        invested = float(item["invested"])
        if invested <= 0.0:
            continue
        stats = market_stats.get(item["ticker"], {})
        exp_ret = _probability_weighted_return(
            stats=stats,
            tech_score=float(item.get("technical_score", 50.0)),
            horizon_days=horizon_days,
        )
        vol_20d = float(stats.get("vol_20d") or 0.0)

        expected_pnl += invested * exp_ret
        half_sigma_band += 0.5 * invested * vol_20d * time_scale

    expected_value = capital + expected_pnl
    expected_pct = (expected_pnl / capital) * 100.0 if capital > 0.0 else 0.0
    low_value = max(0.0, expected_value - half_sigma_band)
    high_value = max(0.0, expected_value + half_sigma_band)

    return {
        "expected_value": round(expected_value, 2),
        "expected_pnl": round(expected_pnl, 2),
        "expected_pct": round(expected_pct, 2),
        "low_value": round(low_value, 2),
        "high_value": round(high_value, 2),
    }


def _canonical_sector(ticker: str, raw_sector: str | None) -> str:
    """Group Banking, Insurance, and Financial Services under Financials for sector caps."""
    normalized_ticker = ticker.strip().upper()
    clean_sector = str(raw_sector or "").strip()
    lower_sector = clean_sector.lower()
    if (
        normalized_ticker in FINANCIAL_SECTOR_TICKERS
        or "bank" in lower_sector
        or "financial" in lower_sector
        or "insurance" in lower_sector
        or "lending" in lower_sector
    ):
        return "Financials"
    return clean_sector or "Unknown"


def _compute_sector_and_stock_capped_weights(
    raw_weights: dict[str, float],
    sectors_by_ticker: dict[str, str],
    max_stock_weight: float,
    max_sector_weight: float = MAX_SECTOR_WEIGHT,
    sector_caps_by_sector: dict[str, float] | None = None,
) -> dict[str, float]:
    """Normalize positive scores while enforcing per-stock and per-sector caps."""
    positive = {t: float(w) for t, w in raw_weights.items() if w > 0.0}
    total_raw = sum(positive.values())
    if total_raw <= 0.0:
        return {}

    raw_norm = {t: val / total_raw for t, val in positive.items()}
    weights = dict(raw_norm)
    locked_stocks: set[str] = set()
    locked_sectors: set[str] = set()

    for _ in range((len(weights) * 2) + 5):
        changed = False

        for ticker in list(weights.keys()):
            sec = sectors_by_ticker[ticker]
            if ticker in locked_stocks or sec in locked_sectors:
                continue
            sec_cap = (
                sector_caps_by_sector.get(sec, max_sector_weight)
                if sector_caps_by_sector is not None
                else max_sector_weight
            )
            eff_stock_cap = min(max_stock_weight, sec_cap)
            if weights[ticker] > eff_stock_cap + 1e-12:
                weights[ticker] = eff_stock_cap
                locked_stocks.add(ticker)
                changed = True

        sector_members: dict[str, list[str]] = {}
        for ticker in weights:
            sector_members.setdefault(sectors_by_ticker[ticker], []).append(ticker)

        for sec, members in sector_members.items():
            if sec in locked_sectors:
                continue
            sec_cap = (
                sector_caps_by_sector.get(sec, max_sector_weight)
                if sector_caps_by_sector is not None
                else max_sector_weight
            )
            sec_total = sum(weights[t] for t in members)
            if sec_total > sec_cap + 1e-12:
                fixed_sum = sum(weights[t] for t in members if t in locked_stocks)
                unlocked_members = [t for t in members if t not in locked_stocks]
                unlocked_sum = sum(weights[t] for t in unlocked_members)
                if unlocked_members and unlocked_sum > 0.0 and fixed_sum <= sec_cap + 1e-12:
                    target_unlocked = max(0.0, sec_cap - fixed_sum)
                    scale = target_unlocked / unlocked_sum
                    for t in unlocked_members:
                        weights[t] *= scale
                elif sec_total > 0.0:
                    scale = sec_cap / sec_total
                    for t in members:
                        weights[t] *= scale
                locked_sectors.add(sec)
                changed = True

        if not changed:
            break

        locked_total = sum(
            weights[t]
            for t in weights
            if t in locked_stocks or sectors_by_ticker[t] in locked_sectors
        )
        free_tickers = [
            t
            for t in weights
            if t not in locked_stocks and sectors_by_ticker[t] not in locked_sectors
        ]
        if not free_tickers:
            break

        remaining_budget = max(0.0, 1.0 - locked_total)
        free_raw_sum = sum(raw_norm[t] for t in free_tickers)
        if free_raw_sum <= 0.0:
            for t in free_tickers:
                weights[t] = 0.0
            break
        for t in free_tickers:
            weights[t] = (raw_norm[t] / free_raw_sum) * remaining_budget

    return weights


def _effective_sector_ceiling(
    deployable_capital: float,
    pool: list[dict[str, Any]],
) -> float:
    """Enforce 35% sector cap above Rs 10,000 and allow at least 1 share below it."""
    base_cap = MAX_SECTOR_WEIGHT * deployable_capital
    if deployable_capital < 10000.0 and pool:
        min_affordable_price = min(float(item["close"]) for item in pool)
        return max(base_cap, min_affordable_price)
    return base_cap


def _allocate_two_phase_shares(
    ordered_pool: list[dict[str, Any]],
    target_rupees_list: list[float],
    deployable_capital: float,
    sector_cap_rupees: float,
    initial_sector_invested: dict[str, float] | None = None,
) -> tuple[list[int], dict[str, float]]:
    """Allocate 1 whole share per pick first, then deploy remaining cash while sharing sector caps."""
    n = len(ordered_pool)
    shares_list = [0] * n
    current_invested = [0.0] * n
    sector_invested: dict[str, float] = (
        dict(initial_sector_invested) if initial_sector_invested is not None else {}
    )
    if n == 0 or deployable_capital <= 0.0:
        return shares_list, sector_invested

    remaining_cash = deployable_capital

    for idx, item in enumerate(ordered_pool):
        close_price = item["close"]
        sec = item["canonical_sector"]
        cur_sec_spend = sector_invested.get(sec, 0.0)
        if (
            target_rupees_list[idx] > 0.0
            and close_price <= remaining_cash + 1e-9
            and cur_sec_spend + close_price <= sector_cap_rupees + 1e-9
        ):
            shares_list[idx] = 1
            current_invested[idx] = close_price
            sector_invested[sec] = cur_sec_spend + close_price
            remaining_cash = max(0.0, deployable_capital - sum(current_invested))

    while remaining_cash > 0.0:
        affordable = [
            idx
            for idx, item in enumerate(ordered_pool)
            if item["close"] <= remaining_cash + 1e-9
            and current_invested[idx] + item["close"] <= target_rupees_list[idx] + 1e-9
            and sector_invested.get(item["canonical_sector"], 0.0) + item["close"]
            <= sector_cap_rupees + 1e-9
        ]
        if not affordable:
            break

        chosen_idx = max(
            affordable,
            key=lambda idx: (
                target_rupees_list[idx] - current_invested[idx],
                ordered_pool[idx]["conviction"],
            ),
        )

        added_price = ordered_pool[chosen_idx]["close"]
        sec = ordered_pool[chosen_idx]["canonical_sector"]
        shares_list[chosen_idx] += 1
        current_invested[chosen_idx] += added_price
        sector_invested[sec] = sector_invested.get(sec, 0.0) + added_price
        remaining_cash = max(0.0, deployable_capital - sum(current_invested))

    return shares_list, sector_invested


def _extract_pillar_scores(row: dict[str, Any]) -> dict[str, float]:
    """Return rounded technical, fundamental, sentiment, and composite scores."""
    tech = round(float(row.get("technical_score", 50.0)), 2)
    fund = round(float(row.get("fundamental_score", 50.0)), 2)
    news = round(float(row.get("sentiment_score", 50.0)), 2)
    composite = round(float(row.get("surveyor_score", 50.0)), 2)
    return {
        "technical_score": tech,
        "fundamental_score": fund,
        "sentiment_score": news,
        "surveyor_score": composite,
        "tech_score": tech,
        "fund_score": fund,
        "news_score": news,
        "composite_score": composite,
    }


def _build_allocation_payload(
    cache: dict[str, Any],
    capital: float,
    mode: AllocationMode,
    horizon: int = DEFAULT_HORIZON_DAYS,
) -> dict[str, Any]:
    """Compute horizon-adaptive 2-phase whole-share allocation with sector and macro caps."""
    exact_capital = float(capital)
    clamped_horizon = max(MIN_HORIZON_DAYS, min(MAX_HORIZON_DAYS, int(horizon)))
    t = (clamped_horizon - MIN_HORIZON_DAYS) / float(
        MAX_HORIZON_DAYS - MIN_HORIZON_DAYS
    )
    w_tech = 0.65 - (0.30 * t)
    w_news = 0.25 - (0.15 * t)
    w_fund = 0.10 + (0.45 * t)
    vol_exp = 0.25 + (1.00 * t)

    results: list[dict[str, Any]] = cache["results"]
    market_stats: dict[str, dict[str, Any]] = cache["market_stats"]
    nifty_details: dict[str, Any] = cache["nifty_details"]
    nifty_regime = str(nifty_details.get("state", "BULL"))
    below_sma200 = bool(nifty_details.get("below_sma200", False))

    cap_factor = BEAR_REGIME_CAPITAL_CAP if below_sma200 else 1.0
    deployable_capital = exact_capital * cap_factor

    bullish_candidates: list[dict[str, Any]] = []
    positive_expectancy: list[dict[str, Any]] = []
    neutral_candidates: list[dict[str, Any]] = []

    for row in results:
        sig = str(row.get("signal", "NEUTRAL"))
        if sig == "BULLISH":
            tier_label = "Core"
        elif mode == "optimal" and sig == "NEUTRAL":
            tier_label = "Satellite"
        else:
            continue

        ticker = str(row["ticker"])
        stats = market_stats.get(ticker, {})
        close_val = stats.get("close")
        if close_val is None or close_val <= 0.0:
            close_val = _to_clean_float(row.get("close"))
        if close_val is None or close_val <= 0.0:
            continue

        close_price = float(close_val)
        if close_price > deployable_capital:
            continue

        vol_20d = stats.get("vol_20d")
        clean_vol = float(vol_20d) if (vol_20d is not None and vol_20d > 0.0) else None
        tech_score = float(row.get("technical_score", 50.0))
        fund_score = float(row.get("fundamental_score", 50.0))
        news_score = float(row.get("sentiment_score", 50.0))
        composite_score = float(row.get("surveyor_score", 50.0))
        horizon_score = (w_tech * tech_score) + (w_fund * fund_score) + (w_news * news_score)
        exp_ret_10d = _probability_weighted_return(
            stats=stats,
            tech_score=tech_score,
            horizon_days=10,
        )
        exp_ret_20d = _probability_weighted_return(
            stats=stats,
            tech_score=tech_score,
            horizon_days=20,
        )
        if clamped_horizon == 10:
            exp_ret_h = exp_ret_10d
        elif clamped_horizon == 20:
            exp_ret_h = exp_ret_20d
        else:
            exp_ret_h = _probability_weighted_return(
                stats=stats,
                tech_score=tech_score,
                horizon_days=clamped_horizon,
            )

        effective_vol = clean_vol if clean_vol is not None else 0.25
        conviction = (
            max(exp_ret_h, 0.001) * (horizon_score / 100.0)
        ) / (max(effective_vol, 0.05) ** vol_exp)

        candidate = {
            "row": row,
            "ticker": ticker,
            "tier": tier_label,
            "close": close_price,
            "vol_20d": clean_vol,
            "horizon_score": horizon_score,
            "exp_ret_h": exp_ret_h,
            "conviction": conviction,
            "canonical_sector": _canonical_sector(ticker, row.get("sector")),
        }

        if sig == "BULLISH":
            bullish_candidates.append(candidate)
            if exp_ret_h > 0.0 and exp_ret_10d > 0.0 and exp_ret_20d > 0.0:
                positive_expectancy.append(candidate)
        else:
            quality_ok = (
                fund_score >= NEUTRAL_MIN_FUND_SCORE
                or composite_score >= NEUTRAL_MIN_COMPOSITE_SCORE
            )
            if exp_ret_h > 0.0 and quality_ok:
                neutral_candidates.append(candidate)

    if positive_expectancy:
        tier1_qualifying = positive_expectancy
        tier1_qualifying.sort(key=lambda c: c["conviction"], reverse=True)
    else:
        tier1_qualifying = bullish_candidates
        tier1_qualifying.sort(
            key=lambda c: (c["horizon_score"], c["conviction"]), reverse=True
        )

    tier2_qualifying = sorted(
        neutral_candidates, key=lambda c: c["conviction"], reverse=True
    )

    target_weights: dict[str, float] = {}
    ordered_pool: list[dict[str, Any]] = []
    shares_list: list[int] = []

    if exact_capital > 0.0 and deployable_capital > 0.0:
        max_stock_w = OPTIMAL_MAX_STOCK_WEIGHT if mode == "optimal" else MAX_STOCK_WEIGHT
        has_t1 = bool(tier1_qualifying)
        has_t2 = (mode == "optimal") and bool(tier2_qualifying)

        if has_t1:
            tier1_budget = (
                deployable_capital * BULL_CORE_ALLOCATION
                if has_t2
                else deployable_capital
            )
        else:
            tier1_budget = 0.0

        tier1_sector_cap = _effective_sector_ceiling(deployable_capital, tier1_qualifying)
        sector_invested: dict[str, float] = {}
        tier1_spent = 0.0

        if has_t1 and tier1_budget > 0.0:
            t1_sectors = {c["ticker"]: c["canonical_sector"] for c in tier1_qualifying}
            t1_raw = (
                {c["ticker"]: c["conviction"] for c in tier1_qualifying}
                if mode == "optimal"
                else {c["ticker"]: 1.0 for c in tier1_qualifying}
            )
            t1_stock_cap = min(1.0, (max_stock_w * deployable_capital) / tier1_budget)
            t1_sector_frac = min(1.0, tier1_sector_cap / tier1_budget)
            t1_weights = _compute_sector_and_stock_capped_weights(
                raw_weights=t1_raw,
                sectors_by_ticker=t1_sectors,
                max_stock_weight=t1_stock_cap,
                max_sector_weight=t1_sector_frac,
            )
            t1_target_rupees: dict[str, float] = {}
            for c in tier1_qualifying:
                t_sym = c["ticker"]
                rupees = tier1_budget * t1_weights.get(t_sym, 0.0)
                t1_target_rupees[t_sym] = rupees
                target_weights[t_sym] = rupees / exact_capital

            t1_ordered = sorted(
                tier1_qualifying,
                key=lambda c: (target_weights.get(c["ticker"], 0.0), c["conviction"]),
                reverse=True,
            )
            t1_shares, sector_invested = _allocate_two_phase_shares(
                ordered_pool=t1_ordered,
                target_rupees_list=[t1_target_rupees[c["ticker"]] for c in t1_ordered],
                deployable_capital=tier1_budget,
                sector_cap_rupees=tier1_sector_cap,
            )
            tier1_spent = sum(
                qty * c["close"] for c, qty in zip(t1_ordered, t1_shares)
            )
            ordered_pool.extend(t1_ordered)
            shares_list.extend(t1_shares)

        if has_t2:
            if has_t1:
                nominal_sat = deployable_capital * NEUTRAL_SATELLITE_ALLOCATION
                t1_overflow = max(0.0, tier1_budget - tier1_spent)
                tier2_budget = min(
                    max(0.0, deployable_capital - tier1_spent),
                    nominal_sat + t1_overflow,
                )
            else:
                tier2_budget = deployable_capital

            tier2_sector_cap = _effective_sector_ceiling(
                deployable_capital, tier1_qualifying + tier2_qualifying
            )
            if tier2_budget > 0.0:
                t2_buyable = [
                    c
                    for c in tier2_qualifying
                    if c["close"] <= tier2_budget + 1e-9
                    and sector_invested.get(c["canonical_sector"], 0.0) + c["close"]
                    <= tier2_sector_cap + 1e-9
                ]
                t2_weights: dict[str, float] = {}
                if t2_buyable:
                    t2_sectors = {
                        c["ticker"]: c["canonical_sector"] for c in t2_buyable
                    }
                    t2_raw = {c["ticker"]: c["conviction"] for c in t2_buyable}
                    t2_sector_caps = {
                        sec: min(
                            1.0,
                            max(0.0, tier2_sector_cap - sector_invested.get(sec, 0.0))
                            / tier2_budget,
                        )
                        for sec in set(t2_sectors.values())
                    }
                    t2_stock_cap = min(
                        1.0, (max_stock_w * deployable_capital) / tier2_budget
                    )
                    t2_weights = _compute_sector_and_stock_capped_weights(
                        raw_weights=t2_raw,
                        sectors_by_ticker=t2_sectors,
                        max_stock_weight=t2_stock_cap,
                        max_sector_weight=min(1.0, tier2_sector_cap / tier2_budget),
                        sector_caps_by_sector=t2_sector_caps,
                    )
                t2_target_rupees: dict[str, float] = {}
                for c in tier2_qualifying:
                    t_sym = c["ticker"]
                    rupees = tier2_budget * t2_weights.get(t_sym, 0.0)
                    t2_target_rupees[t_sym] = rupees
                    target_weights[t_sym] = rupees / exact_capital

                t2_ordered = sorted(
                    tier2_qualifying,
                    key=lambda c: (
                        target_weights.get(c["ticker"], 0.0),
                        c["conviction"],
                    ),
                    reverse=True,
                )
                t2_shares, sector_invested = _allocate_two_phase_shares(
                    ordered_pool=t2_ordered,
                    target_rupees_list=[t2_target_rupees[c["ticker"]] for c in t2_ordered],
                    deployable_capital=tier2_budget,
                    sector_cap_rupees=tier2_sector_cap,
                    initial_sector_invested=sector_invested,
                )
                ordered_pool.extend(t2_ordered)
                shares_list.extend(t2_shares)
            else:
                for c in tier2_qualifying:
                    target_weights[c["ticker"]] = 0.0
                    ordered_pool.append(c)
                    shares_list.append(0)

    allocations: list[dict[str, Any]] = []
    alloc_by_ticker: dict[str, dict[str, Any]] = {}

    for c, shares in zip(ordered_pool, shares_list):
        row = c["row"]
        ticker = c["ticker"]
        close_val = c["close"]
        vol_20d = c["vol_20d"]
        target_w = target_weights.get(ticker, 0.0)
        invested = round(shares * close_val, 2)
        actual_weight_pct = (
            round((invested / exact_capital) * 100.0, 2) if exact_capital > 0.0 else 0.0
        )

        alloc_entry = {
            "ticker": ticker,
            "company_name": str(row.get("company_name", ticker)),
            "sector": str(row.get("sector", "Unknown")),
            "canonical_sector": c["canonical_sector"],
            "signal": str(row.get("signal", "NEUTRAL")),
            "tier": c["tier"],
            **_extract_pillar_scores(row),
            "technical_regime": str(row.get("technical_regime", "BEAR")),
            "horizon_score": round(c["horizon_score"], 2),
            "expected_return_pct": round(c["exp_ret_h"] * 100.0, 2),
            "close": round(close_val, 2),
            "vol_20d_pct": round(vol_20d * 100.0, 2) if vol_20d is not None else None,
            "target_weight_pct": round(target_w * 100.0, 2),
            "weight_pct": actual_weight_pct,
            "shares": int(shares),
            "invested": invested,
        }
        allocations.append(alloc_entry)
        alloc_by_ticker[ticker] = alloc_entry

    total_deployed = round(sum(item["invested"] for item in allocations), 2)
    money_on_hold = round(max(0.0, exact_capital - total_deployed), 2)

    all_signals: list[dict[str, Any]] = []
    for row in results:
        ticker = str(row["ticker"])
        stats = market_stats.get(ticker, {})
        close_val = stats.get("close")
        if close_val is None:
            close_val = _to_clean_float(row.get("close"))
        vol_20d = stats.get("vol_20d")
        alloc_entry = alloc_by_ticker.get(ticker)

        all_signals.append(
            {
                "ticker": ticker,
                "company_name": str(row.get("company_name", ticker)),
                "sector": str(row.get("sector", "Unknown")),
                "signal": str(row.get("signal", "NEUTRAL")),
                "tier": alloc_entry["tier"] if alloc_entry else None,
                **_extract_pillar_scores(row),
                "technical_regime": str(row.get("technical_regime", "BEAR")),
                "close": round(float(close_val), 2) if close_val is not None else None,
                "vol_20d_pct": round(float(vol_20d) * 100.0, 2) if vol_20d is not None else None,
                "weight_pct": alloc_entry["weight_pct"] if alloc_entry else 0.0,
                "shares": int(alloc_entry["shares"]) if alloc_entry else 0,
                "invested": alloc_entry["invested"] if alloc_entry else 0.0,
            }
        )

    selected_proj = _compute_horizon_projection(
        exact_capital, allocations, market_stats, clamped_horizon
    )
    projections = {
        "days_10": _compute_horizon_projection(exact_capital, allocations, market_stats, 10),
        "days_20": _compute_horizon_projection(exact_capital, allocations, market_stats, 20),
        "horizon_projection": {
            "days": clamped_horizon,
            "risk_profile": _horizon_risk_profile(clamped_horizon),
            **selected_proj,
        },
    }

    has_invested = any(item["shares"] > 0 for item in allocations)
    notice = (
        None
        if has_invested
        else (
            "No affordable qualifying BULLISH or NEUTRAL stocks available at this capital — 100% held in Money on Hold."
            if mode == "optimal"
            else "No affordable BULLISH stocks available at this capital — 100% held in Money on Hold."
        )
    )

    return {
        "nifty_regime": nifty_regime,
        "nifty_details": {
            **nifty_details,
            "cap_factor": cap_factor,
        },
        "capital": round(exact_capital, 2),
        "deployed_capital": total_deployed,
        "deployed": total_deployed,
        "money_on_hold": money_on_hold,
        "cash": money_on_hold,
        "mode": mode,
        "horizon": clamped_horizon,
        "notice": notice,
        "allocations": allocations,
        "all_signals": all_signals,
        "projections": projections,
        "last_updated_utc": cache.get("updated_at") or cache.get("refreshed_at_utc"),
    }


def _build_rebalance_payload(
    cache: dict[str, Any],
    holdings: dict[str, float],
    cash: float,
    capital: float | None,
    mode: AllocationMode,
    horizon: int,
) -> dict[str, Any]:
    """Compute drift-band and turnover-gated rebalance orders with immediate exits."""
    results: list[dict[str, Any]] = cache["results"]
    market_stats: dict[str, dict[str, Any]] = cache["market_stats"]
    nifty_details: dict[str, Any] = cache["nifty_details"]
    below_sma200 = bool(nifty_details.get("below_sma200", False))

    close_by_ticker: dict[str, float] = {}
    signal_by_ticker: dict[str, str] = {}
    sector_by_ticker: dict[str, str] = {}

    for row in results:
        ticker = str(row["ticker"]).strip().upper()
        stats = market_stats.get(ticker, {})
        c_val = stats.get("close") or _to_clean_float(row.get("close"))
        if c_val is not None and float(c_val) > 0.0:
            close_by_ticker[ticker] = float(c_val)
        signal_by_ticker[ticker] = str(row.get("signal", "NEUTRAL"))
        sector_by_ticker[ticker] = _canonical_sector(ticker, row.get("sector"))

    held_shares: dict[str, int] = {}
    for raw_t, raw_qty in holdings.items():
        t = str(raw_t).strip().upper()
        qty = max(0, int(raw_qty))
        if qty <= 0:
            continue
        held_shares[t] = qty
        if t not in close_by_ticker:
            fallback_df = _load_raw_ohlcv(t)
            fallback_stats = _extract_market_stats(fallback_df)
            if fallback_stats.get("close"):
                close_by_ticker[t] = float(fallback_stats["close"])
        sector_by_ticker.setdefault(t, _canonical_sector(t, None))

    holdings_value = sum(
        qty * close_by_ticker.get(t, 0.0) for t, qty in held_shares.items()
    )
    starting_cash = float(cash)
    if holdings_value + starting_cash > 0.0:
        total_equity = round(holdings_value + starting_cash, 2)
    elif capital is not None and capital > 0.0:
        total_equity = round(float(capital), 2)
    else:
        raise HTTPException(
            status_code=422,
            detail="Provide current holdings, positive cash, or positive capital.",
        )

    target_payload = _build_allocation_payload(
        cache=cache,
        capital=total_equity,
        mode=mode,
        horizon=horizon,
    )
    target_allocs = {item["ticker"]: item for item in target_payload["allocations"]}
    target_weights = {
        t: item["target_weight_pct"] / 100.0 for t, item in target_allocs.items()
    }
    target_shares_ideal = {t: int(item["shares"]) for t, item in target_allocs.items()}

    all_tickers = sorted(
        set(held_shares.keys())
        | set(target_allocs.keys())
        | set(signal_by_ticker.keys())
    )
    current_weights = {
        t: (
            (held_shares.get(t, 0) * close_by_ticker.get(t, 0.0)) / total_equity
            if total_equity > 0.0
            else 0.0
        )
        for t in all_tickers
    }
    current_exposure = sum(current_weights.values())
    breaker_triggered = below_sma200 and (
        current_exposure > BEAR_REGIME_CAPITAL_CAP + REBALANCE_DRIFT_BAND
    )

    exited_tickers: list[str] = []
    held_within_band: list[str] = []
    new_shares: dict[str, int] = dict(held_shares)

    for t in list(held_shares.keys()):
        sig = signal_by_ticker.get(t, "NEUTRAL")
        alloc_item = target_allocs.get(t)
        target_w = target_weights.get(t, 0.0)
        is_active_tier = (
            (alloc_item is not None)
            and (sig in {"BULLISH", "NEUTRAL"})
            and (target_w > 0.0)
        )
        if not is_active_tier:
            new_shares[t] = 0
            exited_tickers.append(t)

    if breaker_triggered:
        for t in all_tickers:
            if t in exited_tickers:
                continue
            new_shares[t] = target_shares_ideal.get(t, 0)
    else:
        cap_factor = BEAR_REGIME_CAPITAL_CAP if below_sma200 else 1.0
        deployable_cap = total_equity * cap_factor
        sector_cap_rupees = _effective_sector_ceiling(
            deployable_cap,
            target_payload["allocations"],
        )
        deployable_budget = (
            deployable_cap
            if deployable_cap < 10000.0
            else total_equity * min(cap_factor, sum(target_weights.values()))
        )

        locked_tickers: set[str] = set()
        for t, qty in held_shares.items():
            if t in exited_tickers or qty <= 0:
                continue
            target_w = target_weights.get(t, 0.0)
            drift = abs(target_w - current_weights.get(t, 0.0))
            if drift <= REBALANCE_DRIFT_BAND + 1e-12:
                locked_tickers.add(t)
                new_shares[t] = qty
                held_within_band.append(t)

        sector_locked_spend: dict[str, float] = {}
        locked_total_spend = 0.0
        for t in locked_tickers:
            spend = new_shares[t] * close_by_ticker.get(t, 0.0)
            locked_total_spend += spend
            sec = sector_by_ticker.get(t, "Unknown")
            sector_locked_spend[sec] = sector_locked_spend.get(sec, 0.0) + spend

        adjustable_pool = [
            {
                "ticker": item["ticker"],
                "close": close_by_ticker[item["ticker"]],
                "conviction": float(item.get("horizon_score", 50.0)),
                "canonical_sector": item["canonical_sector"],
                "target_rupees": total_equity * target_weights.get(item["ticker"], 0.0),
            }
            for item in target_payload["allocations"]
            if item["ticker"] not in locked_tickers
            and item["ticker"] in close_by_ticker
        ]
        remaining_budget = max(0.0, deployable_budget - locked_total_spend)

        adj_shares = [0] * len(adjustable_pool)
        adj_invested = [0.0] * len(adjustable_pool)
        cur_sector_spend = dict(sector_locked_spend)

        for idx, c in enumerate(adjustable_pool):
            sec = c["canonical_sector"]
            price = c["close"]
            if (
                c["target_rupees"] > 0.0
                and price <= remaining_budget + 1e-9
                and cur_sector_spend.get(sec, 0.0) + price <= sector_cap_rupees + 1e-9
            ):
                adj_shares[idx] = 1
                adj_invested[idx] = price
                cur_sector_spend[sec] = cur_sector_spend.get(sec, 0.0) + price
                remaining_budget = max(
                    0.0, deployable_budget - locked_total_spend - sum(adj_invested)
                )

        while remaining_budget > 0.0:
            affordable = [
                idx
                for idx, c in enumerate(adjustable_pool)
                if c["target_rupees"] > adj_invested[idx] + 1e-9
                and c["close"] <= remaining_budget + 1e-9
                and cur_sector_spend.get(c["canonical_sector"], 0.0) + c["close"]
                <= sector_cap_rupees + 1e-9
            ]
            if not affordable:
                break
            chosen_idx = max(
                affordable,
                key=lambda idx: (
                    adjustable_pool[idx]["target_rupees"] - adj_invested[idx],
                    adjustable_pool[idx]["conviction"],
                ),
            )
            price = adjustable_pool[chosen_idx]["close"]
            sec = adjustable_pool[chosen_idx]["canonical_sector"]
            adj_shares[chosen_idx] += 1
            adj_invested[chosen_idx] += price
            cur_sector_spend[sec] = cur_sector_spend.get(sec, 0.0) + price
            remaining_budget = max(
                0.0, deployable_budget - locked_total_spend - sum(adj_invested)
            )

        for c, q in zip(adjustable_pool, adj_shares):
            new_shares[c["ticker"]] = q

    traded_notional = sum(
        abs(new_shares.get(t, 0) - held_shares.get(t, 0)) * close_by_ticker.get(t, 0.0)
        for t in all_tickers
    )
    proposed_turnover = traded_notional / total_equity if total_equity > 0.0 else 0.0

    forced_action = bool(exited_tickers or breaker_triggered)
    if (not forced_action) and (proposed_turnover < MIN_REBALANCE_TURNOVER - 1e-12):
        new_shares = dict(held_shares)
        rebalance_required = False
        rebalance_reason = (
            f"Hold portfolio: candidate turnover ({proposed_turnover * 100.0:.2f}%) "
            f"below {MIN_REBALANCE_TURNOVER * 100.0:.0f}% threshold / within "
            f"±{REBALANCE_DRIFT_BAND * 100.0:.0f}% drift band."
        )
        effective_turnover = 0.0
    else:
        has_any_change = any(
            new_shares.get(t, 0) != held_shares.get(t, 0) for t in all_tickers
        )
        rebalance_required = has_any_change
        effective_turnover = proposed_turnover if has_any_change else 0.0
        if breaker_triggered:
            rebalance_reason = (
                "Macro circuit breaker active (^NSEI < 200-SMA): reducing equity exposure to 50% cap."
            )
        elif exited_tickers:
            rebalance_reason = (
                f"Immediate exit triggered for BEARISH or unqualified tickers: {', '.join(exited_tickers)}."
            )
        elif has_any_change:
            rebalance_reason = (
                f"Drift rebalance triggered (turnover {proposed_turnover * 100.0:.2f}% >= "
                f"{MIN_REBALANCE_TURNOVER * 100.0:.0f}%)."
            )
        else:
            rebalance_reason = "Portfolio already aligned with target weights."

    trades: list[dict[str, Any]] = []
    positions: list[dict[str, Any]] = []
    deployed_after = 0.0

    for t in all_tickers:
        cur_qty = held_shares.get(t, 0)
        nxt_qty = new_shares.get(t, 0)
        price = close_by_ticker.get(t, 0.0)
        cur_w = current_weights.get(t, 0.0)
        tgt_w = target_weights.get(t, 0.0)
        delta_qty = nxt_qty - cur_qty
        post_val = round(nxt_qty * price, 2)
        deployed_after += post_val
        sig = signal_by_ticker.get(t, "NEUTRAL")
        alloc_item = target_allocs.get(t)
        tier_label = (
            alloc_item.get("tier")
            if alloc_item
            else ("Core" if sig == "BULLISH" else "Satellite")
        )

        if cur_qty == 0 and nxt_qty == 0 and tgt_w <= 0.0:
            continue

        if t in exited_tickers:
            action = "SELL"
            pos_reason = "Signal is BEARISH or below Satellite quality/expectancy floor"
        elif delta_qty < 0:
            action = "SELL"
            pos_reason = (
                "Macro 200-SMA breaker cut"
                if breaker_triggered
                else f"Overweight beyond ±{REBALANCE_DRIFT_BAND * 100.0:.0f}% band"
            )
        elif delta_qty > 0:
            action = "BUY"
            pos_reason = (
                f"New qualified {tier_label} ({sig}) entry"
                if cur_qty == 0
                else f"Underweight beyond ±{REBALANCE_DRIFT_BAND * 100.0:.0f}% band"
            )
        else:
            action = "HOLD"
            pos_reason = f"Continuing {sig} within ±{REBALANCE_DRIFT_BAND * 100.0:.0f}% drift band"

        pos_entry = {
            "ticker": t,
            "sector": sector_by_ticker.get(t, "Unknown"),
            "signal": signal_by_ticker.get(t, "NEUTRAL"),
            "action": action,
            "current_shares": cur_qty,
            "target_shares": nxt_qty,
            "delta_shares": delta_qty,
            "price": round(price, 2),
            "trade_value": round(abs(delta_qty) * price, 2),
            "current_weight_pct": round(cur_w * 100.0, 2),
            "target_weight_pct": round(tgt_w * 100.0, 2),
            "drift_pct": round((cur_w - tgt_w) * 100.0, 2),
            "post_invested": post_val,
            "reason": pos_reason,
        }
        positions.append(pos_entry)
        if delta_qty != 0:
            trades.append(pos_entry)

    deployed_capital = round(deployed_after, 2)
    money_on_hold = round(max(0.0, total_equity - deployed_capital), 2)

    return {
        "rebalance_required": rebalance_required,
        "reason": rebalance_reason,
        "nifty_regime": str(nifty_details.get("state", "BULL")),
        "circuit_breaker_active": breaker_triggered,
        "drift_band": REBALANCE_DRIFT_BAND,
        "min_turnover": MIN_REBALANCE_TURNOVER,
        "max_sector_weight": MAX_SECTOR_WEIGHT,
        "total_equity": round(total_equity, 2),
        "deployed_capital": deployed_capital,
        "money_on_hold": money_on_hold,
        "expected_turnover_pct": round(effective_turnover * 100.0, 2),
        "exited_tickers": exited_tickers,
        "held_within_band": held_within_band,
        "trades": trades,
        "positions": positions,
        "last_updated_utc": cache.get("updated_at") or cache.get("refreshed_at_utc"),
    }


async def background_refresh_loop() -> None:
    """Run 3-minute live refreshes during NSE hours and one post-close sync afterward."""
    global post_close_synced
    while True:
        sleep_seconds = CLOSED_MARKET_SLEEP_SECONDS
        try:
            if is_nse_market_open():
                sleep_seconds = REFRESH_INTERVAL_SECONDS
                with _STATUS_LOCK:
                    post_close_synced = False
                async with refresh_lock:
                    await asyncio.to_thread(run_full_refresh)
            else:
                with _STATUS_LOCK:
                    already_synced = post_close_synced
                if not already_synced:
                    async with refresh_lock:
                        await asyncio.to_thread(run_full_refresh)
                    with _STATUS_LOCK:
                        post_close_synced = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Background market refresh failed: %s", exc)
        await asyncio.sleep(sleep_seconds)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Start periodic background market refresh on boot and cancel cleanly on shutdown."""
    refresh_task = asyncio.create_task(background_refresh_loop())
    try:
        yield
    finally:
        refresh_task.cancel()
        try:
            await refresh_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="Stock Sentinel — Portfolio Allocator API",
    lifespan=lifespan,
)


@app.get("/")
def serve_frontend() -> FileResponse:
    """Serve the Stock Sentinel single-page portfolio allocator UI."""
    return FileResponse(FRONTEND_HTML_PATH, media_type="text/html")


@app.get("/api/status")
def get_refresh_status() -> dict[str, Any]:
    """Return latest refresh timestamp, market-hours status, and polling interval."""
    market_open = is_nse_market_open()
    with _STATUS_LOCK:
        updated_at = _REFRESH_STATUS["updated_at"]
        is_refreshing = bool(_REFRESH_STATUS["is_refreshing"])
        paused = (not market_open) and post_close_synced
    return {
        "updated_at": updated_at,
        "is_refreshing": is_refreshing,
        "interval_seconds": REFRESH_INTERVAL_SECONDS,
        "market_open": market_open,
        "auto_sync_paused": paused,
    }


@app.post("/api/refresh")
async def refresh_signals() -> dict[str, Any]:
    """Re-run live CompanySurveyor scan across watchlist and refresh memory cache."""
    async with refresh_lock:
        cache = await asyncio.to_thread(run_full_refresh)
    return {
        "status": "ok",
        "nifty_regime": cache["nifty_details"]["state"],
        "nifty_details": cache["nifty_details"],
        "tickers_scanned": len(cache["results"]),
        "updated_at": cache["updated_at"],
        "refreshed_at_utc": cache["refreshed_at_utc"],
    }


class AllocateRequest(BaseModel):
    """Exact capital and horizon allocation request payload."""

    capital: float = Field(default=100000.0, gt=0.0)
    mode: AllocationMode = "optimal"
    horizon: int = DEFAULT_HORIZON_DAYS


class RebalanceRequest(BaseModel):
    """Current portfolio share holdings and cash payload for drift rebalance checks."""

    holdings: dict[str, float] = Field(default_factory=dict)
    cash: float = Field(default=0.0, ge=0.0)
    capital: float | None = Field(default=None, gt=0.0)
    mode: AllocationMode = "optimal"
    horizon: int = DEFAULT_HORIZON_DAYS


@app.get("/api/allocate")
def allocate_portfolio(
    capital: float = Query(100000.0, gt=0.0),
    mode: AllocationMode = Query("optimal"),
    horizon: int = Query(DEFAULT_HORIZON_DAYS),
) -> dict[str, Any]:
    """Calculate horizon-adapted whole-share allocations and expected return projections."""
    clamped_horizon = max(MIN_HORIZON_DAYS, min(MAX_HORIZON_DAYS, horizon))
    cache = _ensure_cache()
    return _build_allocation_payload(
        cache=cache,
        capital=capital,
        mode=mode,
        horizon=clamped_horizon,
    )


@app.post("/api/allocate")
def allocate_portfolio_post(payload: AllocateRequest) -> dict[str, Any]:
    """Calculate exact-capital whole-share allocations and expected return projections."""
    clamped_horizon = max(MIN_HORIZON_DAYS, min(MAX_HORIZON_DAYS, payload.horizon))
    cache = _ensure_cache()
    return _build_allocation_payload(
        cache=cache,
        capital=payload.capital,
        mode=payload.mode,
        horizon=clamped_horizon,
    )


@app.post("/api/rebalance")
def rebalance_portfolio(payload: RebalanceRequest) -> dict[str, Any]:
    """Evaluate holdings against 5% drift band, 8% min turnover, and immediate exit triggers."""
    clamped_horizon = max(MIN_HORIZON_DAYS, min(MAX_HORIZON_DAYS, payload.horizon))
    cache = _ensure_cache()
    return _build_rebalance_payload(
        cache=cache,
        holdings=payload.holdings,
        cash=payload.cash,
        capital=payload.capital,
        mode=payload.mode,
        horizon=clamped_horizon,
    )
