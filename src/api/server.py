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
    MAX_SECTOR_WEIGHT,
    MIN_REBALANCE_TURNOVER,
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
STORED_PORTFOLIO_PATH = PROJECT_ROOT / "data" / "stored_portfolio.json"
DELIVERY_SELL_STT_RATE = 0.001
STCG_TAX_RATE = 0.20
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
_PORTFOLIO_LOCK = threading.Lock()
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


def _sector_rupee_limit(
    deployable_capital: float,
    min_sector_price: float | None,
) -> float:
    """Compute continuous sector rupee ceiling allowing the cheapest affordable pick."""
    base_cap = MAX_SECTOR_WEIGHT * deployable_capital
    if min_sector_price is None or min_sector_price <= 0.0:
        return base_cap
    if deployable_capital < min_sector_price:
        return 0.0
    return max(base_cap, min_sector_price)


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
                if (
                    unlocked_members
                    and unlocked_sum > 0.0
                    and fixed_sum <= sec_cap + 1e-12
                ):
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


def _stock_utility(
    q: int,
    price: float,
    conviction: float,
    target_w: float,
    deployable_capital: float,
) -> float:
    """Compute separable risk-adjusted utility contribution for one stock position."""
    if deployable_capital <= 0.0:
        return 0.0
    actual_w = (q * price) / deployable_capital
    diff = actual_w - target_w
    unique_bonus = 0.04 if q > 0 else 0.0
    return (actual_w * conviction) + unique_bonus - (0.65 * diff * diff)


def _evaluate_allocation_utility(
    counts: list[int],
    prices: list[float],
    convictions: list[float],
    target_weights: list[float],
    deployable_capital: float,
) -> float:
    """Evaluate total risk-adjusted allocation utility across integer share counts."""
    if deployable_capital <= 0.0:
        return 0.0
    expected_edge = 0.0
    unique_stocks = 0
    weight_tracking_penalty = 0.0
    for c, price, conv, tgt_w in zip(counts, prices, convictions, target_weights):
        actual_w = (c * price) / deployable_capital
        expected_edge += actual_w * conv
        if c > 0:
            unique_stocks += 1
        diff = actual_w - tgt_w
        weight_tracking_penalty += diff * diff
    return expected_edge + (0.04 * unique_stocks) - (0.65 * weight_tracking_penalty)


def _best_stock_utility_in_range(
    price: float,
    conviction: float,
    target_w: float,
    max_q: int,
    deployable_capital: float,
) -> tuple[int, float]:
    """Return exact optimal share count and utility over [0, max_q] for one stock."""
    best_q = 0
    best_u = _stock_utility(0, price, conviction, target_w, deployable_capital)
    if max_q <= 0 or deployable_capital <= 0.0 or price <= 0.0:
        return best_q, best_u

    w_star = target_w + (conviction / 1.30)
    q_star = (w_star * deployable_capital) / price
    candidates = {
        max(1, min(max_q, int(math.floor(q_star)))),
        max(1, min(max_q, int(math.ceil(q_star)))),
    }
    for q_cand in candidates:
        u_cand = _stock_utility(q_cand, price, conviction, target_w, deployable_capital)
        if u_cand > best_u + 1e-12:
            best_u = u_cand
            best_q = q_cand
    return best_q, best_u


def _greedy_warm_start_shares(
    prices: list[float],
    convictions: list[float],
    target_weights: list[float],
    sector_ids: list[int],
    sector_limits: list[float],
    deployable_capital: float,
) -> list[int]:
    """Compute single-pass greedy round-robin and target-weight fill warm start."""
    n = len(prices)
    num_sectors = len(sector_limits)
    counts = [0] * n
    if n == 0 or deployable_capital <= 0.0:
        return counts

    best_counts = [0] * n
    best_utility = _evaluate_allocation_utility(
        best_counts, prices, convictions, target_weights, deployable_capital
    )

    invested = [0.0] * n
    sector_spent = [0.0] * num_sectors
    target_rupees = [deployable_capital * w for w in target_weights]
    rem_cash = deployable_capital

    for idx in range(n):
        price = prices[idx]
        sec = sector_ids[idx]
        if (
            price <= rem_cash + 1e-9
            and sector_spent[sec] + price <= sector_limits[sec] + 1e-9
        ):
            counts[idx] = 1
            invested[idx] = price
            sector_spent[sec] += price
            rem_cash = max(0.0, deployable_capital - sum(invested))

    u_pass1 = _evaluate_allocation_utility(
        counts, prices, convictions, target_weights, deployable_capital
    )
    if u_pass1 > best_utility + 1e-12:
        best_utility = u_pass1
        best_counts = counts[:]

    while rem_cash > 0.0:
        affordable = [
            idx
            for idx in range(n)
            if prices[idx] <= rem_cash + 1e-9
            and invested[idx] + prices[idx] <= target_rupees[idx] + 1e-9
            and sector_spent[sector_ids[idx]] + prices[idx] <= sector_limits[sector_ids[idx]] + 1e-9
        ]
        if not affordable:
            break
        chosen = max(
            affordable,
            key=lambda idx: (target_rupees[idx] - invested[idx], convictions[idx]),
        )
        counts[chosen] += 1
        invested[chosen] += prices[chosen]
        sector_spent[sector_ids[chosen]] += prices[chosen]
        rem_cash = max(0.0, deployable_capital - sum(invested))

    u_pass2 = _evaluate_allocation_utility(
        counts, prices, convictions, target_weights, deployable_capital
    )
    if u_pass2 > best_utility + 1e-12:
        best_counts = counts[:]

    return best_counts


def _allocate_bullish_dfs_bnb(
    ordered_pool: list[dict[str, Any]],
    target_weights_in_deployable: list[float],
    deployable_capital: float,
    sector_limits_by_sector: dict[str, float],
    max_nodes: int = 15000,
) -> list[int]:
    """Optimize whole-share allocation across BULLISH picks via warm-started DFS + B&B."""
    n = len(ordered_pool)
    if n == 0 or deployable_capital <= 0.0:
        return [0] * n

    prices = [float(item["close"]) for item in ordered_pool]
    convictions = [max(0.0, float(item["conviction"])) for item in ordered_pool]

    sector_to_id: dict[str, int] = {}
    sector_ids: list[int] = []
    sector_limits: list[float] = []
    for item in ordered_pool:
        sec = str(item["canonical_sector"])
        if sec not in sector_to_id:
            sector_to_id[sec] = len(sector_to_id)
            sector_limits.append(
                float(sector_limits_by_sector.get(sec, MAX_SECTOR_WEIGHT * deployable_capital))
            )
        sector_ids.append(sector_to_id[sec])

    best_counts = _greedy_warm_start_shares(
        prices=prices,
        convictions=convictions,
        target_weights=target_weights_in_deployable,
        sector_ids=sector_ids,
        sector_limits=sector_limits,
        deployable_capital=deployable_capital,
    )
    best_utility = _evaluate_allocation_utility(
        best_counts, prices, convictions, target_weights_in_deployable, deployable_capital
    )

    unconstrained_best_u: list[float] = []
    for idx in range(n):
        head0 = min(deployable_capital, sector_limits[sector_ids[idx]])
        max_q0 = int(math.floor((head0 + 1e-9) / prices[idx])) if prices[idx] > 0.0 else 0
        _, u0 = _best_stock_utility_in_range(
            prices[idx],
            convictions[idx],
            target_weights_in_deployable[idx],
            max_q0,
            deployable_capital,
        )
        unconstrained_best_u.append(u0)

    suffix_const_ub = [0.0] * (n + 1)
    for idx in range(n - 1, -1, -1):
        suffix_const_ub[idx] = suffix_const_ub[idx + 1] + unconstrained_best_u[idx]

    cur_counts = [0] * n
    sec_rem = list(sector_limits)
    nodes_visited = 0

    def dfs(idx: int, rem_cash: float, utility_pref: float) -> None:
        nonlocal best_counts, best_utility, nodes_visited
        if nodes_visited >= max_nodes:
            return
        nodes_visited += 1

        if idx == n - 1:
            p_last = prices[idx]
            s_last = sector_ids[idx]
            headroom_last = rem_cash if rem_cash < sec_rem[s_last] else sec_rem[s_last]
            max_q_last = (
                int(math.floor((headroom_last + 1e-9) / p_last)) if p_last > 0.0 else 0
            )
            local_best_q, local_best_u = _best_stock_utility_in_range(
                p_last,
                convictions[idx],
                target_weights_in_deployable[idx],
                max_q_last,
                deployable_capital,
            )
            total_u = utility_pref + local_best_u
            if total_u > best_utility + 1e-12:
                best_utility = total_u
                next_best = cur_counts[:]
                next_best[idx] = local_best_q
                best_counts = next_best
            return

        suffix_ub = 0.0
        for j in range(idx, n):
            p_j = prices[j]
            s_j = sector_ids[j]
            headroom_j = rem_cash if rem_cash < sec_rem[s_j] else sec_rem[s_j]
            max_q_j = int(math.floor((headroom_j + 1e-9) / p_j)) if p_j > 0.0 else 0
            _, u_j_max = _best_stock_utility_in_range(
                p_j,
                convictions[j],
                target_weights_in_deployable[j],
                max_q_j,
                deployable_capital,
            )
            suffix_ub += u_j_max

        if utility_pref + suffix_ub <= best_utility + 1e-12:
            return

        p_here = prices[idx]
        s_here = sector_ids[idx]
        c_here = convictions[idx]
        w_here = target_weights_in_deployable[idx]
        headroom_here = rem_cash if rem_cash < sec_rem[s_here] else sec_rem[s_here]
        max_q_here = (
            int(math.floor((headroom_here + 1e-9) / p_here)) if p_here > 0.0 else 0
        )

        q_target = (
            int(round((w_here * deployable_capital) / p_here)) if p_here > 0.0 else 0
        )
        q_center = max(0, min(max_q_here, q_target))

        q_order = [q_center]
        max_offset = max(q_center, max_q_here - q_center)
        for offset in range(1, max_offset + 1):
            if q_center + offset <= max_q_here:
                q_order.append(q_center + offset)
            if q_center - offset >= 0:
                q_order.append(q_center - offset)

        suffix_after = suffix_const_ub[idx + 1]
        for q_here in q_order:
            if nodes_visited >= max_nodes:
                return
            u_here = _stock_utility(
                q_here, p_here, c_here, w_here, deployable_capital
            )
            if utility_pref + u_here + suffix_after <= best_utility + 1e-12:
                continue
            spent_here = q_here * p_here
            cur_counts[idx] = q_here
            sec_rem[s_here] -= spent_here
            dfs(
                idx=idx + 1,
                rem_cash=rem_cash - spent_here,
                utility_pref=utility_pref + u_here,
            )
            sec_rem[s_here] += spent_here
            cur_counts[idx] = 0

    dfs(idx=0, rem_cash=deployable_capital, utility_pref=0.0)
    return best_counts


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
    """Compute horizon-adaptive BULLISH allocation via warm-started DFS + B&B solver."""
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

    for row in results:
        if row.get("signal") != "BULLISH":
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
            "close": close_price,
            "vol_20d": clean_vol,
            "horizon_score": horizon_score,
            "exp_ret_h": exp_ret_h,
            "conviction": conviction,
            "canonical_sector": _canonical_sector(ticker, row.get("sector")),
        }

        bullish_candidates.append(candidate)
        if exp_ret_h > 0.0 and exp_ret_10d > 0.0 and exp_ret_20d > 0.0:
            positive_expectancy.append(candidate)

    if positive_expectancy:
        qualifying = positive_expectancy
        qualifying.sort(key=lambda c: c["conviction"], reverse=True)
    else:
        qualifying = bullish_candidates
        qualifying.sort(
            key=lambda c: (c["horizon_score"], c["conviction"]), reverse=True
        )

    target_weights: dict[str, float] = {}
    sleeve_weights: dict[str, float] = {}
    sector_limits: dict[str, float] = {}
    if qualifying and exact_capital > 0.0 and deployable_capital > 0.0:
        sector_min_prices: dict[str, float] = {}
        for c in qualifying:
            sec = c["canonical_sector"]
            price_val = float(c["close"])
            if sec not in sector_min_prices or price_val < sector_min_prices[sec]:
                sector_min_prices[sec] = price_val

        sector_limits = {
            sec: _sector_rupee_limit(deployable_capital, min_p)
            for sec, min_p in sector_min_prices.items()
        }
        sector_caps_by_sector = {
            sec: min(1.0, limit / deployable_capital)
            for sec, limit in sector_limits.items()
        }

        sectors_map = {c["ticker"]: c["canonical_sector"] for c in qualifying}
        if mode == "optimal":
            raw_scores = {c["ticker"]: c["conviction"] for c in qualifying}
            max_stock_w = OPTIMAL_MAX_STOCK_WEIGHT
        else:
            raw_scores = {c["ticker"]: 1.0 for c in qualifying}
            max_stock_w = MAX_STOCK_WEIGHT

        sleeve_weights = _compute_sector_and_stock_capped_weights(
            raw_weights=raw_scores,
            sectors_by_ticker=sectors_map,
            max_stock_weight=max_stock_w,
            max_sector_weight=MAX_SECTOR_WEIGHT,
            sector_caps_by_sector=sector_caps_by_sector,
        )
        target_weights = {
            t_sym: w * cap_factor for t_sym, w in sleeve_weights.items()
        }

    ordered_pool = sorted(
        qualifying,
        key=lambda c: (
            target_weights.get(c["ticker"], 0.0),
            c["conviction"],
        ),
        reverse=True,
    )

    target_weights_deployable = [
        sleeve_weights.get(c["ticker"], 0.0) for c in ordered_pool
    ]
    shares_list = _allocate_bullish_dfs_bnb(
        ordered_pool=ordered_pool,
        target_weights_in_deployable=target_weights_deployable,
        deployable_capital=deployable_capital,
        sector_limits_by_sector=sector_limits,
    )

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
        else "No affordable BULLISH stocks at this capital — 100% held in Money on Hold."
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
        is_bullish = signal_by_ticker.get(t) == "BULLISH"
        target_w = target_weights.get(t, 0.0)
        if not is_bullish or target_w <= 0.0:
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
        reb_min_prices: dict[str, float] = {}
        for item in target_payload["allocations"]:
            t_sym = item["ticker"]
            if t_sym in close_by_ticker:
                sec = item["canonical_sector"]
                p_val = float(close_by_ticker[t_sym])
                if sec not in reb_min_prices or p_val < reb_min_prices[sec]:
                    reb_min_prices[sec] = p_val

        sector_limits_reb = {
            sec: _sector_rupee_limit(deployable_cap, min_p)
            for sec, min_p in reb_min_prices.items()
        }
        deployable_budget = min(
            deployable_cap,
            max(
                float(target_payload["deployed_capital"]),
                total_equity * min(cap_factor, sum(target_weights.values())),
            ),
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
            sec_limit = sector_limits_reb.get(sec, MAX_SECTOR_WEIGHT * deployable_cap)
            if (
                c["target_rupees"] > 0.0
                and price <= remaining_budget + 1e-9
                and cur_sector_spend.get(sec, 0.0) + price <= sec_limit + 1e-9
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
                <= sector_limits_reb.get(
                    c["canonical_sector"], MAX_SECTOR_WEIGHT * deployable_cap
                )
                + 1e-9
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
                f"Immediate exit triggered for non-BULLISH/ineligible tickers: {', '.join(exited_tickers)}."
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

        if cur_qty == 0 and nxt_qty == 0 and tgt_w <= 0.0:
            continue

        if t in exited_tickers:
            action = "SELL"
            pos_reason = "Signal no longer BULLISH or non-positive expected return"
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
                "New qualified BULLISH entry"
                if cur_qty == 0
                else f"Underweight beyond ±{REBALANCE_DRIFT_BAND * 100.0:.0f}% band"
            )
        else:
            action = "HOLD"
            pos_reason = f"Continuing BULLISH within ±{REBALANCE_DRIFT_BAND * 100.0:.0f}% drift band"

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


class CommitPositionItem(BaseModel):
    """Single position item inside a committed allocation snapshot."""

    ticker: str
    shares: int = Field(ge=0)
    price: float = Field(default=0.0, ge=0.0)


class CommitPortfolioRequest(BaseModel):
    """Commit generated allocation either by replacing or merging stored holdings."""

    mode: Literal["replace", "merge"] = "replace"
    money_on_hold: float = Field(default=0.0, ge=0.0)
    positions: list[CommitPositionItem] = Field(default_factory=list)
    horizon_days: int = DEFAULT_HORIZON_DAYS


class StorePositionRequest(BaseModel):
    """Manual position log or edit request payload."""

    ticker: str
    shares: int = Field(gt=0)
    avg_buy_price: float = Field(gt=0.0)
    buy_date: str | None = None
    money_on_hold: float | None = Field(default=None, ge=0.0)
    action: Literal["merge", "set"] = "merge"
    horizon_days: int = DEFAULT_HORIZON_DAYS


def _today_ist_str() -> str:
    """Return current calendar date string in IST."""
    return datetime.now(IST).strftime("%Y-%m-%d")


def _load_stored_portfolio() -> dict[str, Any]:
    """Read and normalize stored portfolio JSON from disk safely."""
    empty: dict[str, Any] = {
        "updated_at": None,
        "money_on_hold": 0.0,
        "positions": [],
    }
    with _PORTFOLIO_LOCK:
        if not STORED_PORTFOLIO_PATH.exists() or STORED_PORTFOLIO_PATH.stat().st_size == 0:
            return empty
        try:
            raw = json.loads(STORED_PORTFOLIO_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return empty

    if not isinstance(raw, dict):
        return empty

    normalized_positions: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw.get("positions", []):
        if not isinstance(item, dict):
            continue
        t = str(item.get("ticker", "")).strip().upper()
        try:
            qty = int(item.get("shares", 0))
            avg_px = float(item.get("avg_buy_price", 0.0))
        except (TypeError, ValueError):
            continue
        if not t or qty <= 0 or avg_px < 0.0 or t in seen:
            continue
        seen.add(t)
        raw_date = str(item.get("buy_date") or "").strip() or _today_ist_str()
        normalized_positions.append(
            {
                "ticker": t,
                "shares": qty,
                "avg_buy_price": round(avg_px, 2),
                "buy_date": raw_date,
            }
        )

    try:
        cash = max(0.0, float(raw.get("money_on_hold", 0.0)))
    except (TypeError, ValueError):
        cash = 0.0

    return {
        "updated_at": raw.get("updated_at"),
        "money_on_hold": round(cash, 2),
        "positions": normalized_positions,
    }


def _save_stored_portfolio(data: dict[str, Any]) -> dict[str, Any]:
    """Atomically persist stored portfolio JSON to disk."""
    clean_payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "money_on_hold": round(max(0.0, float(data.get("money_on_hold", 0.0))), 2),
        "positions": [
            {
                "ticker": str(pos["ticker"]).strip().upper(),
                "shares": int(pos["shares"]),
                "avg_buy_price": round(float(pos["avg_buy_price"]), 2),
                "buy_date": str(pos.get("buy_date") or _today_ist_str()).strip(),
            }
            for pos in data.get("positions", [])
            if int(pos.get("shares", 0)) > 0
        ],
    }
    with _PORTFOLIO_LOCK:
        STORED_PORTFOLIO_PATH.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(STORED_PORTFOLIO_PATH.parent),
            delete=False,
            suffix=".tmp",
        ) as tmp_file:
            json.dump(clean_payload, tmp_file, indent=2, ensure_ascii=False, allow_nan=False)
            tmp_path = Path(tmp_file.name)
        tmp_path.replace(STORED_PORTFOLIO_PATH)
    return clean_payload


def _build_stored_portfolio_summary(horizon_days: int = DEFAULT_HORIZON_DAYS) -> dict[str, Any]:
    """Enrich stored holdings with live market prices, rebalance flags, and horizon forecasts."""
    clamped_horizon = max(MIN_HORIZON_DAYS, min(MAX_HORIZON_DAYS, int(horizon_days)))
    stored = _load_stored_portfolio()
    positions_raw: list[dict[str, Any]] = stored["positions"]
    money_on_hold = round(max(0.0, float(stored["money_on_hold"])), 2)

    cache = _ensure_cache()
    results: list[dict[str, Any]] = cache["results"]
    market_stats: dict[str, dict[str, Any]] = cache["market_stats"]
    nifty_details: dict[str, Any] = cache["nifty_details"]
    below_sma200 = bool(nifty_details.get("below_sma200", False))
    nifty_regime = str(nifty_details.get("state", "BULL"))

    if not positions_raw:
        return {
            "has_positions": False,
            "updated_at": stored.get("updated_at"),
            "horizon_days": clamped_horizon,
            "risk_profile": _horizon_risk_profile(clamped_horizon),
            "nifty_regime": nifty_regime,
            "below_sma200": below_sma200,
            "total_invested": 0.0,
            "total_current_value": 0.0,
            "money_on_hold": money_on_hold,
            "total_portfolio_value": money_on_hold,
            "unrealized_pnl": 0.0,
            "unrealized_pnl_pct": 0.0,
            "estimated_net_pnl": 0.0,
            "expected_portfolio_value": money_on_hold,
            "expected_pnl": 0.0,
            "expected_pnl_pct": 0.0,
            "expected_range_low": money_on_hold,
            "expected_range_high": money_on_hold,
            "action_counts": {"EXIT": 0, "TRIM": 0, "ADD": 0, "HOLD": 0},
            "positions": [],
        }

    row_by_ticker = {
        str(row["ticker"]).strip().upper(): row
        for row in results
        if row.get("ticker")
    }

    preliminary: list[dict[str, Any]] = []
    raw_total_invested = 0.0
    raw_total_current = 0.0

    for pos in positions_raw:
        ticker = pos["ticker"]
        shares = int(pos["shares"])
        avg_buy_price = float(pos["avg_buy_price"])
        row = row_by_ticker.get(ticker, {})
        watchlist_info = settings.SURVEYOR_WATCHLIST.get(ticker, {})
        name = str(row.get("company_name") or watchlist_info.get("name") or ticker)
        sector = str(row.get("sector") or watchlist_info.get("sector") or "Unknown")
        signal = str(row.get("signal", "NEUTRAL"))
        tech_score = float(row.get("technical_score", 50.0))

        stats = market_stats.get(ticker)
        if not stats or stats.get("close") is None:
            fallback_df = _load_raw_ohlcv(ticker)
            fallback_stats = _extract_market_stats(fallback_df)
            if fallback_stats.get("close") is not None:
                stats = fallback_stats
            else:
                stats = stats or {}

        close_val = stats.get("close") or _to_clean_float(row.get("close")) or avg_buy_price
        close_price = float(close_val)
        invested_exact = shares * avg_buy_price
        current_exact = shares * close_price
        raw_total_invested += invested_exact
        raw_total_current += current_exact

        preliminary.append(
            {
                "ticker": ticker,
                "name": name,
                "sector": sector,
                "signal": signal,
                "shares": shares,
                "avg_buy_price": round(avg_buy_price, 2),
                "buy_date": pos["buy_date"],
                "close_price": round(close_price, 2),
                "invested_exact": invested_exact,
                "current_exact": current_exact,
                "tech_score": tech_score,
                "stats": stats,
            }
        )

    raw_total_portfolio = raw_total_current + money_on_hold
    target_weight_by_ticker: dict[str, float] = {}
    if raw_total_portfolio > 0.0:
        target_payload = _build_allocation_payload(
            cache=cache,
            capital=raw_total_portfolio,
            mode="optimal",
            horizon=clamped_horizon,
        )
        target_weight_by_ticker = {
            item["ticker"]: float(item["target_weight_pct"])
            for item in target_payload["allocations"]
        }

    band_pct = REBALANCE_DRIFT_BAND * 100.0
    time_scale = math.sqrt(clamped_horizon / 252.0)
    raw_expected_pnl_total = 0.0
    half_sigma_band = 0.0
    action_counts = {"EXIT": 0, "TRIM": 0, "ADD": 0, "HOLD": 0}
    enriched_positions: list[dict[str, Any]] = []

    for item in preliminary:
        invested_exact = item["invested_exact"]
        current_exact = item["current_exact"]
        pnl_exact = current_exact - invested_exact
        pnl_pct = (
            ((item["close_price"] / item["avg_buy_price"]) - 1.0) * 100.0
            if item["avg_buy_price"] > 0.0
            else 0.0
        )

        cur_w_pct = (
            (current_exact / raw_total_portfolio) * 100.0
            if raw_total_portfolio > 0.0
            else 0.0
        )
        tgt_w_pct = target_weight_by_ticker.get(item["ticker"], 0.0)
        sig = item["signal"]

        if sig == "BEARISH" or below_sma200:
            action = "EXIT"
        elif cur_w_pct - tgt_w_pct > band_pct + 1e-9:
            action = "TRIM"
        elif tgt_w_pct - cur_w_pct > band_pct + 1e-9:
            action = "ADD"
        else:
            action = "HOLD"
        action_counts[action] += 1

        exp_ret = _probability_weighted_return(
            stats=item["stats"],
            tech_score=item["tech_score"],
            horizon_days=clamped_horizon,
        )
        vol_20d = float(item["stats"].get("vol_20d") or 0.0)
        pos_exp_pnl = current_exact * exp_ret
        pos_exp_val = current_exact + pos_exp_pnl
        pos_exp_pct = exp_ret * 100.0
        raw_expected_pnl_total += pos_exp_pnl
        half_sigma_band += 0.5 * current_exact * vol_20d * time_scale

        enriched_positions.append(
            {
                "ticker": item["ticker"],
                "name": item["name"],
                "sector": item["sector"],
                "signal": sig,
                "shares": item["shares"],
                "avg_buy_price": item["avg_buy_price"],
                "buy_date": item["buy_date"],
                "close_price": item["close_price"],
                "invested_value": round(invested_exact, 2),
                "current_value": round(current_exact, 2),
                "unrealized_pnl": round(pnl_exact, 2),
                "unrealized_pnl_pct": round(pnl_pct, 2),
                "current_weight_pct": round(cur_w_pct, 2),
                "target_weight_pct": round(tgt_w_pct, 2),
                "rebalance_action": action,
                "expected_value": round(pos_exp_val, 2),
                "expected_pnl": round(pos_exp_pnl, 2),
                "expected_pnl_pct": round(pos_exp_pct, 2),
            }
        )

    raw_unrealized_pnl = raw_total_current - raw_total_invested
    unrealized_pnl_pct = (
        (raw_unrealized_pnl / raw_total_invested) * 100.0
        if raw_total_invested > 0.0
        else 0.0
    )
    sell_stt = raw_total_current * DELIVERY_SELL_STT_RATE
    taxable_gain = max(0.0, raw_unrealized_pnl - sell_stt)
    estimated_net_pnl = raw_unrealized_pnl - sell_stt - (taxable_gain * STCG_TAX_RATE)

    expected_portfolio_value = raw_total_portfolio + raw_expected_pnl_total
    expected_pnl_pct = (
        (raw_expected_pnl_total / raw_total_portfolio) * 100.0
        if raw_total_portfolio > 0.0
        else 0.0
    )
    expected_range_low = max(0.0, expected_portfolio_value - half_sigma_band)
    expected_range_high = max(0.0, expected_portfolio_value + half_sigma_band)

    return {
        "has_positions": True,
        "updated_at": stored.get("updated_at"),
        "horizon_days": clamped_horizon,
        "risk_profile": _horizon_risk_profile(clamped_horizon),
        "nifty_regime": nifty_regime,
        "below_sma200": below_sma200,
        "total_invested": round(raw_total_invested, 2),
        "total_current_value": round(raw_total_current, 2),
        "money_on_hold": money_on_hold,
        "total_portfolio_value": round(raw_total_portfolio, 2),
        "unrealized_pnl": round(raw_unrealized_pnl, 2),
        "unrealized_pnl_pct": round(unrealized_pnl_pct, 2),
        "estimated_net_pnl": round(estimated_net_pnl, 2),
        "expected_portfolio_value": round(expected_portfolio_value, 2),
        "expected_pnl": round(raw_expected_pnl_total, 2),
        "expected_pnl_pct": round(expected_pnl_pct, 2),
        "expected_range_low": round(expected_range_low, 2),
        "expected_range_high": round(expected_range_high, 2),
        "action_counts": action_counts,
        "positions": enriched_positions,
    }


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


@app.get("/api/portfolio")
def get_stored_portfolio(
    horizon_days: int = Query(DEFAULT_HORIZON_DAYS),
) -> dict[str, Any]:
    """Return locally stored portfolio enriched with live P&L, rebalance, and projections."""
    return _build_stored_portfolio_summary(horizon_days=horizon_days)


@app.post("/api/portfolio/commit")
def commit_stored_portfolio(payload: CommitPortfolioRequest) -> dict[str, Any]:
    """Save generated allocations to local portfolio storage by replace or merge."""
    cache = _ensure_cache()
    market_stats: dict[str, dict[str, Any]] = cache["market_stats"]
    results_map = {
        str(r["ticker"]).strip().upper(): r
        for r in cache["results"]
        if r.get("ticker")
    }
    today_str = _today_ist_str()

    def resolve_price(t_sym: str, submitted: float) -> float:
        live_close = (market_stats.get(t_sym) or {}).get("close")
        if live_close is None:
            live_close = _to_clean_float((results_map.get(t_sym) or {}).get("close"))
        if live_close is not None and float(live_close) > 0.0:
            return float(live_close)
        return float(submitted)

    if payload.mode == "replace":
        next_positions: list[dict[str, Any]] = []
        by_ticker: dict[str, dict[str, Any]] = {}
        for item in payload.positions:
            t = item.ticker.strip().upper()
            if not t or item.shares <= 0:
                continue
            px = resolve_price(t, item.price)
            if px <= 0.0:
                continue
            if t in by_ticker:
                existing = by_ticker[t]
                old_q = int(existing["shares"])
                new_q = old_q + int(item.shares)
                existing["avg_buy_price"] = round(
                    ((old_q * existing["avg_buy_price"]) + (int(item.shares) * px))
                    / new_q,
                    2,
                )
                existing["shares"] = new_q
            else:
                entry = {
                    "ticker": t,
                    "shares": int(item.shares),
                    "avg_buy_price": round(px, 2),
                    "buy_date": today_str,
                }
                by_ticker[t] = entry
                next_positions.append(entry)

        _save_stored_portfolio(
            {
                "money_on_hold": round(max(0.0, float(payload.money_on_hold)), 2),
                "positions": next_positions,
            }
        )
    else:
        existing_data = _load_stored_portfolio()
        merged_positions = list(existing_data["positions"])
        by_ticker = {pos["ticker"]: pos for pos in merged_positions}

        for item in payload.positions:
            t = item.ticker.strip().upper()
            if not t or item.shares <= 0:
                continue
            px = resolve_price(t, item.price)
            if px <= 0.0:
                continue
            if t in by_ticker:
                pos = by_ticker[t]
                old_q = int(pos["shares"])
                add_q = int(item.shares)
                total_q = old_q + add_q
                pos["avg_buy_price"] = round(
                    ((old_q * float(pos["avg_buy_price"])) + (add_q * px)) / total_q,
                    2,
                )
                pos["shares"] = total_q
            else:
                entry = {
                    "ticker": t,
                    "shares": int(item.shares),
                    "avg_buy_price": round(px, 2),
                    "buy_date": today_str,
                }
                by_ticker[t] = entry
                merged_positions.append(entry)

        updated_cash = round(
            float(existing_data["money_on_hold"]) + max(0.0, float(payload.money_on_hold)),
            2,
        )
        _save_stored_portfolio(
            {
                "money_on_hold": updated_cash,
                "positions": merged_positions,
            }
        )

    return _build_stored_portfolio_summary(horizon_days=payload.horizon_days)


@app.post("/api/portfolio/position")
def upsert_stored_position(payload: StorePositionRequest) -> dict[str, Any]:
    """Add or update an individual holding in local stored portfolio JSON."""
    t = payload.ticker.strip().upper()
    if not t:
        raise HTTPException(status_code=422, detail="Valid ticker symbol is required.")

    existing_data = _load_stored_portfolio()
    positions = list(existing_data["positions"])
    buy_date = (payload.buy_date or "").strip() or _today_ist_str()

    matched = next((pos for pos in positions if pos["ticker"] == t), None)
    if matched is None:
        positions.append(
            {
                "ticker": t,
                "shares": int(payload.shares),
                "avg_buy_price": round(float(payload.avg_buy_price), 2),
                "buy_date": buy_date,
            }
        )
    elif payload.action == "set":
        matched["shares"] = int(payload.shares)
        matched["avg_buy_price"] = round(float(payload.avg_buy_price), 2)
        matched["buy_date"] = buy_date
    else:
        old_q = int(matched["shares"])
        add_q = int(payload.shares)
        total_q = old_q + add_q
        matched["avg_buy_price"] = round(
            ((old_q * float(matched["avg_buy_price"])) + (add_q * float(payload.avg_buy_price)))
            / total_q,
            2,
        )
        matched["shares"] = total_q
        matched["buy_date"] = buy_date

    next_cash = (
        round(float(payload.money_on_hold), 2)
        if payload.money_on_hold is not None
        else float(existing_data["money_on_hold"])
    )
    _save_stored_portfolio({"money_on_hold": next_cash, "positions": positions})
    return _build_stored_portfolio_summary(horizon_days=payload.horizon_days)


@app.delete("/api/portfolio/position/{ticker}")
def delete_stored_position(
    ticker: str,
    horizon_days: int = Query(DEFAULT_HORIZON_DAYS),
) -> dict[str, Any]:
    """Remove a sold ticker position from local stored portfolio JSON."""
    norm_t = ticker.strip().upper()
    existing_data = _load_stored_portfolio()
    remaining = [pos for pos in existing_data["positions"] if pos["ticker"] != norm_t]
    if len(remaining) == len(existing_data["positions"]):
        raise HTTPException(status_code=404, detail=f"Position {norm_t} not found.")

    _save_stored_portfolio(
        {
            "money_on_hold": existing_data["money_on_hold"],
            "positions": remaining,
        }
    )
    return _build_stored_portfolio_summary(horizon_days=horizon_days)


@app.delete("/api/portfolio")
def clear_stored_portfolio(
    horizon_days: int = Query(DEFAULT_HORIZON_DAYS),
) -> dict[str, Any]:
    """Clear all stored positions and reset Money on Hold to zero."""
    _save_stored_portfolio({"money_on_hold": 0.0, "positions": []})
    return _build_stored_portfolio_summary(horizon_days=horizon_days)
