"""FastAPI server exposing Model 1 (Company Surveyor) live sizing and projections."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import pandas as pd
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings
from src.features.company_features import _to_clean_float
from src.ingestion.company_data import (
    fetch_and_save_company_news,
    fetch_and_save_fundamentals,
    fetch_and_save_ohlcv,
)
from src.models.surveyor import (
    BEAR_REGIME_CAPITAL_CAP,
    MAX_STOCK_WEIGHT,
    CompanySurveyor,
    _compute_annualized_vol_20d,
    _compute_inverse_vol_weights,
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
REFRESH_INTERVAL_SECONDS = 180

AllocationMode = Literal["optimal", "inv_vol_nifty_cap", "equal_weight"]

refresh_lock = asyncio.Lock()
_CACHE_LOCK = threading.Lock()
_STATUS_LOCK = threading.Lock()
_SURVEYOR_INIT_LOCK = threading.Lock()
_FULL_REFRESH_THREAD_LOCK = threading.Lock()
_SCAN_CACHE: dict[str, Any] = {}
_SURVEYOR_SINGLETON: CompanySurveyor | None = None
_REFRESH_STATUS: dict[str, Any] = {
    "updated_at": None,
    "is_refreshing": False,
}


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


def _extract_market_stats(ohlcv_df: pd.DataFrame) -> dict[str, float | None]:
    """Compute close, 20d vol, and conditional up/down 10d and 20d forward returns."""
    empty_stats: dict[str, float | None] = {
        "close": None,
        "vol_20d": None,
        "mu_up_10d": 0.0,
        "mu_down_10d": 0.0,
        "mu_up_20d": 0.0,
        "mu_down_20d": 0.0,
    }
    if ohlcv_df is None or ohlcv_df.empty or "Close" not in ohlcv_df.columns:
        return empty_stats

    close_series = pd.to_numeric(ohlcv_df["Close"], errors="coerce").dropna().astype(float)
    if close_series.empty:
        return empty_stats

    latest_close = float(close_series.iloc[-1])
    vol_20d = _compute_annualized_vol_20d(ohlcv_df)

    fwd_10d = ((close_series.shift(-10) / close_series) - 1.0).dropna()
    fwd_20d = ((close_series.shift(-20) / close_series) - 1.0).dropna()

    pos_10d = fwd_10d[fwd_10d > 0.0]
    neg_10d = fwd_10d[fwd_10d <= 0.0]
    pos_20d = fwd_20d[fwd_20d > 0.0]
    neg_20d = fwd_20d[fwd_20d <= 0.0]

    return {
        "close": latest_close,
        "vol_20d": vol_20d,
        "mu_up_10d": float(pos_10d.mean()) if not pos_10d.empty else 0.0,
        "mu_down_10d": float(neg_10d.mean()) if not neg_10d.empty else 0.0,
        "mu_up_20d": float(pos_20d.mean()) if not pos_20d.empty else 0.0,
        "mu_down_20d": float(neg_20d.mean()) if not neg_20d.empty else 0.0,
    }


def _probability_weighted_return(
    stats: dict[str, float | None],
    tech_score: float,
    horizon_days: int,
) -> float:
    """Compute SVM_RBF probability-weighted forward expected return."""
    p = max(0.0, min(1.0, float(tech_score) / 100.0))
    suffix = "10d" if horizon_days == 10 else "20d"
    mu_up = float(stats.get(f"mu_up_{suffix}") or 0.0)
    mu_down = float(stats.get(f"mu_down_{suffix}") or 0.0)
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
    dict[str, dict[str, float | None]],
    pd.DataFrame | None,
]:
    """Load watchlist OHLCV files, compute per-ticker market stats, and fetch ^NSEI once."""
    tickers = list(settings.SURVEYOR_WATCHLIST.keys())
    ohlcv_by_ticker: dict[str, pd.DataFrame] = {}
    market_stats: dict[str, dict[str, float | None]] = {}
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
    dict[str, dict[str, float | None]],
    pd.DataFrame,
    dict[str, Any],
]:
    """Fetch fresh yfinance prices and Google News RSS for all tickers before committing to disk."""
    company_dir = Path(settings.COMPANY_DATA_DIR)
    company_dir.mkdir(parents=True, exist_ok=True)

    ohlcv_by_ticker: dict[str, pd.DataFrame] = {}
    market_stats: dict[str, dict[str, float | None]] = {}
    staged_writes: list[tuple[Path, str]] = []
    min_dates: list[pd.Timestamp] = []
    max_dates: list[pd.Timestamp] = []

    with tempfile.TemporaryDirectory() as tmp_dir_name:
        staging_dir = Path(tmp_dir_name)
        for ticker in tickers:
            ohlcv_rows = fetch_and_save_ohlcv(
                ticker, period="5y", output_dir=staging_dir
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


def _compute_horizon_projection(
    capital: float,
    allocations: list[dict[str, Any]],
    market_stats: dict[str, dict[str, float | None]],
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


def _compute_capped_weights(
    raw_weights: dict[str, float],
    max_weight: float,
) -> dict[str, float]:
    """Normalize positive raw scores to sum to 1.0 with iterative proportional cap."""
    positive = {t: float(w) for t, w in raw_weights.items() if w > 0.0}
    total_raw = sum(positive.values())
    if total_raw <= 0.0:
        return {}

    raw_norm = {t: val / total_raw for t, val in positive.items()}
    if len(raw_norm) * max_weight < 1.0 - 1e-12:
        return {t: min(w, max_weight) for t, w in raw_norm.items()}

    weights = dict(raw_norm)
    capped: set[str] = set()
    while True:
        over_cap = [
            t
            for t in weights
            if t not in capped and weights[t] > max_weight + 1e-12
        ]
        if not over_cap:
            break
        for t in over_cap:
            weights[t] = max_weight
            capped.add(t)
        uncapped = [t for t in weights if t not in capped]
        if not uncapped:
            break
        remaining_budget = max(0.0, 1.0 - len(capped) * max_weight)
        uncapped_raw_sum = sum(raw_norm[t] for t in uncapped)
        if uncapped_raw_sum <= 0.0:
            break
        for t in uncapped:
            weights[t] = (raw_norm[t] / uncapped_raw_sum) * remaining_budget
    return weights


def _allocate_two_phase_shares(
    ordered_pool: list[dict[str, Any]],
    target_rupees_list: list[float],
    deployable_capital: float,
) -> list[int]:
    """Allocate whole shares across unique stocks first before buying repeat shares."""
    n = len(ordered_pool)
    shares_list = [0] * n
    current_invested = [0.0] * n
    if n == 0 or deployable_capital <= 0.0:
        return shares_list

    remaining_cash = deployable_capital
    for idx, item in enumerate(ordered_pool):
        close_price = item["close"]
        if close_price <= remaining_cash + 1e-9:
            shares_list[idx] = 1
            current_invested[idx] = close_price
            remaining_cash = max(0.0, deployable_capital - sum(current_invested))

    while remaining_cash > 0.0:
        affordable = [
            idx
            for idx, item in enumerate(ordered_pool)
            if item["close"] <= remaining_cash + 1e-9
        ]
        if not affordable:
            break

        unbought = [idx for idx in affordable if shares_list[idx] == 0]
        if unbought:
            chosen_idx = max(
                unbought,
                key=lambda idx: ordered_pool[idx]["conviction"],
            )
        else:
            chosen_idx = max(
                affordable,
                key=lambda idx: (
                    target_rupees_list[idx] - current_invested[idx],
                    ordered_pool[idx]["conviction"],
                ),
            )

        added_price = ordered_pool[chosen_idx]["close"]
        shares_list[chosen_idx] += 1
        current_invested[chosen_idx] += added_price
        remaining_cash = max(0.0, deployable_capital - sum(current_invested))

    return shares_list


def _build_allocation_payload(
    cache: dict[str, Any],
    capital: float,
    mode: AllocationMode,
) -> dict[str, Any]:
    """Compute conviction-ranked 2-phase whole-share allocation and projections."""
    results: list[dict[str, Any]] = cache["results"]
    market_stats: dict[str, dict[str, float | None]] = cache["market_stats"]
    nifty_details: dict[str, Any] = cache["nifty_details"]
    nifty_regime = str(nifty_details.get("state", "BULL"))
    below_sma200 = bool(nifty_details.get("below_sma200", False))

    cap_factor = (
        BEAR_REGIME_CAPITAL_CAP
        if (mode == "inv_vol_nifty_cap" and below_sma200)
        else 1.0
    )
    deployable_capital = capital * cap_factor

    candidates: list[dict[str, Any]] = []
    for row in results:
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
        final_score = float(row.get("surveyor_score", 50.0))
        exp_ret_20d = _probability_weighted_return(
            stats=stats,
            tech_score=tech_score,
            horizon_days=20,
        )
        effective_vol = clean_vol if clean_vol is not None else 0.25
        conviction = (
            max(exp_ret_20d, 0.001) * (final_score / 100.0)
        ) / max(effective_vol, 0.05)

        candidates.append(
            {
                "row": row,
                "ticker": ticker,
                "close": close_price,
                "vol_20d": clean_vol,
                "final_score": final_score,
                "exp_ret_20d": exp_ret_20d,
                "conviction": conviction,
            }
        )

    eligible_pool = (
        [c for c in candidates if c["vol_20d"] is not None]
        if mode == "inv_vol_nifty_cap"
        else candidates
    )

    qualifying = [
        c
        for c in eligible_pool
        if c["row"].get("signal") == "BULLISH" and c["exp_ret_20d"] > 0.0
    ]
    qualifying.sort(key=lambda c: c["conviction"], reverse=True)

    if len(qualifying) < MIN_SELECTED_STOCKS:
        chosen_tickers = {c["ticker"] for c in qualifying}
        backfill_pool = [c for c in eligible_pool if c["ticker"] not in chosen_tickers]
        backfill_pool.sort(
            key=lambda c: (
                1 if c["exp_ret_20d"] > 0.0 else 0,
                c["final_score"],
                c["conviction"],
            ),
            reverse=True,
        )
        needed = MIN_SELECTED_STOCKS - len(qualifying)
        qualifying.extend(backfill_pool[:needed])

    target_weights: dict[str, float] = {}
    if qualifying and capital > 0.0:
        if mode == "optimal":
            raw_convictions = {c["ticker"]: c["conviction"] for c in qualifying}
            target_weights = _compute_capped_weights(
                raw_convictions, max_weight=OPTIMAL_MAX_STOCK_WEIGHT
            )
        elif mode == "inv_vol_nifty_cap":
            vols_map = {
                c["ticker"]: float(c["vol_20d"])
                for c in qualifying
                if c["vol_20d"] is not None and c["vol_20d"] > 0.0
            }
            sleeve_weights = _compute_inverse_vol_weights(vols_map)
            target_weights = {
                t: w * cap_factor for t, w in sleeve_weights.items()
            }
        else:
            per_stock = min(1.0 / len(qualifying), MAX_STOCK_WEIGHT)
            target_weights = {c["ticker"]: per_stock for c in qualifying}

    ordered_pool = sorted(
        qualifying,
        key=lambda c: (
            target_weights.get(c["ticker"], 0.0),
            c["conviction"],
        ),
        reverse=True,
    )

    target_rupees_list = [
        capital * target_weights.get(c["ticker"], 0.0) for c in ordered_pool
    ]
    shares_list = _allocate_two_phase_shares(
        ordered_pool=ordered_pool,
        target_rupees_list=target_rupees_list,
        deployable_capital=deployable_capital,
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
        actual_weight_pct = round((invested / capital) * 100.0, 2) if capital > 0.0 else 0.0

        alloc_entry = {
            "ticker": ticker,
            "company_name": str(row.get("company_name", ticker)),
            "sector": str(row.get("sector", "Unknown")),
            "signal": str(row.get("signal", "NEUTRAL")),
            "technical_score": float(row.get("technical_score", 50.0)),
            "technical_regime": str(row.get("technical_regime", "BEAR")),
            "fundamental_score": float(row.get("fundamental_score", 50.0)),
            "sentiment_score": float(row.get("sentiment_score", 50.0)),
            "surveyor_score": float(row.get("surveyor_score", 50.0)),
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
    money_on_hold = round(max(0.0, capital - total_deployed), 2)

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
                "technical_score": round(float(row.get("technical_score", 50.0)), 2),
                "technical_regime": str(row.get("technical_regime", "BEAR")),
                "fundamental_score": round(float(row.get("fundamental_score", 50.0)), 2),
                "sentiment_score": round(float(row.get("sentiment_score", 50.0)), 2),
                "surveyor_score": round(float(row.get("surveyor_score", 50.0)), 2),
                "close": round(float(close_val), 2) if close_val is not None else None,
                "vol_20d_pct": round(float(vol_20d) * 100.0, 2) if vol_20d is not None else None,
                "weight_pct": alloc_entry["weight_pct"] if alloc_entry else 0.0,
                "shares": int(alloc_entry["shares"]) if alloc_entry else 0,
                "invested": alloc_entry["invested"] if alloc_entry else 0.0,
            }
        )

    projections = {
        "days_10": _compute_horizon_projection(capital, allocations, market_stats, 10),
        "days_20": _compute_horizon_projection(capital, allocations, market_stats, 20),
    }

    return {
        "nifty_regime": nifty_regime,
        "nifty_details": {
            **nifty_details,
            "cap_factor": cap_factor,
        },
        "capital": round(capital, 2),
        "deployed": total_deployed,
        "money_on_hold": money_on_hold,
        "cash": money_on_hold,
        "mode": mode,
        "allocations": allocations,
        "all_signals": all_signals,
        "projections": projections,
        "last_updated_utc": cache.get("updated_at") or cache.get("refreshed_at_utc"),
    }


async def background_refresh_loop() -> None:
    """Periodically fetch fresh prices, news, and FinBERT/SVM signals in background."""
    while True:
        try:
            async with refresh_lock:
                await asyncio.to_thread(run_full_refresh)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Background market refresh failed: %s", exc)
        await asyncio.sleep(REFRESH_INTERVAL_SECONDS)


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
    """Return latest refresh timestamp, in-progress state, and polling interval."""
    with _STATUS_LOCK:
        updated_at = _REFRESH_STATUS["updated_at"]
        is_refreshing = bool(_REFRESH_STATUS["is_refreshing"])
    return {
        "updated_at": updated_at,
        "is_refreshing": is_refreshing,
        "interval_seconds": REFRESH_INTERVAL_SECONDS,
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


@app.get("/api/allocate")
def allocate_portfolio(
    capital: float = Query(100000.0, ge=0.0),
    mode: AllocationMode = Query("optimal"),
) -> dict[str, Any]:
    """Calculate instant portfolio share allocations and 10d/20d return projections."""
    cache = _ensure_cache()
    return _build_allocation_payload(cache=cache, capital=capital, mode=mode)
