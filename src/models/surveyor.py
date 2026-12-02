"""Model 1 (Company Surveyor): SVM_RBF + Nifty 50 engine, sizing, and replay validation."""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yfinance as yf
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from transformers import pipeline

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings
from config.settings import BEARISH_THRESHOLD, BULLISH_THRESHOLD, SVM_ROLLING_WINDOW
from src.features.company_features import (
    INDICATOR_KEYS,
    _to_clean_float,
    compute_technical_features,
    score_fundamentals,
)

FINBERT_MODEL_NAME = "ProsusAI/finbert"
DEFAULT_FINBERT_BATCH_SIZE = 16
NIFTY_TICKER = "^NSEI"
NIFTY_WARMUP_CALENDAR_DAYS = 365
LABEL_BUFFER_DAYS = 20
MAX_TRAIN_ROWS = SVM_ROLLING_WINDOW
MIN_TRAIN_ROWS = 20
BULL_THRESHOLD = BULLISH_THRESHOLD * 100.0
BEAR_THRESHOLD = BEARISH_THRESHOLD * 100.0
MAX_STOCK_WEIGHT = 0.25
MIN_FULL_ALLOCATION_STOCKS = 4
BEAR_REGIME_CAPITAL_CAP = 0.50
TRANSACTION_COST_RATE = 0.002
HISTORICAL_NEWS_MAX_ITEMS = 10
HISTORICAL_NEWS_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

ML_FEATURE_COLUMNS: list[str] = [
    "close_to_sma20",
    "close_to_sma50",
    "close_to_sma200",
    "sma50_to_sma200",
    "rsi_14",
    "macd_hist",
    "bb_pct",
    "atr_pct",
    "vol_ratio",
    "return_5d",
    "return_20d",
    "nifty_ret_20d",
    "nifty_dist_sma50",
    "nifty_dist_sma200",
    "nifty_vol_20d",
    "rel_strength_20d",
    "rel_strength_60d",
]


def _assign_signal(surveyor_score: float) -> str:
    """Map composite surveyor_score onto BULLISH, NEUTRAL, or BEARISH."""
    if surveyor_score >= 60.0:
        return "BULLISH"
    if surveyor_score >= 40.0:
        return "NEUTRAL"
    return "BEARISH"


def _normalize_date_index(idx: pd.Index) -> pd.DatetimeIndex:
    """Convert index entries to tz-naive midnight timestamps preserving calendar date."""
    if isinstance(idx, pd.DatetimeIndex):
        dt_idx = idx.tz_localize(None) if idx.tz is not None else idx
        return dt_idx.normalize()
    return pd.DatetimeIndex([pd.Timestamp(val).date() for val in idx])


def _load_raw_ohlcv(ticker: str) -> pd.DataFrame:
    """Load daily OHLCV DataFrame for a normalized ticker if CSV exists and is non-empty."""
    ohlcv_path = Path(settings.COMPANY_DATA_DIR) / f"{ticker}_ohlcv.csv"
    if not ohlcv_path.exists() or ohlcv_path.stat().st_size == 0:
        return pd.DataFrame()
    raw_df = pd.read_csv(ohlcv_path, index_col=0, parse_dates=True)
    return raw_df if not raw_df.empty else pd.DataFrame()


def _fetch_historical_news(
    company_or_ticker: str,
    decision_date: pd.Timestamp,
    max_items: int = HISTORICAL_NEWS_MAX_ITEMS,
) -> pd.DataFrame:
    """Fetch date-bounded Google News RSS headlines strictly at or before decision_date."""
    decision_day = decision_date.date()
    after_str = (decision_day - timedelta(days=7)).strftime("%Y-%m-%d")
    before_str = (decision_day + timedelta(days=1)).strftime("%Y-%m-%d")
    encoded_term = urllib.parse.quote_plus(company_or_ticker)
    rss_url = (
        f"https://news.google.com/rss/search?q={encoded_term}"
        f"+after:{after_str}+before:{before_str}&hl=en-IN&gl=IN&ceid=IN:en"
    )

    try:
        req = urllib.request.Request(
            rss_url,
            headers={"User-Agent": HISTORICAL_NEWS_USER_AGENT},
        )
        with urllib.request.urlopen(
            req, timeout=settings.REQUEST_TIMEOUT_SECONDS
        ) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
    except Exception:
        return pd.DataFrame(columns=["title", "published"])

    candidates: list[tuple[datetime, str]] = []
    seen_titles: set[str] = set()

    for item in root.findall(".//item"):
        raw_title = (item.findtext("title") or "").strip()
        raw_pub_date = (item.findtext("pubDate") or "").strip()
        if not raw_title or not raw_pub_date:
            continue
        try:
            pub_dt = parsedate_to_datetime(raw_pub_date)
        except (TypeError, ValueError):
            continue
        if pub_dt is None or pub_dt.date() > decision_day:
            continue

        sort_dt = (
            pub_dt.astimezone(timezone.utc)
            if pub_dt.tzinfo is not None
            else pub_dt.replace(tzinfo=timezone.utc)
        )
        clean_title = " ".join(raw_title.split())
        dedup_key = clean_title.lower()
        if not clean_title or dedup_key in seen_titles:
            continue
        seen_titles.add(dedup_key)
        candidates.append((sort_dt, clean_title))

    candidates.sort(key=lambda pair: pair[0], reverse=True)
    rows = [
        {"title": title, "published": dt.isoformat()}
        for dt, title in candidates[:max_items]
    ]
    return pd.DataFrame(rows)


def _fetch_nifty_raw(
    earliest_date: pd.Timestamp,
    latest_date: pd.Timestamp,
) -> pd.DataFrame:
    """Fetch ^NSEI daily OHLCV DataFrame once covering earliest_date with warmup buffer."""
    buffer_start = earliest_date - timedelta(days=NIFTY_WARMUP_CALENDAR_DAYS)
    fetch_end = latest_date + timedelta(days=3)

    nifty_raw = yf.download(
        NIFTY_TICKER,
        start=buffer_start.strftime("%Y-%m-%d"),
        end=fetch_end.strftime("%Y-%m-%d"),
        progress=False,
        auto_adjust=True,
    )
    if nifty_raw is None or nifty_raw.empty:
        raise RuntimeError(
            f"Failed to fetch {NIFTY_TICKER} daily OHLCV data via yfinance."
        )

    if isinstance(nifty_raw.columns, pd.MultiIndex):
        lvl0 = nifty_raw.columns.get_level_values(0)
        if "Close" in lvl0:
            nifty_raw.columns = lvl0
        elif (
            nifty_raw.columns.nlevels > 1
            and "Close" in nifty_raw.columns.get_level_values(1)
        ):
            nifty_raw.columns = nifty_raw.columns.get_level_values(1)
        else:
            nifty_raw.columns = lvl0
        nifty_raw = nifty_raw.loc[:, ~nifty_raw.columns.duplicated()]

    if "Close" not in nifty_raw.columns:
        raise RuntimeError(f"Downloaded {NIFTY_TICKER} DataFrame lacks 'Close' column.")

    nifty_raw = nifty_raw.copy()
    nifty_raw.index = _normalize_date_index(nifty_raw.index)
    nifty_raw = nifty_raw[~nifty_raw.index.duplicated(keep="last")].sort_index()
    nifty_raw = nifty_raw.loc[nifty_raw.index <= latest_date]
    if nifty_raw.empty:
        raise RuntimeError(
            f"No {NIFTY_TICKER} rows found on or before {latest_date.strftime('%Y-%m-%d')}."
        )
    return nifty_raw


def _compute_nifty_features(nifty_raw: pd.DataFrame) -> pd.DataFrame:
    """Compute causal Nifty 50 close, SMAs, return, distance, and volatility features."""
    nifty_close = (
        pd.to_numeric(nifty_raw["Close"], errors="coerce").dropna().astype(float)
    )
    if nifty_close.empty:
        raise RuntimeError(f"Downloaded {NIFTY_TICKER} DataFrame contains no Close data.")

    nifty_daily_ret = nifty_close.pct_change()
    nifty_sma50 = (
        nifty_close.rolling(window=50, min_periods=50).mean().replace(0.0, np.nan)
    )
    nifty_sma200 = (
        nifty_close.rolling(window=200, min_periods=200).mean().replace(0.0, np.nan)
    )

    return pd.DataFrame(
        {
            "nifty_close": nifty_close,
            "nifty_sma50": nifty_sma50,
            "nifty_sma200": nifty_sma200,
            "nifty_ret_20d": nifty_close.pct_change(20),
            "nifty_ret_60d": nifty_close.pct_change(60),
            "nifty_dist_sma50": (nifty_close / nifty_sma50) - 1.0,
            "nifty_dist_sma200": (nifty_close / nifty_sma200) - 1.0,
            "nifty_vol_20d": nifty_daily_ret.rolling(window=20, min_periods=20).std(),
        },
        index=nifty_close.index,
    )


def _fetch_nifty_features(
    earliest_date: pd.Timestamp,
    latest_date: pd.Timestamp,
) -> pd.DataFrame:
    """Fetch ^NSEI OHLCV once with warmup buffer and compute causal macro features."""
    nifty_raw = _fetch_nifty_raw(earliest_date, latest_date)
    return _compute_nifty_features(nifty_raw)


def _enrich_technical_features(
    ohlcv_df: pd.DataFrame,
    nifty_features: pd.DataFrame,
) -> pd.DataFrame:
    """Compute stock technicals, SMA ratios, and aligned ^NSEI macro features."""
    if ohlcv_df is None or ohlcv_df.empty:
        return pd.DataFrame()

    feat_df = compute_technical_features(ohlcv_df)
    if feat_df.empty:
        return feat_df

    close = feat_df["Close"].astype(float)
    sma_20 = feat_df["sma_20"].replace(0.0, np.nan)
    sma_50 = feat_df["sma_50"].replace(0.0, np.nan)
    sma_200 = feat_df["sma_200"].replace(0.0, np.nan)

    feat_df["close_to_sma20"] = (close / sma_20) - 1.0
    feat_df["close_to_sma50"] = (close / sma_50) - 1.0
    feat_df["close_to_sma200"] = (close / sma_200) - 1.0
    feat_df["sma50_to_sma200"] = (sma_50 / sma_200) - 1.0

    stock_dates = _normalize_date_index(feat_df.index)
    scoped_nifty = nifty_features.loc[nifty_features.index <= stock_dates.max()]
    union_idx = scoped_nifty.index.union(stock_dates.unique()).sort_values()
    aligned_nifty = scoped_nifty.reindex(union_idx).ffill().reindex(stock_dates)

    stock_ret_60d = close.pct_change(60)
    feat_df["nifty_ret_20d"] = aligned_nifty["nifty_ret_20d"].to_numpy()
    feat_df["nifty_dist_sma50"] = aligned_nifty["nifty_dist_sma50"].to_numpy()
    feat_df["nifty_dist_sma200"] = aligned_nifty["nifty_dist_sma200"].to_numpy()
    feat_df["nifty_vol_20d"] = aligned_nifty["nifty_vol_20d"].to_numpy()
    feat_df["rel_strength_20d"] = feat_df["return_20d"] - feat_df["nifty_ret_20d"]
    feat_df["rel_strength_60d"] = (
        stock_ret_60d - aligned_nifty["nifty_ret_60d"].to_numpy()
    )
    return feat_df


def _extract_latest_indicators(features_df: pd.DataFrame) -> dict[str, float | None]:
    """Extract rounded latest indicator snapshot preserving existing JSON schema."""
    if features_df is None or features_df.empty:
        return {}
    latest = features_df.iloc[-1]
    indicators: dict[str, float | None] = {}
    for key in INDICATOR_KEYS:
        val = _to_clean_float(latest.get(key))
        out_key = "close" if key == "Close" else key
        indicators[out_key] = round(val, 4) if val is not None else None
    return indicators


def _build_svm_pipeline() -> Pipeline:
    """Build calibrated standardized SVM_RBF probability classifier for 20-day direction."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svm",
                CalibratedClassifierCV(
                    estimator=SVC(kernel="rbf", C=0.5, random_state=42),
                    method="sigmoid",
                    cv=3,
                ),
            ),
        ]
    )


def _apply_hysteresis_regime(scores: np.ndarray) -> str:
    """Apply configured BULLISH/BEARISH hysteresis over probability trajectory returning BULL or BEAR."""
    regime = "BEAR"
    for raw_score in scores:
        score = round(float(raw_score), 2)
        if score >= BULL_THRESHOLD:
            regime = "BULL"
        elif score <= BEAR_THRESHOLD:
            regime = "BEAR"
    return regime


def _score_technicals_svm(features_df: pd.DataFrame) -> dict[str, Any]:
    """Train SVM_RBF on SVM_ROLLING_WINDOW recent labeled rows and apply hysteresis."""
    indicators = _extract_latest_indicators(features_df)
    if features_df is None or features_df.empty:
        return {
            "technical_score": 50.0,
            "technical_regime": "BEAR",
            "indicators": indicators,
        }

    working_df = features_df.copy()
    close = working_df["Close"].astype(float)
    working_df["fwd_20d"] = (close.shift(-LABEL_BUFFER_DAYS) / close) - 1.0

    valid_df = working_df.dropna(subset=ML_FEATURE_COLUMNS).copy()
    if len(valid_df) <= LABEL_BUFFER_DAYS:
        return {
            "technical_score": 50.0,
            "technical_regime": "BEAR",
            "indicators": indicators,
        }

    cutoff_idx = len(valid_df) - LABEL_BUFFER_DAYS
    labeled_pool = valid_df.iloc[:cutoff_idx].dropna(subset=["fwd_20d"])
    train_df = labeled_pool.iloc[-MAX_TRAIN_ROWS:]
    if len(train_df) < MIN_TRAIN_ROWS:
        return {
            "technical_score": 50.0,
            "technical_regime": "BEAR",
            "indicators": indicators,
        }

    y_train = (train_df["fwd_20d"] > 0.0).astype(int).to_numpy()
    class_counts = np.bincount(y_train)
    if len(class_counts) < 2 or int(class_counts.min()) < 5:
        return {
            "technical_score": 50.0,
            "technical_regime": "BEAR",
            "indicators": indicators,
        }

    svm_pipe = _build_svm_pipeline()
    X_train = train_df[ML_FEATURE_COLUMNS].to_numpy(dtype=float)
    svm_pipe.fit(X_train, y_train)

    pos_idx = list(svm_pipe.classes_).index(1)
    oos_tail_df = valid_df.iloc[cutoff_idx:]
    X_tail = oos_tail_df[ML_FEATURE_COLUMNS].to_numpy(dtype=float)
    tail_scores = svm_pipe.predict_proba(X_tail)[:, pos_idx] * 100.0

    technical_score = round(float(tail_scores[-1]), 2)
    technical_regime = _apply_hysteresis_regime(tail_scores)
    return {
        "technical_score": technical_score,
        "technical_regime": technical_regime,
        "indicators": indicators,
    }


def _compute_annualized_vol_20d(ohlcv_df: pd.DataFrame) -> float | None:
    """Compute trailing 20-day annualized volatility up to the last row of ohlcv_df."""
    if ohlcv_df is None or len(ohlcv_df) < 3 or "Close" not in ohlcv_df.columns:
        return None
    close = pd.to_numeric(ohlcv_df["Close"], errors="coerce").dropna().astype(float)
    daily_ret = close.pct_change().dropna().iloc[-20:]
    if len(daily_ret) < 2:
        return None
    vol = float(daily_ret.std(ddof=1) * np.sqrt(252.0))
    if not np.isfinite(vol) or vol <= 0.0:
        return None
    return vol


def _compute_nifty_capital_cap(
    nifty_features: pd.DataFrame | None,
    decision_date: pd.Timestamp | None,
) -> tuple[float, str]:
    """Return deployable capital fraction (0.50 or 1.00) from ^NSEI vs 200-SMA."""
    if nifty_features is None or nifty_features.empty or decision_date is None:
        return 1.0, "N/A (100% cap)"

    eligible = nifty_features.loc[:decision_date]
    if eligible.empty:
        return 1.0, "N/A (100% cap)"

    latest_row = eligible.iloc[-1]
    nifty_close = _to_clean_float(latest_row.get("nifty_close"))
    nifty_sma200 = _to_clean_float(latest_row.get("nifty_sma200"))
    if nifty_close is None or nifty_sma200 is None:
        return 1.0, "WARMUP (100% cap)"

    if nifty_close < nifty_sma200:
        return (
            BEAR_REGIME_CAPITAL_CAP,
            f"BEAR (^NSEI {nifty_close:,.2f} < 200-SMA {nifty_sma200:,.2f} -> 50% cap)",
        )
    return (
        1.0,
        f"BULL (^NSEI {nifty_close:,.2f} >= 200-SMA {nifty_sma200:,.2f} -> 100% cap)",
    )


def _compute_inverse_vol_weights(vols: dict[str, float]) -> dict[str, float]:
    """Assign normalized inverse-volatility weights capped at 25% per stock."""
    if not vols:
        return {}
    inv_vols = {ticker: 1.0 / vol for ticker, vol in vols.items() if vol > 0.0}
    total_inv = sum(inv_vols.values())
    if total_inv <= 0.0:
        return {}

    raw_norm = {ticker: val / total_inv for ticker, val in inv_vols.items()}
    if len(raw_norm) < MIN_FULL_ALLOCATION_STOCKS:
        return {
            ticker: min(weight, MAX_STOCK_WEIGHT)
            for ticker, weight in raw_norm.items()
        }

    weights = dict(raw_norm)
    capped: set[str] = set()
    while True:
        over_cap = [
            ticker
            for ticker in weights
            if ticker not in capped and weights[ticker] > MAX_STOCK_WEIGHT + 1e-12
        ]
        if not over_cap:
            break
        for ticker in over_cap:
            weights[ticker] = MAX_STOCK_WEIGHT
            capped.add(ticker)
        uncapped = [ticker for ticker in weights if ticker not in capped]
        if not uncapped:
            break
        remaining_budget = max(0.0, 1.0 - len(capped) * MAX_STOCK_WEIGHT)
        uncapped_raw_sum = sum(raw_norm[ticker] for ticker in uncapped)
        if uncapped_raw_sum <= 0.0:
            break
        for ticker in uncapped:
            weights[ticker] = (raw_norm[ticker] / uncapped_raw_sum) * remaining_budget
    return weights


def build_portfolio_allocation(
    results: list[dict[str, Any]],
    decision_ohlcv_by_ticker: dict[str, pd.DataFrame],
    nifty_features: pd.DataFrame | None,
    decision_date: pd.Timestamp | None,
    capital: float,
    validation_mode: bool,
) -> dict[str, Any]:
    """Compute inverse-volatility equity sizing with Nifty 200-SMA regime cap."""
    cap_factor, regime_status = _compute_nifty_capital_cap(
        nifty_features=nifty_features,
        decision_date=decision_date,
    )
    deployable_capital = capital * cap_factor

    vols_by_ticker: dict[str, float] = {}
    entry_closes: dict[str, float] = {}
    ordered_tickers: list[str] = []

    for row in results:
        qualifies = (
            row.get("technical_regime") == "BULL"
            if validation_mode
            else row.get("signal") == "BULLISH"
        )
        if not qualifies:
            continue
        ticker = str(row["ticker"])
        ohlcv_df = decision_ohlcv_by_ticker.get(ticker)
        if ohlcv_df is None or ohlcv_df.empty:
            continue
        close_series = pd.to_numeric(ohlcv_df["Close"], errors="coerce").dropna()
        if close_series.empty:
            continue
        entry_close = float(close_series.iloc[-1])
        vol_20d = _compute_annualized_vol_20d(ohlcv_df)
        if entry_close <= 0.0 or vol_20d is None:
            continue
        ordered_tickers.append(ticker)
        entry_closes[ticker] = entry_close
        vols_by_ticker[ticker] = vol_20d

    weights = _compute_inverse_vol_weights(vols_by_ticker)
    allocation_rows: list[dict[str, Any]] = []
    for ticker in ordered_tickers:
        entry_close = entry_closes[ticker]
        vol_20d = vols_by_ticker[ticker]
        weight = weights.get(ticker, 0.0)
        target_rupees = deployable_capital * weight
        shares = int(math.floor(target_rupees / entry_close))
        deployed_rupees = shares * entry_close
        allocation_rows.append(
            {
                "ticker": ticker,
                "entry_close": entry_close,
                "vol_20d": vol_20d,
                "weight_pct": weight * 100.0,
                "target_rupees": target_rupees,
                "shares": shares,
                "deployed_rupees": deployed_rupees,
            }
        )

    total_deployed = sum(item["deployed_rupees"] for item in allocation_rows)
    cash_held = capital - total_deployed
    return {
        "starting_capital": capital,
        "cap_factor": cap_factor,
        "regime_status": regime_status,
        "deployable_capital": deployable_capital,
        "total_deployed": total_deployed,
        "cash_held": cash_held,
        "filter_label": "Regime == BULL" if validation_mode else "Signal == BULLISH",
        "rows": allocation_rows,
    }


class CompanySurveyor:
    """Combines SVM_RBF technicals, fundamentals, and FinBERT company news into signals."""

    def __init__(
        self,
        sentiment_pipeline: Any = None,
        nifty_features: pd.DataFrame | None = None,
    ) -> None:
        self._sentiment_pipeline = sentiment_pipeline
        self._nifty_features = nifty_features
        self._nifty_bounds: tuple[pd.Timestamp, pd.Timestamp] | None = None

    def _get_sentiment_pipeline(self) -> Any:
        """Load ProsusAI/finbert sentiment pipeline on GPU (FP16) or CPU (FP32)."""
        if self._sentiment_pipeline is None:
            use_cuda = torch.cuda.is_available()
            device = 0 if use_cuda else -1
            dtype = torch.float16 if use_cuda else torch.float32
            self._sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model=FINBERT_MODEL_NAME,
                device=device,
                dtype=dtype,
            )
        return self._sentiment_pipeline

    def _ensure_nifty_features(self, ohlcv_df: pd.DataFrame) -> pd.DataFrame:
        """Return cached or freshly fetched ^NSEI macro features covering ohlcv_df."""
        norm_dates = _normalize_date_index(ohlcv_df.index)
        stock_min = norm_dates.min()
        stock_max = norm_dates.max()

        if self._nifty_features is None:
            self._nifty_features = _fetch_nifty_features(stock_min, stock_max)
            self._nifty_bounds = (stock_min, stock_max)
        elif self._nifty_bounds is not None and (
            stock_min < self._nifty_bounds[0] or stock_max > self._nifty_bounds[1]
        ):
            new_min = min(stock_min, self._nifty_bounds[0])
            new_max = max(stock_max, self._nifty_bounds[1])
            self._nifty_features = _fetch_nifty_features(new_min, new_max)
            self._nifty_bounds = (new_min, new_max)
        return self._nifty_features

    def score_news_sentiment(self, news_df: pd.DataFrame) -> dict[str, Any]:
        """Run batched FinBERT sentiment over news titles and compute 0-100 score."""
        if news_df is None or news_df.empty or "title" not in news_df.columns:
            return {
                "sentiment_score": 50.0,
                "net_sentiment": 0.0,
                "counts": {"positive": 0, "neutral": 0, "negative": 0},
                "total_headlines": 0,
                "top_headlines": [],
            }

        titles = [
            str(title).strip()
            for title in news_df["title"].dropna().tolist()
            if str(title).strip()
        ]
        if not titles:
            return {
                "sentiment_score": 50.0,
                "net_sentiment": 0.0,
                "counts": {"positive": 0, "neutral": 0, "negative": 0},
                "total_headlines": 0,
                "top_headlines": [],
            }

        sentiment_pipe = self._get_sentiment_pipeline()
        raw_preds = sentiment_pipe(
            titles,
            batch_size=DEFAULT_FINBERT_BATCH_SIZE,
            truncation=True,
            max_length=512,
        )
        if isinstance(raw_preds, dict):
            raw_preds = [raw_preds]

        counts = {"positive": 0, "neutral": 0, "negative": 0}
        signed_scores: list[float] = []
        scored_headlines: list[dict[str, Any]] = []

        for title, pred in zip(titles, raw_preds):
            if isinstance(pred, list):
                pred = pred[0]
            label = str(pred["label"]).strip().lower()
            confidence = float(pred["score"])

            if label == "positive":
                counts["positive"] += 1
                impact = confidence
            elif label == "negative":
                counts["negative"] += 1
                impact = -confidence
            else:
                counts["neutral"] += 1
                impact = 0.0

            signed_scores.append(impact)
            scored_headlines.append(
                {
                    "title": title,
                    "label": label,
                    "score": round(confidence, 4),
                    "impact": round(impact, 4),
                }
            )

        net_sentiment = sum(signed_scores) / len(signed_scores)
        sentiment_score = max(0.0, min(100.0, (net_sentiment + 1.0) * 50.0))

        top_headlines = sorted(
            scored_headlines,
            key=lambda item: (0 if item["label"] == "neutral" else 1, item["score"]),
            reverse=True,
        )[:3]

        return {
            "sentiment_score": round(sentiment_score, 2),
            "net_sentiment": round(net_sentiment, 4),
            "counts": counts,
            "total_headlines": len(titles),
            "top_headlines": top_headlines,
        }

    def evaluate_company(
        self,
        ticker: str,
        ohlcv_df: pd.DataFrame | None = None,
        save_features: bool = True,
        decision_date: pd.Timestamp | None = None,
        replay_mode: bool = False,
    ) -> dict[str, Any]:
        """Load raw or point-in-time inputs, compute features, and return combined signal."""
        normalized_ticker = ticker.strip().upper()
        raw_dir = Path(settings.COMPANY_DATA_DIR)
        cleaned_companies_dir = Path(settings.CLEANED_DATA_DIR) / "companies"
        cleaned_companies_dir.mkdir(parents=True, exist_ok=True)

        if ohlcv_df is None:
            ohlcv_df = _load_raw_ohlcv(normalized_ticker)

        if ohlcv_df.empty:
            features_df = pd.DataFrame()
        else:
            nifty_features = self._ensure_nifty_features(ohlcv_df)
            features_df = _enrich_technical_features(ohlcv_df, nifty_features)

        features_path = cleaned_companies_dir / f"{normalized_ticker}_features.csv"
        if save_features:
            features_df.to_csv(features_path)

        watchlist_info = settings.SURVEYOR_WATCHLIST.get(normalized_ticker, {})
        fundamentals_path = raw_dir / f"{normalized_ticker}_fundamentals.json"
        if replay_mode:
            fundamentals = {}
        elif fundamentals_path.exists():
            fundamentals = json.loads(fundamentals_path.read_text(encoding="utf-8"))
        else:
            fundamentals = {}

        company_name = (
            watchlist_info.get("name")
            or fundamentals.get("longName")
            or normalized_ticker
        )
        sector = (
            fundamentals.get("sector")
            or watchlist_info.get("sector")
            or "Unknown"
        )

        if replay_mode:
            if decision_date is not None:
                news_query = watchlist_info.get("name") or normalized_ticker.split(".")[0]
                news_df = _fetch_historical_news(str(news_query), decision_date)
            else:
                news_df = pd.DataFrame()
        else:
            news_path = raw_dir / f"{normalized_ticker}_news.csv"
            if news_path.exists() and news_path.stat().st_size > 0:
                news_df = pd.read_csv(news_path)
            else:
                news_df = pd.DataFrame()

        tech_result = _score_technicals_svm(features_df)
        fund_result = score_fundamentals(
            fundamentals, ticker=normalized_ticker, sector=sector
        )
        sent_result = self.score_news_sentiment(news_df)

        technical_score = float(tech_result["technical_score"])
        technical_regime = str(tech_result["technical_regime"])
        fundamental_score = float(fund_result["fundamental_score"])
        sentiment_score = float(sent_result["sentiment_score"])

        surveyor_score = round(
            (0.45 * technical_score)
            + (0.30 * fundamental_score)
            + (0.25 * sentiment_score),
            2,
        )
        signal = _assign_signal(surveyor_score)

        indicators = tech_result["indicators"]
        return {
            "ticker": normalized_ticker,
            "company_name": str(company_name),
            "sector": str(sector),
            "signal": signal,
            "surveyor_score": surveyor_score,
            "technical_score": technical_score,
            "technical_regime": technical_regime,
            "fundamental_score": fundamental_score,
            "sentiment_score": sentiment_score,
            "close": indicators.get("close"),
            "rsi_14": indicators.get("rsi_14"),
            "indicators": indicators,
            "fundamentals_summary": fund_result,
            "sentiment_summary": sent_result,
            "features_path": str(features_path),
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        }


def _format_num(value: float | None, decimals: int = 2) -> str:
    """Format optional float values cleanly for terminal summary output."""
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


def print_signals_table(results: list[dict[str, Any]], output_path: Path) -> None:
    """Print a concise summary table of Model 1 company signals."""
    print(f"\nSurveyor signals saved to: {output_path}\n")
    header = (
        f"{'Ticker':<14} | {'Close':>9} | {'RSI(14)':>7} | "
        f"{'Tech':>6} | {'Regime':<6} | {'Fund':>6} | {'News':>6} | "
        f"{'Final Score':>11} | {'Signal':<8}"
    )
    print(header)
    print("-" * len(header))
    for row in results:
        print(
            f"{row['ticker']:<14} | "
            f"{_format_num(row['close'], 2):>9} | "
            f"{_format_num(row['rsi_14'], 1):>7} | "
            f"{row['technical_score']:>6.2f} | "
            f"{row.get('technical_regime', 'BEAR'):<6} | "
            f"{row['fundamental_score']:>6.2f} | "
            f"{row['sentiment_score']:>6.2f} | "
            f"{row['surveyor_score']:>11.2f} | "
            f"{row['signal']:<8}"
        )


def print_allocation_table(allocation: dict[str, Any]) -> None:
    """Print inverse-volatility portfolio allocation table and cash summary."""
    print("\n=== Portfolio Allocation (Inverse-Volatility Sizing) ===")
    print(f"Filter Rule         : {allocation['filter_label']}")
    print(f"Nifty Regime Cap    : {allocation['regime_status']}")
    print(
        f"Deployable Capital  : Rs {allocation['deployable_capital']:,.2f} "
        f"(of Rs {allocation['starting_capital']:,.2f})"
    )

    rows = allocation["rows"]
    if not rows:
        print(
            f"\nNo qualifying tickers found. Holding 100% cash "
            f"(Rs {allocation['cash_held']:,.2f})."
        )
        return

    print()
    header = (
        f"{'Ticker':<14} | {'Entry Close':>11} | {'Vol(20d)':>8} | "
        f"{'Weight%':>7} | {'Target ₹':>12} | {'Shares':>6} | {'Deployed ₹':>12}"
    )
    print(header)
    print("-" * len(header))
    for item in rows:
        print(
            f"{item['ticker']:<14} | "
            f"{item['entry_close']:>11,.2f} | "
            f"{item['vol_20d'] * 100.0:>7.1f}% | "
            f"{item['weight_pct']:>6.2f}% | "
            f"{item['target_rupees']:>12,.2f} | "
            f"{item['shares']:>6d} | "
            f"{item['deployed_rupees']:>12,.2f}"
        )
    print("-" * len(header))
    print(
        f"Total Deployed: Rs {allocation['total_deployed']:,.2f}  |  "
        f"Remaining Cash: Rs {allocation['cash_held']:,.2f}"
    )


def print_validation_summary(
    allocation: dict[str, Any],
    full_ohlcv_by_ticker: dict[str, pd.DataFrame],
    full_nifty_raw: pd.DataFrame | None,
    decision_date: pd.Timestamp,
    validation_date: pd.Timestamp,
) -> None:
    """Print mark-to-market validation table and portfolio summary vs Nifty 50."""
    print("\n=== Point-in-Time Replay Validation ===")
    val_rows: list[dict[str, Any]] = []
    gross_pnl = 0.0

    for item in allocation["rows"]:
        ticker = item["ticker"]
        full_df = full_ohlcv_by_ticker.get(ticker)
        if full_df is None or full_df.empty:
            continue
        latest_series = pd.to_numeric(full_df["Close"], errors="coerce").dropna()
        if latest_series.empty:
            continue
        latest_close = float(latest_series.iloc[-1])
        entry_close = float(item["entry_close"])
        shares = int(item["shares"])
        pnl_rupees = shares * (latest_close - entry_close)
        ret_pct = ((latest_close / entry_close) - 1.0) * 100.0
        gross_pnl += pnl_rupees
        val_rows.append(
            {
                "ticker": ticker,
                "shares": shares,
                "entry_close": entry_close,
                "latest_close": latest_close,
                "pnl_rupees": pnl_rupees,
                "return_pct": ret_pct,
            }
        )

    if val_rows:
        header = (
            f"{'Ticker':<14} | {'Shares':>6} | {'Entry ₹':>11} | "
            f"{'Latest ₹':>11} | {'P&L ₹':>12} | {'Return%':>8}"
        )
        print(header)
        print("-" * len(header))
        for row in val_rows:
            print(
                f"{row['ticker']:<14} | "
                f"{row['shares']:>6d} | "
                f"{row['entry_close']:>11,.2f} | "
                f"{row['latest_close']:>11,.2f} | "
                f"{row['pnl_rupees']:>+12,.2f} | "
                f"{row['return_pct']:>+7.2f}%"
            )
    else:
        print("No allocated stock positions during replay window.")

    starting_capital = float(allocation["starting_capital"])
    deployed_capital = float(allocation["total_deployed"])
    cash_held = float(allocation["cash_held"])
    tx_cost = deployed_capital * TRANSACTION_COST_RATE
    net_pnl = gross_pnl - tx_cost
    gross_pnl_pct = (gross_pnl / starting_capital) * 100.0 if starting_capital > 0.0 else 0.0
    net_pnl_pct = (net_pnl / starting_capital) * 100.0 if starting_capital > 0.0 else 0.0

    nifty_ret_pct: float | None = None
    if full_nifty_raw is not None and not full_nifty_raw.empty:
        nifty_close = pd.to_numeric(full_nifty_raw["Close"], errors="coerce").dropna()
        entry_slice = nifty_close.loc[:decision_date]
        exit_slice = nifty_close.loc[:validation_date]
        if not entry_slice.empty and not exit_slice.empty:
            nifty_entry = float(entry_slice.iloc[-1])
            nifty_exit = float(exit_slice.iloc[-1])
            if nifty_entry > 0.0:
                nifty_ret_pct = ((nifty_exit / nifty_entry) - 1.0) * 100.0

    print("\n=== Portfolio Validation Summary ===")
    print(f"Decision Date             : {decision_date.strftime('%Y-%m-%d')}")
    print(f"Validation Date           : {validation_date.strftime('%Y-%m-%d')}")
    print(f"Starting Capital          : Rs {starting_capital:,.2f}")
    print(f"Deployed Capital          : Rs {deployed_capital:,.2f}")
    print(f"Cash Held                 : Rs {cash_held:,.2f}")
    print(f"Gross P&L                 : Rs {gross_pnl:+,.2f} ({gross_pnl_pct:+.2f}%)")
    print(f"Estimated Tx Cost (0.20%) : Rs {tx_cost:,.2f}")
    print(f"Net P&L                   : Rs {net_pnl:+,.2f} ({net_pnl_pct:+.2f}%)")
    if nifty_ret_pct is not None:
        alpha_pct = net_pnl_pct - nifty_ret_pct
        print(
            f"Nifty 50 Benchmark Return : {nifty_ret_pct:+.2f}% "
            f"(Alpha: {alpha_pct:+.2f}%)"
        )
    else:
        print("Nifty 50 Benchmark Return : N/A")


def print_directional_accuracy_scorecard(
    results: list[dict[str, Any]],
    decision_ohlcv_by_ticker: dict[str, pd.DataFrame],
    full_ohlcv_by_ticker: dict[str, pd.DataFrame],
) -> None:
    """Print directional hit-rate audit table and BULL/BEAR spread across all tickers."""
    scorecard_rows: list[dict[str, Any]] = []
    for row in results:
        ticker = str(row["ticker"])
        regime = str(row.get("technical_regime", "BEAR"))
        dec_df = decision_ohlcv_by_ticker.get(ticker)
        full_df = full_ohlcv_by_ticker.get(ticker)
        if dec_df is None or dec_df.empty or full_df is None or full_df.empty:
            continue

        entry_series = pd.to_numeric(dec_df["Close"], errors="coerce").dropna()
        latest_series = pd.to_numeric(full_df["Close"], errors="coerce").dropna()
        if entry_series.empty or latest_series.empty:
            continue

        entry_close = float(entry_series.iloc[-1])
        latest_close = float(latest_series.iloc[-1])
        if entry_close <= 0.0:
            continue

        actual_pct = ((latest_close / entry_close) - 1.0) * 100.0
        is_hit = (regime == "BULL" and actual_pct > 0.0) or (
            regime == "BEAR" and actual_pct <= 0.0
        )
        scorecard_rows.append(
            {
                "ticker": ticker,
                "regime": regime,
                "entry_close": entry_close,
                "latest_close": latest_close,
                "actual_pct": actual_pct,
                "hit": "YES" if is_hit else "NO",
                "is_hit": is_hit,
            }
        )

    print("\n=== Directional Accuracy Scorecard (All Tickers) ===")
    if not scorecard_rows:
        print("No tickers available for directional scorecard.")
        return

    header = (
        f"{'Ticker':<14} | {'Regime':<6} | {'Entry ₹':>11} | "
        f"{'Latest ₹':>11} | {'Actual%':>8} | {'Hit':<3}"
    )
    print(header)
    print("-" * len(header))
    for item in scorecard_rows:
        print(
            f"{item['ticker']:<14} | "
            f"{item['regime']:<6} | "
            f"{item['entry_close']:>11,.2f} | "
            f"{item['latest_close']:>11,.2f} | "
            f"{item['actual_pct']:>+7.2f}% | "
            f"{item['hit']:<3}"
        )

    bull_rows = [r for r in scorecard_rows if r["regime"] == "BULL"]
    bear_rows = [r for r in scorecard_rows if r["regime"] == "BEAR"]

    total = len(scorecard_rows)
    hits = sum(1 for r in scorecard_rows if r["is_hit"])
    bull_total = len(bull_rows)
    bull_hits = sum(1 for r in bull_rows if r["is_hit"])
    bear_total = len(bear_rows)
    bear_hits = sum(1 for r in bear_rows if r["is_hit"])

    mean_bull_ret = (
        float(np.mean([r["actual_pct"] for r in bull_rows])) if bull_rows else None
    )
    mean_bear_ret = (
        float(np.mean([r["actual_pct"] for r in bear_rows])) if bear_rows else None
    )
    spread = (
        mean_bull_ret - mean_bear_ret
        if mean_bull_ret is not None and mean_bear_ret is not None
        else None
    )

    overall_str = (
        f"{hits} / {total} ({(hits / total) * 100.0:.1f}%)"
        if total > 0
        else "0 / 0 (N/A)"
    )
    bull_win_str = (
        f"{bull_hits} / {bull_total} ({(bull_hits / bull_total) * 100.0:.1f}%)"
        if bull_total > 0
        else "0 / 0 (N/A)"
    )
    bear_avoid_str = (
        f"{bear_hits} / {bear_total} ({(bear_hits / bear_total) * 100.0:.1f}%)"
        if bear_total > 0
        else "0 / 0 (N/A)"
    )
    bull_mean_str = f"{mean_bull_ret:+.2f}%" if mean_bull_ret is not None else "N/A"
    bear_mean_str = f"{mean_bear_ret:+.2f}%" if mean_bear_ret is not None else "N/A"
    spread_str = f"{spread:+.2f}%" if spread is not None else "N/A"

    print("\n=== Directional Accuracy Summary ===")
    print(f"Overall Directional Accuracy : {overall_str}")
    print(
        f"BULL Win Rate                : {bull_win_str}  |  "
        f"Mean BULL Return: {bull_mean_str}"
    )
    print(
        f"BEAR Avoidance Rate          : {bear_avoid_str}  |  "
        f"Mean BEAR Return: {bear_mean_str}"
    )
    print(f"BULL - BEAR Spread           : {spread_str}")


def main() -> None:
    """Evaluate tickers, size portfolio when requested, and optionally replay-validate."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="Run Model 1 (Company Surveyor) scoring across watchlist companies."
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Optional space-separated tickers (defaults to SURVEYOR_WATCHLIST keys).",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=0.0,
        help="Portfolio starting capital in INR (if > 0, prints allocation sizing).",
    )
    parser.add_argument(
        "--validate-days-ago",
        type=int,
        default=0,
        help="Point-in-time replay N trading days prior to latest trading date.",
    )
    args = parser.parse_args()

    if args.capital < 0.0:
        parser.error("--capital cannot be negative.")
    if args.validate_days_ago < 0:
        parser.error("--validate-days-ago cannot be negative.")

    tickers = (
        [t.strip().upper() for t in args.tickers if t.strip()]
        if args.tickers is not None
        else list(settings.SURVEYOR_WATCHLIST.keys())
    )

    full_ohlcv_by_ticker: dict[str, pd.DataFrame] = {}
    decision_ohlcv_by_ticker: dict[str, pd.DataFrame] = {}
    full_min_dates: list[pd.Timestamp] = []
    full_max_dates: list[pd.Timestamp] = []
    decision_dates: list[pd.Timestamp] = []

    validate_days = args.validate_days_ago
    for ticker in tickers:
        full_df = _load_raw_ohlcv(ticker)
        full_ohlcv_by_ticker[ticker] = full_df
        if full_df.empty:
            decision_ohlcv_by_ticker[ticker] = pd.DataFrame()
            continue

        norm_full = _normalize_date_index(full_df.index)
        full_min_dates.append(norm_full.min())
        full_max_dates.append(norm_full.max())

        if validate_days > 0:
            if len(full_df) <= validate_days:
                print(
                    f"Skipping {ticker} in replay: insufficient rows "
                    f"({len(full_df)} <= {validate_days})."
                )
                decision_ohlcv_by_ticker[ticker] = pd.DataFrame()
                continue
            decision_df = full_df.iloc[:-validate_days].copy()
        else:
            decision_df = full_df

        decision_ohlcv_by_ticker[ticker] = decision_df
        decision_dates.append(_normalize_date_index(decision_df.index)[-1])

    full_nifty_raw: pd.DataFrame | None = None
    nifty_features: pd.DataFrame | None = None
    decision_date: pd.Timestamp | None = max(decision_dates) if decision_dates else None
    validation_date: pd.Timestamp | None = max(full_max_dates) if full_max_dates else None

    if full_min_dates and full_max_dates:
        full_nifty_raw = _fetch_nifty_raw(min(full_min_dates), max(full_max_dates))
        if validate_days > 0 and decision_date is not None:
            decision_nifty_raw = full_nifty_raw.loc[full_nifty_raw.index <= decision_date]
            if not decision_nifty_raw.empty:
                nifty_features = _compute_nifty_features(decision_nifty_raw)
            else:
                decision_ohlcv_by_ticker = {t: pd.DataFrame() for t in tickers}
        elif validate_days == 0:
            nifty_features = _compute_nifty_features(full_nifty_raw)

    surveyor = CompanySurveyor(nifty_features=nifty_features)
    results: list[dict[str, Any]] = []
    for ticker in tickers:
        ohlcv_df = decision_ohlcv_by_ticker.get(ticker, pd.DataFrame())
        ticker_decision_date = (
            _normalize_date_index(ohlcv_df.index)[-1]
            if not ohlcv_df.empty
            else decision_date
        )
        results.append(
            surveyor.evaluate_company(
                ticker,
                ohlcv_df=ohlcv_df,
                save_features=(validate_days == 0),
                decision_date=ticker_decision_date if validate_days > 0 else None,
                replay_mode=(validate_days > 0),
            )
        )

    output_name = (
        f"surveyor_replay_{validate_days}d_signals.json"
        if validate_days > 0
        else "surveyor_signals.json"
    )
    output_path = Path(settings.CLEANED_DATA_DIR) / output_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print_signals_table(results, output_path=output_path)

    if args.capital > 0.0:
        allocation = build_portfolio_allocation(
            results=results,
            decision_ohlcv_by_ticker=decision_ohlcv_by_ticker,
            nifty_features=nifty_features,
            decision_date=decision_date,
            capital=args.capital,
            validation_mode=(validate_days > 0),
        )
        print_allocation_table(allocation)
        if validate_days > 0 and decision_date is not None and validation_date is not None:
            print_validation_summary(
                allocation=allocation,
                full_ohlcv_by_ticker=full_ohlcv_by_ticker,
                full_nifty_raw=full_nifty_raw,
                decision_date=decision_date,
                validation_date=validation_date,
            )

    if validate_days > 0:
        print_directional_accuracy_scorecard(
            results=results,
            decision_ohlcv_by_ticker=decision_ohlcv_by_ticker,
            full_ohlcv_by_ticker=full_ohlcv_by_ticker,
        )
        if args.capital <= 0.0:
            print(
                "\nPass --capital <amount> alongside --validate-days-ago to also "
                "compute portfolio allocation and rupee P&L."
            )


if __name__ == "__main__":
    main()
