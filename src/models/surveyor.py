"""Model 1 (Company Surveyor): SVM_RBF + Nifty 50 technicals, fundamentals, and FinBERT scoring."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yfinance as yf
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from transformers import pipeline

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings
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
MAX_TRAIN_ROWS = 500
MIN_TRAIN_ROWS = 20
BULL_THRESHOLD = 55.0
BEAR_THRESHOLD = 45.0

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


def _fetch_nifty_features(
    earliest_date: pd.Timestamp,
    latest_date: pd.Timestamp,
) -> pd.DataFrame:
    """Fetch ^NSEI OHLCV once with warmup buffer and compute causal macro features."""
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
            "nifty_ret_20d": nifty_close.pct_change(20),
            "nifty_ret_60d": nifty_close.pct_change(60),
            "nifty_dist_sma50": (nifty_close / nifty_sma50) - 1.0,
            "nifty_dist_sma200": (nifty_close / nifty_sma200) - 1.0,
            "nifty_vol_20d": nifty_daily_ret.rolling(window=20, min_periods=20).std(),
        },
        index=nifty_close.index,
    )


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
    union_idx = nifty_features.index.union(stock_dates.unique()).sort_values()
    aligned_nifty = nifty_features.reindex(union_idx).ffill().reindex(stock_dates)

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
    """Build standardized SVM_RBF probability classifier for 20-day direction."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=0.5, probability=True, random_state=42)),
        ]
    )


def _apply_hysteresis_regime(scores: np.ndarray) -> str:
    """Apply 55/45 hysteresis rule over probability trajectory returning BULL or BEAR."""
    regime = "BEAR"
    for raw_score in scores:
        score = round(float(raw_score), 2)
        if score >= BULL_THRESHOLD:
            regime = "BULL"
        elif score <= BEAR_THRESHOLD:
            regime = "BEAR"
    return regime


def _score_technicals_svm(features_df: pd.DataFrame) -> dict[str, Any]:
    """Train SVM_RBF on up to 500 recent labeled rows and apply 55/45 hysteresis."""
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
    ) -> dict[str, Any]:
        """Load raw company inputs, save enriched features, and return combined signal."""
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
        features_df.to_csv(features_path)

        fundamentals_path = raw_dir / f"{normalized_ticker}_fundamentals.json"
        if fundamentals_path.exists():
            fundamentals = json.loads(fundamentals_path.read_text(encoding="utf-8"))
        else:
            fundamentals = {}

        news_path = raw_dir / f"{normalized_ticker}_news.csv"
        if news_path.exists() and news_path.stat().st_size > 0:
            news_df = pd.read_csv(news_path)
        else:
            news_df = pd.DataFrame()

        tech_result = _score_technicals_svm(features_df)
        fund_result = score_fundamentals(fundamentals)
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

        watchlist_info = settings.SURVEYOR_WATCHLIST.get(normalized_ticker, {})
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


def main() -> None:
    """Evaluate all configured or CLI-specified tickers and save surveyor_signals.json."""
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
    args = parser.parse_args()

    tickers = (
        [t.strip().upper() for t in args.tickers if t.strip()]
        if args.tickers is not None
        else list(settings.SURVEYOR_WATCHLIST.keys())
    )

    raw_ohlcv_by_ticker: dict[str, pd.DataFrame] = {}
    min_dates: list[pd.Timestamp] = []
    max_dates: list[pd.Timestamp] = []

    for ticker in tickers:
        ohlcv_df = _load_raw_ohlcv(ticker)
        raw_ohlcv_by_ticker[ticker] = ohlcv_df
        if not ohlcv_df.empty:
            norm_dates = _normalize_date_index(ohlcv_df.index)
            min_dates.append(norm_dates.min())
            max_dates.append(norm_dates.max())

    nifty_features: pd.DataFrame | None = None
    if min_dates and max_dates:
        nifty_features = _fetch_nifty_features(min(min_dates), max(max_dates))

    surveyor = CompanySurveyor(nifty_features=nifty_features)
    results: list[dict[str, Any]] = []
    for ticker in tickers:
        results.append(
            surveyor.evaluate_company(
                ticker,
                ohlcv_df=raw_ohlcv_by_ticker.get(ticker),
            )
        )

    output_path = Path(settings.CLEANED_DATA_DIR) / "surveyor_signals.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print_signals_table(results, output_path=output_path)


if __name__ == "__main__":
    main()
