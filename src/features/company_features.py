"""Technical and fundamental feature engineering for Model 1 (Company Surveyor)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

INDICATOR_KEYS: tuple[str, ...] = (
    "Close",
    "sma_20",
    "sma_50",
    "sma_200",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_upper",
    "bb_lower",
    "bb_pct",
    "atr_14",
    "atr_pct",
    "vol_ratio",
    "return_5d",
    "return_20d",
)


def _to_clean_float(value: Any) -> float | None:
    """Convert numeric scalar to rounded float or None if missing/non-finite."""
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    return numeric


def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute SMA, RSI, MACD, Bollinger Bands, ATR, volume ratio, and returns."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        out = out.sort_index()

    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    volume = out["Volume"]

    out["sma_20"] = close.rolling(window=20, min_periods=20).mean()
    out["sma_50"] = close.rolling(window=50, min_periods=50).mean()
    out["sma_200"] = close.rolling(window=200, min_periods=200).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, np.where(avg_gain > 0.0, 100.0, 50.0))
    out["rsi_14"] = rsi.where(avg_gain.notna())

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema_12 - ema_26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    bb_std = close.rolling(window=20, min_periods=20).std(ddof=0)
    out["bb_upper"] = out["sma_20"] + (2.0 * bb_std)
    out["bb_lower"] = out["sma_20"] - (2.0 * bb_std)
    bb_width = (out["bb_upper"] - out["bb_lower"]).replace(0.0, np.nan)
    out["bb_pct"] = (close - out["bb_lower"]) / bb_width

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = true_range.ewm(
        alpha=1.0 / 14.0, min_periods=14, adjust=False
    ).mean()
    out["atr_pct"] = out["atr_14"] / close.replace(0.0, np.nan)

    vol_avg_20 = volume.rolling(window=20, min_periods=20).mean()
    out["vol_ratio"] = volume / vol_avg_20.replace(0.0, np.nan)

    out["return_5d"] = close.pct_change(periods=5)
    out["return_20d"] = close.pct_change(periods=20)

    return out


def score_technicals(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a 0-100 technical_score and latest indicator snapshot."""
    if df is None or df.empty:
        return {"technical_score": 50.0, "indicators": {}}

    features_df = df if "sma_20" in df.columns else compute_technical_features(df)
    if features_df.empty:
        return {"technical_score": 50.0, "indicators": {}}

    latest = features_df.iloc[-1]

    close = _to_clean_float(latest.get("Close"))
    sma_50 = _to_clean_float(latest.get("sma_50"))
    sma_200 = _to_clean_float(latest.get("sma_200"))
    rsi_14 = _to_clean_float(latest.get("rsi_14"))
    bb_pct = _to_clean_float(latest.get("bb_pct"))
    return_5d = _to_clean_float(latest.get("return_5d"))
    vol_ratio = _to_clean_float(latest.get("vol_ratio"))

    score = 50.0

    if close is not None and sma_200 is not None:
        score += 15.0 if close > sma_200 else -15.0

    if sma_50 is not None and sma_200 is not None:
        score += 8.0 if sma_50 > sma_200 else -8.0

    if rsi_14 is not None:
        if rsi_14 <= 35.0:
            score += 18.0
        elif rsi_14 <= 45.0:
            score += 10.0
        elif 65.0 <= rsi_14 < 75.0:
            score -= 10.0
        elif rsi_14 >= 75.0:
            score -= 18.0

    if bb_pct is not None:
        if bb_pct <= 0.20:
            score += 12.0
        elif bb_pct <= 0.35:
            score += 6.0
        elif 0.80 <= bb_pct < 0.95:
            score -= 8.0
        elif bb_pct >= 0.95:
            score -= 14.0

    if return_5d is not None:
        if -0.08 <= return_5d <= -0.02:
            score += 8.0
        elif return_5d >= 0.05:
            score -= 8.0

    if (
        vol_ratio is not None
        and return_5d is not None
        and close is not None
        and sma_200 is not None
        and vol_ratio >= 1.2
        and return_5d < 0.0
        and close > sma_200
    ):
        score += 4.0

    total_score = max(0.0, min(100.0, score))

    indicators: dict[str, float | None] = {}
    for key in INDICATOR_KEYS:
        val = _to_clean_float(latest.get(key))
        out_key = "close" if key == "Close" else key
        indicators[out_key] = round(val, 4) if val is not None else None

    return {
        "technical_score": round(total_score, 2),
        "indicators": indicators,
    }


def _score_pe(pe: float) -> float:
    """Score trailing or forward P/E ratio on a 0-100 scale."""
    if pe <= 0.0:
        return 15.0
    if pe <= 15.0:
        return 90.0
    if pe <= 25.0:
        return 75.0
    if pe <= 40.0:
        return 50.0
    if pe <= 65.0:
        return 30.0
    return 15.0


def _score_pb(pb: float) -> float:
    """Score price-to-book ratio on a 0-100 scale."""
    if pb <= 0.0:
        return 20.0
    if pb <= 2.0:
        return 90.0
    if pb <= 4.0:
        return 70.0
    if pb <= 8.0:
        return 45.0
    return 20.0


def _score_growth(rate: float) -> float:
    """Score YoY revenue or earnings growth fraction on a 0-100 scale."""
    if rate >= 0.25:
        return 95.0
    if rate >= 0.12:
        return 80.0
    if rate >= 0.04:
        return 62.0
    if rate >= 0.0:
        return 45.0
    if rate >= -0.08:
        return 25.0
    return 10.0


def _score_margin(margin: float) -> float:
    """Score profit margin fraction on a 0-100 scale."""
    if margin >= 0.20:
        return 95.0
    if margin >= 0.10:
        return 80.0
    if margin >= 0.05:
        return 60.0
    if margin >= 0.0:
        return 40.0
    return 10.0


def _score_roe(roe: float) -> float:
    """Score return on equity fraction on a 0-100 scale."""
    if roe >= 0.20:
        return 95.0
    if roe >= 0.12:
        return 80.0
    if roe >= 0.06:
        return 55.0
    if roe >= 0.0:
        return 35.0
    return 10.0


def _score_debt_to_equity(de_pct: float) -> float:
    """Score Yahoo Finance debtToEquity percentage points on a 0-100 scale."""
    if de_pct < 0.0:
        return 20.0
    if de_pct <= 30.0:
        return 95.0
    if de_pct <= 80.0:
        return 75.0
    if de_pct <= 150.0:
        return 50.0
    if de_pct <= 250.0:
        return 25.0
    return 10.0


FINANCIAL_SECTOR_TICKERS: frozenset[str] = frozenset(
    {
        "HDFCBANK.NS",
        "KOTAKBANK.NS",
        "BAJFINANCE.NS",
        "FEDERALBNK.NS",
        "LICI.NS",
    }
)


def _score_pb_financial(pb: float) -> float:
    """Score price-to-book ratio for banks, insurers, and financial services."""
    if pb <= 0.0:
        return 20.0
    if pb < 1.0:
        return 75.0 + (pb * 15.0)
    if pb <= 3.5:
        return 95.0 - (((pb - 1.0) / 2.5) * 10.0)
    if pb <= 4.0:
        return 85.0 - (((pb - 3.5) / 0.5) * 5.0)
    return max(25.0, 80.0 - ((pb - 4.0) * 8.0))


def _score_roe_financial(roe: float) -> float:
    """Score return on equity for financial-sector companies targeting >= 0.14."""
    if roe >= 0.18:
        return 95.0
    if roe >= 0.14:
        return 85.0 + (((roe - 0.14) / 0.04) * 10.0)
    if roe >= 0.06:
        return 45.0 + (((roe - 0.06) / 0.08) * 40.0)
    if roe >= 0.0:
        return 25.0 + ((roe / 0.06) * 20.0)
    return 10.0


def _score_margin_financial(margin: float) -> float:
    """Score net profit margin for financial-sector companies rewarding >= 0.15."""
    if margin >= 0.22:
        return 95.0
    if margin >= 0.15:
        return 85.0 + (((margin - 0.15) / 0.07) * 10.0)
    if margin >= 0.05:
        return 50.0 + (((margin - 0.05) / 0.10) * 35.0)
    if margin >= 0.0:
        return 30.0 + ((margin / 0.05) * 20.0)
    return 10.0


def _is_financial_sector(
    info: dict[str, Any],
    ticker: str | None = None,
    sector: str | None = None,
) -> bool:
    """Return True when ticker, sector, or industry belongs to Banks, Insurance, or Financials."""
    if ticker and ticker.strip().upper() in FINANCIAL_SECTOR_TICKERS:
        return True
    info_sector = str(info.get("sector") or "")
    if info_sector == "Financial Services":
        return True
    combined = f"{info_sector} {info.get('industry') or ''} {sector or ''}".lower()
    return any(
        token in combined
        for token in ("bank", "financial", "lending", "insurance")
    )


def score_fundamentals(
    info: dict[str, Any],
    ticker: str | None = None,
    sector: str | None = None,
) -> dict[str, Any]:
    """Compute a 0-100 fundamental_score using sector-appropriate financial or corporate metrics."""
    if not info:
        return {
            "fundamental_score": 50.0,
            "debt_penalty_skipped": False,
            "metrics_scored": 0,
            "pillar_scores": {},
        }

    is_financial = _is_financial_sector(info, ticker=ticker, sector=sector)
    weighted_sum = 0.0
    total_weight = 0.0
    metrics_scored = 0
    pillar_acc: dict[str, list[tuple[float, float]]] = {}

    metric_specs: list[tuple[str, str, float, Any]] = (
        [
            ("profitability_leverage", "returnOnEquity", 30.0, _score_roe_financial),
            ("valuation", "priceToBook", 25.0, _score_pb_financial),
            ("profitability_leverage", "profitMargins", 20.0, _score_margin_financial),
        ]
        if is_financial
        else [
            ("valuation", "trailingPE", 12.0, _score_pe),
            ("valuation", "forwardPE", 13.0, _score_pe),
            ("valuation", "priceToBook", 10.0, _score_pb),
            ("growth", "revenueGrowth", 15.0, _score_growth),
            ("growth", "earningsGrowth", 15.0, _score_growth),
            ("profitability_leverage", "profitMargins", 12.0, _score_margin),
            ("profitability_leverage", "returnOnEquity", 13.0, _score_roe),
            ("profitability_leverage", "debtToEquity", 10.0, _score_debt_to_equity),
        ]
    )

    for pillar, key, weight, scorer in metric_specs:
        val = _to_clean_float(info.get(key))
        if val is None:
            continue
        sub_score = scorer(val)
        weighted_sum += sub_score * weight
        total_weight += weight
        metrics_scored += 1
        pillar_acc.setdefault(pillar, []).append((sub_score, weight))

    if is_financial:
        growth_vals = [
            v
            for v in (
                _to_clean_float(info.get("earningsGrowth")),
                _to_clean_float(info.get("revenueGrowth")),
            )
            if v is not None
        ]
        if growth_vals:
            growth_score = sum(_score_growth(v) for v in growth_vals) / len(growth_vals)
            weighted_sum += growth_score * 25.0
            total_weight += 25.0
            metrics_scored += len(growth_vals)
            pillar_acc.setdefault("growth", []).append((growth_score, 25.0))

    fundamental_score = (
        round(weighted_sum / total_weight, 2) if total_weight > 0.0 else 50.0
    )

    pillar_scores: dict[str, float] = {}
    for pillar, pairs in pillar_acc.items():
        p_weight = sum(w for _, w in pairs)
        if p_weight > 0.0:
            pillar_scores[pillar] = round(
                sum(s * w for s, w in pairs) / p_weight, 2
            )

    return {
        "fundamental_score": fundamental_score,
        "debt_penalty_skipped": is_financial,
        "metrics_scored": metrics_scored,
        "pillar_scores": pillar_scores,
    }
