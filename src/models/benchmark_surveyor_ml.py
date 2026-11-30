"""Walk-forward ML model benchmark for Model 1 (Company Surveyor)."""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings
from src.features.company_features import compute_technical_features

OUTPUT_CSV_PATH = Path(settings.CLEANED_DATA_DIR) / "surveyor_ml_benchmark.csv"
ASSETS_DIR = Path("docs/assets")
REPORTS_DIR = Path("docs/reports")
NIFTY_TICKER = "^NSEI"
NIFTY_WARMUP_CALENDAR_DAYS = 365

FEATURE_COLUMNS: list[str] = [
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

CSV_COLUMNS: list[str] = [
    "date",
    "ticker",
    "model",
    "close",
    "ml_score",
    "signal",
    "position",
    "fwd_20d",
    "next_1d",
    "strat_cum_return",
    "bh_cum_return",
]

MODEL_COLORS: dict[str, str] = {
    "LogisticReg": "#9b59b6",
    "LogReg_C01": "#2980b9",
    "HistGB": "#27ae60",
    "SVM_RBF": "#e74c3c",
    "ExtraTrees": "#e67e22",
    "LogReg_HistGB_Ensemble": "#16a085",
}


def _build_model_factories() -> dict[str, Callable[[], Pipeline]]:
    """Return constructors for the 5 Round 2 sklearn classification pipelines."""
    return {
        "LogisticReg": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "LogReg_C01": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.1,
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "HistGB": lambda: Pipeline(
            [
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=3,
                        learning_rate=0.05,
                        max_iter=100,
                        l2_regularization=1.0,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "SVM_RBF": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=0.5,
                        probability=True,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "ExtraTrees": lambda: Pipeline(
            [
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=200,
                        max_depth=4,
                        min_samples_leaf=15,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def _classify_signal(
    ml_score: float, bullish_threshold: float, bearish_threshold: float
) -> str:
    """Map probability score (0-100) to BULLISH, NEUTRAL, or BEARISH."""
    if ml_score >= bullish_threshold:
        return "BULLISH"
    if ml_score < bearish_threshold:
        return "BEARISH"
    return "NEUTRAL"


def _update_position(
    ml_score: float,
    prev_position: float,
    bullish_threshold: float,
    bearish_threshold: float,
    use_hysteresis: bool,
) -> float:
    """Compute target position using hysteresis or binary threshold sizing."""
    if not use_hysteresis:
        return 1.0 if ml_score >= bullish_threshold else 0.0
    if ml_score >= bullish_threshold:
        return 1.0
    if ml_score < bearish_threshold:
        return 0.0
    return prev_position


def _format_mode_tag(
    bullish_threshold: float, bearish_threshold: float, use_hysteresis: bool
) -> str:
    """Format concise mode label for titles and headers."""
    if not use_hysteresis:
        return "[Binary: No Hysteresis]"
    bull_str = (
        str(int(bullish_threshold))
        if bullish_threshold.is_integer()
        else f"{bullish_threshold:g}"
    )
    bear_str = (
        str(int(bearish_threshold))
        if bearish_threshold.is_integer()
        else f"{bearish_threshold:g}"
    )
    return f"[Hysteresis: {bull_str}/{bear_str}]"


def _compute_performance_metrics(daily_returns: pd.Series) -> dict[str, float]:
    """Compute Total Return %, Annualized Sharpe (252d), and Max Drawdown %."""
    valid = daily_returns.dropna().astype(float)
    if valid.empty:
        return {
            "total_return_pct": 0.0,
            "sharpe": 0.0,
            "max_drawdown_pct": 0.0,
        }

    total_return_pct = float(((1.0 + valid).prod() - 1.0) * 100.0)
    std = float(valid.std(ddof=1)) if len(valid) > 1 else 0.0
    if len(valid) < 2 or std == 0.0 or np.isnan(std):
        sharpe = 0.0
    else:
        sharpe = float((valid.mean() / std) * np.sqrt(252.0))

    equity = np.concatenate([[1.0], (1.0 + valid).cumprod().to_numpy()])
    running_max = np.maximum.accumulate(equity)
    drawdowns = (equity - running_max) / running_max
    max_drawdown_pct = float(drawdowns.min() * 100.0)

    return {
        "total_return_pct": round(total_return_pct, 2),
        "sharpe": round(sharpe, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
    }


def _compute_signal_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Compute BULLISH count, mean 20d return, 20d win rate, and BULL-BEAR spread."""
    bull_df = df[df["signal"] == "BULLISH"]
    bear_df = df[df["signal"] == "BEARISH"]

    bull_fwd = bull_df["fwd_20d"].dropna()
    bear_fwd = bear_df["fwd_20d"].dropna()

    bull_mean = float(bull_fwd.mean() * 100.0) if not bull_fwd.empty else None
    bull_win = (
        float((bull_fwd > 0.0).mean() * 100.0) if not bull_fwd.empty else None
    )
    bear_mean = float(bear_fwd.mean() * 100.0) if not bear_fwd.empty else None

    spread = (
        round(bull_mean - bear_mean, 2)
        if bull_mean is not None and bear_mean is not None
        else None
    )

    return {
        "bullish_count": len(bull_df),
        "bullish_mean_20d": round(bull_mean, 2) if bull_mean is not None else None,
        "bullish_win_20d": round(bull_win, 1) if bull_win is not None else None,
        "spread_20d": spread,
    }


def _normalize_date_index(idx: pd.Index) -> pd.DatetimeIndex:
    """Convert index entries to tz-naive midnight timestamps preserving calendar date."""
    if isinstance(idx, pd.DatetimeIndex):
        dt_idx = idx.tz_localize(None) if idx.tz is not None else idx
        return dt_idx.normalize()
    return pd.DatetimeIndex([pd.Timestamp(val).date() for val in idx])


def _load_raw_ohlcv(ticker: str) -> pd.DataFrame | None:
    """Load raw daily OHLCV DataFrame for a ticker from CSV."""
    ohlcv_path = Path(settings.COMPANY_DATA_DIR) / f"{ticker}_ohlcv.csv"
    if not ohlcv_path.exists() or ohlcv_path.stat().st_size == 0:
        print(f"Skipping {ticker}: OHLCV file not found or empty ({ohlcv_path}).")
        return None

    raw_df = pd.read_csv(ohlcv_path, index_col=0, parse_dates=True)
    if raw_df.empty:
        print(f"Skipping {ticker}: OHLCV DataFrame is empty.")
        return None
    return raw_df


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

    nifty_close = pd.to_numeric(nifty_raw["Close"], errors="coerce").dropna().astype(float)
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


def _prepare_ticker_dataframe(
    ticker: str,
    nifty_features: pd.DataFrame | None = None,
    raw_df: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """Load OHLCV data, compute stock + ^NSEI macro features, and add forward returns."""
    if raw_df is None:
        raw_df = _load_raw_ohlcv(ticker)
        if raw_df is None:
            return None

    feat_df = compute_technical_features(raw_df)
    close = feat_df["Close"].astype(float)
    sma_20 = feat_df["sma_20"].replace(0.0, np.nan)
    sma_50 = feat_df["sma_50"].replace(0.0, np.nan)
    sma_200 = feat_df["sma_200"].replace(0.0, np.nan)

    feat_df["close_to_sma20"] = (close / sma_20) - 1.0
    feat_df["close_to_sma50"] = (close / sma_50) - 1.0
    feat_df["close_to_sma200"] = (close / sma_200) - 1.0
    feat_df["sma50_to_sma200"] = (sma_50 / sma_200) - 1.0

    stock_dates = _normalize_date_index(feat_df.index)
    if nifty_features is None:
        nifty_features = _fetch_nifty_features(stock_dates.min(), stock_dates.max())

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

    feat_df["fwd_20d"] = (close.shift(-20) / close) - 1.0
    feat_df["next_1d"] = (close.shift(-1) / close) - 1.0

    return feat_df.dropna(subset=FEATURE_COLUMNS).copy()


def benchmark_ticker(
    ticker: str,
    retrain_every: int,
    min_train_rows: int,
    max_train_rows: int,
    bullish_threshold: float,
    bearish_threshold: float,
    use_hysteresis: bool,
    nifty_features: pd.DataFrame | None = None,
    raw_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]] | tuple[None, None, None]:
    """Run zero-leakage walk-forward benchmark of all 5 models + ensemble on one ticker."""
    valid_df = _prepare_ticker_dataframe(
        ticker=ticker,
        nifty_features=nifty_features,
        raw_df=raw_df,
    )
    if valid_df is None:
        return None, None, None

    start_idx = min_train_rows + 20
    if len(valid_df) <= start_idx:
        print(
            f"Skipping {ticker}: insufficient post-warmup rows "
            f"({len(valid_df)} <= {start_idx})."
        )
        return None, None, None

    oos_days = len(valid_df) - start_idx
    print(f"Running {ticker} ({oos_days} OOS days)...", end=" ", flush=True)
    ticker_start = time.perf_counter()

    model_factories = _build_model_factories()
    all_model_names = list(MODEL_COLORS.keys())
    fitted_models: dict[str, Pipeline] = {}
    records_by_model: dict[str, list[dict[str, Any]]] = {
        name: [] for name in all_model_names
    }
    strat_returns_by_model: dict[str, list[float]] = {
        name: [] for name in all_model_names
    }
    positions_by_model: dict[str, float] = {name: 0.0 for name in all_model_names}
    bh_returns_list: list[float] = []

    X_all = valid_df[FEATURE_COLUMNS].to_numpy(dtype=float)

    for step_idx, i in enumerate(range(start_idx, len(valid_df))):
        should_retrain = (step_idx % retrain_every == 0) or (not fitted_models)
        if should_retrain:
            train_start = max(0, i - 20 - max_train_rows)
            train_slice = valid_df.iloc[train_start : i - 20].dropna(subset=["fwd_20d"])
            if train_slice.empty:
                if not fitted_models:
                    continue
            else:
                y_train = (train_slice["fwd_20d"] > 0.0).astype(int).to_numpy()
                if len(np.unique(y_train)) < 2:
                    if not fitted_models:
                        continue
                else:
                    X_train = train_slice[FEATURE_COLUMNS].to_numpy(dtype=float)
                    for model_name, factory in model_factories.items():
                        pipe = factory()
                        pipe.fit(X_train, y_train)
                        fitted_models[model_name] = pipe

        if not fitted_models:
            continue

        X_test = X_all[i : i + 1]
        idx_val = valid_df.index[i]
        date_str = (
            idx_val.strftime("%Y-%m-%d")
            if hasattr(idx_val, "strftime")
            else str(idx_val)[:10]
        )
        close_val = round(float(valid_df["Close"].iloc[i]), 4)
        fwd_20_val = valid_df["fwd_20d"].iloc[i]
        next_1d_val = valid_df["next_1d"].iloc[i]
        bh_ret = float(next_1d_val) if pd.notna(next_1d_val) else np.nan
        bh_returns_list.append(bh_ret)

        daily_raw_scores: dict[str, float] = {}
        for model_name, pipe in fitted_models.items():
            probs = pipe.predict_proba(X_test)[0]
            pos_idx = list(pipe.classes_).index(1)
            daily_raw_scores[model_name] = float(probs[pos_idx]) * 100.0

        daily_raw_scores["LogReg_HistGB_Ensemble"] = 0.5 * (
            daily_raw_scores["LogisticReg"] + daily_raw_scores["HistGB"]
        )

        for model_name in all_model_names:
            ml_score = round(daily_raw_scores[model_name], 2)
            signal = _classify_signal(
                ml_score, bullish_threshold, bearish_threshold
            )
            position = _update_position(
                ml_score=ml_score,
                prev_position=positions_by_model[model_name],
                bullish_threshold=bullish_threshold,
                bearish_threshold=bearish_threshold,
                use_hysteresis=use_hysteresis,
            )
            positions_by_model[model_name] = position

            strat_ret = position * bh_ret if pd.notna(bh_ret) else np.nan
            strat_returns_by_model[model_name].append(strat_ret)

            records_by_model[model_name].append(
                {
                    "date": date_str,
                    "ticker": ticker,
                    "model": model_name,
                    "close": close_val,
                    "ml_score": ml_score,
                    "signal": signal,
                    "position": position,
                    "fwd_20d": round(float(fwd_20_val), 6)
                    if pd.notna(fwd_20_val)
                    else np.nan,
                    "next_1d": round(bh_ret, 6) if pd.notna(bh_ret) else np.nan,
                }
            )

    if not bh_returns_list:
        print("skipped (no valid predictions).")
        return None, None, None

    ticker_elapsed = time.perf_counter() - ticker_start
    print(f"done in {ticker_elapsed:.1f}s", flush=True)

    bh_series = pd.Series(bh_returns_list, dtype=float)
    bh_cum = ((1.0 + bh_series.fillna(0.0)).cumprod() - 1.0).round(6)
    bh_perf = _compute_performance_metrics(bh_series)
    bh_summary = {
        "ticker": ticker,
        "days": len(bh_series),
        "exposure_pct": 100.0,
        **bh_perf,
    }

    model_dfs: list[pd.DataFrame] = []
    per_ticker_summaries: list[dict[str, Any]] = []

    for model_name in all_model_names:
        mdf = pd.DataFrame(records_by_model[model_name])
        strat_series = pd.Series(strat_returns_by_model[model_name], dtype=float)
        strat_cum = ((1.0 + strat_series.fillna(0.0)).cumprod() - 1.0).round(6)
        mdf["strat_cum_return"] = strat_cum.to_numpy()
        mdf["bh_cum_return"] = bh_cum.to_numpy()
        model_dfs.append(mdf)

        strat_perf = _compute_performance_metrics(strat_series)
        sig_qual = _compute_signal_quality(mdf)
        exposure_pct = round(float((mdf["position"] == 1.0).mean() * 100.0), 1)
        per_ticker_summaries.append(
            {
                "ticker": ticker,
                "model": model_name,
                "days": len(mdf),
                "exposure_pct": exposure_pct,
                **strat_perf,
                **sig_qual,
            }
        )

    ticker_combined_df = pd.concat(model_dfs, ignore_index=True)
    return ticker_combined_df, per_ticker_summaries, bh_summary


def _compute_overall_summaries(
    combined_df: pd.DataFrame,
    per_ticker_summaries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate overall performance, exposure, and signal quality per ML model."""
    overall_rows: list[dict[str, Any]] = []
    for model_name in MODEL_COLORS:
        model_ticker_rows = [
            row for row in per_ticker_summaries if row["model"] == model_name
        ]
        model_df = combined_df[combined_df["model"] == model_name]
        sig_qual = _compute_signal_quality(model_df)

        mean_ret = float(
            np.mean([row["total_return_pct"] for row in model_ticker_rows])
        )
        mean_sharpe = float(
            np.mean([row["sharpe"] for row in model_ticker_rows])
        )
        mean_maxdd = float(
            np.mean([row["max_drawdown_pct"] for row in model_ticker_rows])
        )
        exposure_pct = round(
            float((model_df["position"] == 1.0).mean() * 100.0), 1
        )

        overall_rows.append(
            {
                "model": model_name,
                "mean_return_pct": round(mean_ret, 2),
                "mean_sharpe": round(mean_sharpe, 2),
                "mean_max_drawdown_pct": round(mean_maxdd, 2),
                "exposure_pct": exposure_pct,
                **sig_qual,
            }
        )
    return overall_rows


def _build_equity_figure(
    combined_df: pd.DataFrame,
    per_ticker_summaries: list[dict[str, Any]],
    bh_summaries: list[dict[str, Any]],
    mode_tag: str,
    figsize: tuple[float, float],
) -> plt.Figure:
    """Build multi-panel Strategy Equity Curves for all models vs Buy & Hold."""
    n_panels = len(bh_summaries)
    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=figsize,
        squeeze=False,
    )

    for idx, bh in enumerate(bh_summaries):
        ax = axes[idx, 0]
        ticker = bh["ticker"]
        ticker_df = combined_df[combined_df["ticker"] == ticker]

        first_model = next(iter(MODEL_COLORS))
        ref_df = ticker_df[ticker_df["model"] == first_model]
        dates = pd.to_datetime(ref_df["date"])
        bh_pct = ref_df["bh_cum_return"].astype(float) * 100.0

        ax.plot(
            dates,
            bh_pct,
            color="#2c3e50",
            linestyle="--",
            linewidth=1.8,
            alpha=0.85,
            label=(
                f"Buy & Hold (Ret: {bh['total_return_pct']:+.2f}%, "
                f"Sharpe: {bh['sharpe']:.2f})"
            ),
        )

        for model_name, color in MODEL_COLORS.items():
            sub = ticker_df[ticker_df["model"] == model_name]
            strat_pct = sub["strat_cum_return"].astype(float) * 100.0
            meta = next(
                row
                for row in per_ticker_summaries
                if row["ticker"] == ticker and row["model"] == model_name
            )
            line_width = 2.3 if model_name == "LogReg_HistGB_Ensemble" else 1.8
            ax.plot(
                pd.to_datetime(sub["date"]),
                strat_pct,
                color=color,
                linewidth=line_width,
                label=(
                    f"{model_name} (Ret: {meta['total_return_pct']:+.2f}%, "
                    f"Sharpe: {meta['sharpe']:.2f}, Exp: {meta['exposure_pct']:.0f}%)"
                ),
            )

        ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
        ax.set_title(
            f"{ticker} — Walk-Forward ML Equity Curves ({bh['days']} OOS trading days)",
            fontsize=10.5,
            fontweight="bold",
            pad=6,
        )
        ax.set_ylabel("Cum. Return (%)", fontsize=9, fontweight="bold")
        ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.0)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.tick_params(axis="both", labelsize=8)

    axes[-1, 0].set_xlabel("Date", fontsize=9.5, fontweight="bold")
    fig.suptitle(
        f"Model 1 (Company Surveyor) — Walk-Forward ML Benchmark {mode_tag}",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    return fig


def save_equity_chart(
    combined_df: pd.DataFrame,
    per_ticker_summaries: list[dict[str, Any]],
    bh_summaries: list[dict[str, Any]],
    mode_tag: str,
    run_dt: datetime,
    assets_dir: Path = ASSETS_DIR,
) -> tuple[Path, Path]:
    """Save timestamped and latest 150-DPI multi-panel equity curve PNGs."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    timestamp_str = run_dt.strftime("%Y%m%d_%H%M%S")
    timestamped_png = assets_dir / f"surveyor_ml_benchmark_{timestamp_str}.png"
    latest_png = assets_dir / "surveyor_ml_benchmark_latest.png"

    fig = _build_equity_figure(
        combined_df=combined_df,
        per_ticker_summaries=per_ticker_summaries,
        bh_summaries=bh_summaries,
        mode_tag=mode_tag,
        figsize=(12, 4.3 * len(bh_summaries)),
    )
    fig.savefig(timestamped_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(timestamped_png, latest_png)
    return timestamped_png, latest_png


def _fmt_opt_pct(value: float | None) -> str:
    """Format optional percentage with sign."""
    if value is None:
        return "N/A"
    return f"{value:+.2f}%"


def _fmt_opt_win(value: float | None) -> str:
    """Format optional win rate percentage."""
    if value is None:
        return "N/A"
    return f"{value:.1f}%"


def _style_pdf_table(
    ax: plt.Axes,
    col_labels: list[str],
    cell_rows: list[list[str]],
    title: str,
    font_size: float = 7.5,
    scale_y: float = 1.18,
    highlight_label: str | None = None,
    accent_labels: set[str] | None = None,
) -> None:
    """Render a styled summary table onto a Matplotlib axes."""
    ax.axis("off")
    ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left", pad=5)

    table = ax.table(
        cellText=cell_rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1.0, scale_y)

    for (row_idx, _), cell in table.get_celld().items():
        cell.set_edgecolor("#d5d8dc")
        cell.set_linewidth(0.6)
        if row_idx == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            row_vals = cell_rows[row_idx - 1]
            if highlight_label and highlight_label in row_vals:
                cell.set_facecolor("#eaf2f8")
                cell.set_text_props(fontweight="bold")
            elif accent_labels and any(label in row_vals for label in accent_labels):
                cell.set_facecolor("#fdf2e9")
                cell.set_text_props(fontweight="bold")
            elif row_idx % 2 == 0:
                cell.set_facecolor("#f8f9fa")
            else:
                cell.set_facecolor("#ffffff")


def _build_pdf_summary_page(
    overall_summaries: list[dict[str, Any]],
    per_ticker_summaries: list[dict[str, Any]],
    bh_summaries: list[dict[str, Any]],
    run_dt: datetime,
    retrain_every: int,
    min_train_rows: int,
    max_train_rows: int,
    bullish_threshold: float,
    bearish_threshold: float,
    mode_tag: str,
) -> plt.Figure:
    """Build Page 1 (Summary Tables) of the PDF benchmark report."""
    t1_cols = [
        "Model",
        "Mean Ret%",
        "Mean Sharpe",
        "Mean MaxDD%",
        "Exposure%",
        "BULL Cnt",
        "BULL 20d",
        "Win%",
        "Spread",
    ]
    t1_rows = [
        [
            row["model"],
            f"{row['mean_return_pct']:+.2f}%",
            f"{row['mean_sharpe']:.2f}",
            f"{row['mean_max_drawdown_pct']:+.2f}%",
            f"{row['exposure_pct']:.1f}%",
            str(row["bullish_count"]),
            _fmt_opt_pct(row["bullish_mean_20d"]),
            _fmt_opt_win(row["bullish_win_20d"]),
            _fmt_opt_pct(row["spread_20d"]),
        ]
        for row in overall_summaries
    ]

    t2_cols = [
        "Ticker",
        "Model",
        "Days",
        "Ret%",
        "Sharpe",
        "MaxDD%",
        "Exp%",
        "BULL 20d",
        "Win%",
        "Spread",
    ]
    t2_rows: list[list[str]] = []
    for bh in bh_summaries:
        ticker = bh["ticker"]
        ticker_models = [
            row for row in per_ticker_summaries if row["ticker"] == ticker
        ]
        for row in ticker_models:
            t2_rows.append(
                [
                    row["ticker"],
                    row["model"],
                    str(row["days"]),
                    f"{row['total_return_pct']:+.2f}%",
                    f"{row['sharpe']:.2f}",
                    f"{row['max_drawdown_pct']:+.2f}%",
                    f"{row['exposure_pct']:.1f}%",
                    _fmt_opt_pct(row["bullish_mean_20d"]),
                    _fmt_opt_win(row["bullish_win_20d"]),
                    _fmt_opt_pct(row["spread_20d"]),
                ]
            )
        t2_rows.append(
            [
                ticker,
                "Buy & Hold",
                str(bh["days"]),
                f"{bh['total_return_pct']:+.2f}%",
                f"{bh['sharpe']:.2f}",
                f"{bh['max_drawdown_pct']:+.2f}%",
                "100.0%",
                "N/A",
                "N/A",
                "N/A",
            ]
        )

    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle(
        f"Model 1 (Company Surveyor) — Walk-Forward ML Benchmark {mode_tag}",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.925,
        (
            f"Run: {run_dt.strftime('%Y-%m-%d %H:%M:%S')}  |  "
            f"Features: {len(FEATURE_COLUMNS)} (Tech + ^NSEI)  |  "
            f"retrain={retrain_every}, window=[{min_train_rows}, {max_train_rows}] (20d purge)  |  "
            f"BULL>={bullish_threshold:.1f}, BEAR<{bearish_threshold:.1f}"
        ),
        ha="center",
        va="center",
        fontsize=8.5,
        color="#34495e",
    )

    gs = fig.add_gridspec(
        2,
        1,
        height_ratios=[
            max(1.2, (len(t1_rows) + 1) * 0.30),
            max(2.6, (len(t2_rows) + 1) * 0.24),
        ],
        hspace=0.22,
        left=0.03,
        right=0.97,
        top=0.87,
        bottom=0.03,
    )
    ax_t1 = fig.add_subplot(gs[0, 0])
    ax_t2 = fig.add_subplot(gs[1, 0])

    _style_pdf_table(
        ax_t1,
        t1_cols,
        t1_rows,
        title="Table 1: Overall Model Comparison (All Tickers)",
        font_size=8.0,
        scale_y=1.22,
        accent_labels={"LogReg_HistGB_Ensemble"},
    )
    _style_pdf_table(
        ax_t2,
        t2_cols,
        t2_rows,
        title="Table 2: Per-Ticker Strategy vs. Buy & Hold",
        font_size=7.0,
        scale_y=1.08,
        highlight_label="Buy & Hold",
        accent_labels={"LogReg_HistGB_Ensemble"},
    )
    return fig


def save_pdf_report(
    combined_df: pd.DataFrame,
    overall_summaries: list[dict[str, Any]],
    per_ticker_summaries: list[dict[str, Any]],
    bh_summaries: list[dict[str, Any]],
    retrain_every: int,
    min_train_rows: int,
    max_train_rows: int,
    bullish_threshold: float,
    bearish_threshold: float,
    mode_tag: str,
    run_dt: datetime,
    reports_dir: Path = REPORTS_DIR,
) -> tuple[Path, Path]:
    """Export 2-page landscape PDF benchmark report and update latest copy."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    timestamp_str = run_dt.strftime("%Y%m%d_%H%M%S")
    timestamped_pdf = reports_dir / f"surveyor_ml_benchmark_{timestamp_str}.pdf"
    latest_pdf = reports_dir / "surveyor_ml_benchmark_latest.pdf"

    with PdfPages(timestamped_pdf) as pdf:
        fig_p1 = _build_pdf_summary_page(
            overall_summaries=overall_summaries,
            per_ticker_summaries=per_ticker_summaries,
            bh_summaries=bh_summaries,
            run_dt=run_dt,
            retrain_every=retrain_every,
            min_train_rows=min_train_rows,
            max_train_rows=max_train_rows,
            bullish_threshold=bullish_threshold,
            bearish_threshold=bearish_threshold,
            mode_tag=mode_tag,
        )
        pdf.savefig(fig_p1, dpi=150)
        plt.close(fig_p1)

        fig_p2 = _build_equity_figure(
            combined_df=combined_df,
            per_ticker_summaries=per_ticker_summaries,
            bh_summaries=bh_summaries,
            mode_tag=mode_tag,
            figsize=(11, 8.5),
        )
        pdf.savefig(fig_p2, dpi=150)
        plt.close(fig_p2)

    shutil.copy2(timestamped_pdf, latest_pdf)
    return timestamped_pdf, latest_pdf


def print_benchmark_tables(
    overall_summaries: list[dict[str, Any]],
    per_ticker_summaries: list[dict[str, Any]],
    bh_summaries: list[dict[str, Any]],
    mode_tag: str,
    elapsed_seconds: float,
    output_csv: Path,
    timestamped_png: Path,
    latest_png: Path,
    timestamped_pdf: Path,
    latest_pdf: Path,
) -> None:
    """Print Overall Model Comparison and Per-Ticker Strategy summary tables."""
    print(f"\nCompleted ML benchmark {mode_tag} in {elapsed_seconds:.2f}s")
    print(f"CSV saved to         : {output_csv}")
    print(f"Archived PNG saved   : {timestamped_png}")
    print(f"Latest PNG saved     : {latest_png}")
    print(f"Archived PDF saved   : {timestamped_pdf}")
    print(f"Latest PDF saved     : {latest_pdf}")

    print("\n=== Table 1: Overall Model Comparison (All Tickers) ===")
    overall_header = (
        f"{'Model':<24} | {'Mean Ret':>9} | {'Mean Sharpe':>11} | "
        f"{'Mean MaxDD':>10} | {'Exposure%':>9} | {'BULL Cnt':>8} | "
        f"{'BULL 20d':>9} | {'Win%':>6} | {'Spread':>8}"
    )
    print(overall_header)
    print("-" * len(overall_header))
    for row in overall_summaries:
        print(
            f"{row['model']:<24} | "
            f"{row['mean_return_pct']:>+8.2f}% | "
            f"{row['mean_sharpe']:>11.2f} | "
            f"{row['mean_max_drawdown_pct']:>+9.2f}% | "
            f"{row['exposure_pct']:>8.1f}% | "
            f"{row['bullish_count']:>8} | "
            f"{_fmt_opt_pct(row['bullish_mean_20d']):>9} | "
            f"{_fmt_opt_win(row['bullish_win_20d']):>6} | "
            f"{_fmt_opt_pct(row['spread_20d']):>8}"
        )

    print("\n=== Table 2: Per-Ticker Strategy vs. Buy & Hold ===")
    ticker_header = (
        f"{'Ticker':<14} | {'Model':<24} | {'Days':>5} | "
        f"{'Ret%':>9} | {'Sharpe':>6} | {'MaxDD%':>9} | "
        f"{'Exp%':>6} | {'BULL 20d':>9} | {'Win%':>6} | {'Spread':>8}"
    )
    print(ticker_header)
    print("-" * len(ticker_header))
    for bh in bh_summaries:
        ticker = bh["ticker"]
        ticker_models = [
            row for row in per_ticker_summaries if row["ticker"] == ticker
        ]
        for row in ticker_models:
            print(
                f"{row['ticker']:<14} | {row['model']:<24} | {row['days']:>5} | "
                f"{row['total_return_pct']:>+8.2f}% | "
                f"{row['sharpe']:>6.2f} | "
                f"{row['max_drawdown_pct']:>+8.2f}% | "
                f"{row['exposure_pct']:>5.1f}% | "
                f"{_fmt_opt_pct(row['bullish_mean_20d']):>9} | "
                f"{_fmt_opt_win(row['bullish_win_20d']):>6} | "
                f"{_fmt_opt_pct(row['spread_20d']):>8}"
            )
        print(
            f"{ticker:<14} | {'Buy & Hold':<24} | {bh['days']:>5} | "
            f"{bh['total_return_pct']:>+8.2f}% | "
            f"{bh['sharpe']:>6.2f} | "
            f"{bh['max_drawdown_pct']:>+8.2f}% | "
            f"{bh['exposure_pct']:>5.1f}% | "
            f"{'N/A':>9} | {'N/A':>6} | {'N/A':>8}"
        )
        print("-" * len(ticker_header))


def main() -> None:
    """Parse CLI arguments and run walk-forward ML benchmark."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="Walk-forward ML benchmark for Model 1 (Company Surveyor)."
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Optional space-separated tickers (defaults to SURVEYOR_WATCHLIST keys).",
    )
    parser.add_argument(
        "--retrain-every",
        type=int,
        default=10,
        help="Retrain interval in trading days (default: 10).",
    )
    parser.add_argument(
        "--min-train-rows",
        type=int,
        default=120,
        help="Minimum post-warmup rows before first prediction (default: 120).",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=500,
        help="Maximum trailing training rows before 20d label purge (default: 500).",
    )
    parser.add_argument(
        "--bullish-threshold",
        type=float,
        default=55.0,
        help="Minimum probability score (0-100) for BULLISH signal (default: 55.0).",
    )
    parser.add_argument(
        "--bearish-threshold",
        type=float,
        default=45.0,
        help="Upper probability score bound (exclusive) for BEARISH signal (default: 45.0).",
    )
    parser.add_argument(
        "--no-hysteresis",
        action="store_true",
        help="Disable hysteresis and use binary BULLISH-only position sizing.",
    )
    args = parser.parse_args()

    if args.retrain_every < 1:
        parser.error("--retrain-every must be >= 1.")
    if args.min_train_rows < 20:
        parser.error("--min-train-rows must be >= 20.")
    if args.max_train_rows < 1:
        parser.error("--max-train-rows must be >= 1.")
    if args.bearish_threshold > args.bullish_threshold:
        parser.error("--bearish-threshold cannot exceed --bullish-threshold.")

    use_hysteresis = not args.no_hysteresis
    mode_tag = _format_mode_tag(
        bullish_threshold=args.bullish_threshold,
        bearish_threshold=args.bearish_threshold,
        use_hysteresis=use_hysteresis,
    )

    tickers = (
        [t.strip().upper() for t in args.tickers if t.strip()]
        if args.tickers is not None
        else list(settings.SURVEYOR_WATCHLIST.keys())
    )

    start_time = time.perf_counter()
    raw_by_ticker: dict[str, pd.DataFrame] = {}
    min_dates: list[pd.Timestamp] = []
    max_dates: list[pd.Timestamp] = []

    for ticker in tickers:
        raw_df = _load_raw_ohlcv(ticker)
        if raw_df is not None:
            raw_by_ticker[ticker] = raw_df
            norm_dates = _normalize_date_index(raw_df.index)
            min_dates.append(norm_dates.min())
            max_dates.append(norm_dates.max())

    if not raw_by_ticker:
        print("No valid tickers were benchmarked.")
        sys.exit(1)

    earliest_date = min(min_dates)
    latest_date = max(max_dates)
    print(
        f"Fetching {NIFTY_TICKER} macro data "
        f"({earliest_date.strftime('%Y-%m-%d')} to {latest_date.strftime('%Y-%m-%d')} "
        f"+ {NIFTY_WARMUP_CALENDAR_DAYS}d warmup)...",
        end=" ",
        flush=True,
    )
    nifty_features = _fetch_nifty_features(earliest_date, latest_date)
    print(f"loaded {len(nifty_features)} rows.", flush=True)

    ticker_dfs: list[pd.DataFrame] = []
    per_ticker_summaries: list[dict[str, Any]] = []
    bh_summaries: list[dict[str, Any]] = []

    for ticker, raw_df in raw_by_ticker.items():
        ticker_df, ticker_model_rows, bh_row = benchmark_ticker(
            ticker=ticker,
            retrain_every=args.retrain_every,
            min_train_rows=args.min_train_rows,
            max_train_rows=args.max_train_rows,
            bullish_threshold=args.bullish_threshold,
            bearish_threshold=args.bearish_threshold,
            use_hysteresis=use_hysteresis,
            nifty_features=nifty_features,
            raw_df=raw_df,
        )
        if ticker_df is not None and ticker_model_rows is not None and bh_row is not None:
            ticker_dfs.append(ticker_df)
            per_ticker_summaries.extend(ticker_model_rows)
            bh_summaries.append(bh_row)

    if not ticker_dfs:
        print("No valid tickers were benchmarked.")
        sys.exit(1)

    combined_df = pd.concat(ticker_dfs, ignore_index=True)[CSV_COLUMNS]
    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(OUTPUT_CSV_PATH, index=False)

    overall_summaries = _compute_overall_summaries(
        combined_df=combined_df,
        per_ticker_summaries=per_ticker_summaries,
    )

    run_dt = datetime.now()

    timestamped_png, latest_png = save_equity_chart(
        combined_df=combined_df,
        per_ticker_summaries=per_ticker_summaries,
        bh_summaries=bh_summaries,
        mode_tag=mode_tag,
        run_dt=run_dt,
    )

    timestamped_pdf, latest_pdf = save_pdf_report(
        combined_df=combined_df,
        overall_summaries=overall_summaries,
        per_ticker_summaries=per_ticker_summaries,
        bh_summaries=bh_summaries,
        retrain_every=args.retrain_every,
        min_train_rows=args.min_train_rows,
        max_train_rows=args.max_train_rows,
        bullish_threshold=args.bullish_threshold,
        bearish_threshold=args.bearish_threshold,
        mode_tag=mode_tag,
        run_dt=run_dt,
    )

    elapsed_seconds = time.perf_counter() - start_time
    print_benchmark_tables(
        overall_summaries=overall_summaries,
        per_ticker_summaries=per_ticker_summaries,
        bh_summaries=bh_summaries,
        mode_tag=mode_tag,
        elapsed_seconds=elapsed_seconds,
        output_csv=OUTPUT_CSV_PATH,
        timestamped_png=timestamped_png,
        latest_png=latest_png,
        timestamped_pdf=timestamped_pdf,
        latest_pdf=latest_pdf,
    )


if __name__ == "__main__":
    main()
