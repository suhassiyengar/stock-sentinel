"""Multi-asset leak-free walk-forward portfolio backtester for Model 1 (Company Surveyor)."""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings
from src.models.surveyor import (
    BEAR_REGIME_CAPITAL_CAP,
    BEAR_THRESHOLD,
    BULL_THRESHOLD,
    LABEL_BUFFER_DAYS,
    MAX_STOCK_WEIGHT,
    ML_FEATURE_COLUMNS,
    _build_svm_pipeline,
    _compute_inverse_vol_weights,
    _compute_nifty_features,
    _enrich_technical_features,
    _fetch_nifty_raw,
    _load_raw_ohlcv,
    _normalize_date_index,
)

MIN_WALK_FORWARD_TRAIN_ROWS = 120
OUTPUT_CSV_PATH = Path(settings.CLEANED_DATA_DIR) / "portfolio_backtest.csv"
ASSETS_DIR = Path("docs/assets")

DARK_BG = "#0f172a"
PANEL_GRID = "#1e293b"
TEXT_PRIMARY = "#f8fafc"
TEXT_MUTED = "#94a3b8"
BORDER_COLOR = "#334155"

COLOR_INV_VOL = "#10b981"
COLOR_INV_VOL_NOCAP = "#a855f7"
COLOR_EQ_WEIGHT = "#38bdf8"
COLOR_NIFTY = "#f59e0b"
COLOR_BREAKER = "#ef4444"


def _run_ticker_walk_forward(
    ticker: str,
    raw_df: pd.DataFrame,
    nifty_features: pd.DataFrame,
    retrain_every: int,
    max_train_rows: int,
    min_train_rows: int = MIN_WALK_FORWARD_TRAIN_ROWS,
) -> pd.DataFrame | None:
    """Generate zero-leakage daily SVM_RBF + 55/45 hysteresis regimes for one ticker."""
    feat_df = _enrich_technical_features(raw_df, nifty_features)
    if feat_df.empty:
        print(f"Skipping {ticker}: empty feature DataFrame.")
        return None

    feat_df = feat_df.copy()
    feat_df.index = _normalize_date_index(feat_df.index)
    feat_df = feat_df[~feat_df.index.duplicated(keep="last")].sort_index()

    close = pd.to_numeric(feat_df["Close"], errors="coerce").astype(float)
    daily_ret = close.pct_change()
    feat_df["vol_20d"] = daily_ret.rolling(window=20, min_periods=20).std(ddof=1) * np.sqrt(
        252.0
    )
    feat_df["fwd_20d"] = (close.shift(-LABEL_BUFFER_DAYS) / close) - 1.0

    valid_df = feat_df.dropna(subset=ML_FEATURE_COLUMNS + ["vol_20d"]).copy()
    start_idx = min_train_rows + LABEL_BUFFER_DAYS
    if len(valid_df) <= start_idx:
        print(
            f"Skipping {ticker}: insufficient post-warmup rows "
            f"({len(valid_df)} <= {start_idx})."
        )
        return None

    oos_days = len(valid_df) - start_idx
    print(f"Generating signals for {ticker} ({oos_days} OOS days)...", end=" ", flush=True)
    ticker_start = time.perf_counter()

    X_all = valid_df[ML_FEATURE_COLUMNS].to_numpy(dtype=float)
    fitted_pipe = None
    regime = "BEAR"
    records: list[dict[str, Any]] = []

    for step_idx, i in enumerate(range(start_idx, len(valid_df))):
        should_retrain = (step_idx % retrain_every == 0) or (fitted_pipe is None)
        if should_retrain:
            train_start = max(0, i - LABEL_BUFFER_DAYS - max_train_rows)
            train_slice = valid_df.iloc[train_start : i - LABEL_BUFFER_DAYS].dropna(
                subset=["fwd_20d"]
            )
            if not train_slice.empty:
                y_train = (train_slice["fwd_20d"] > 0.0).astype(int).to_numpy()
                class_counts = np.bincount(y_train)
                if len(class_counts) >= 2 and int(class_counts.min()) >= 5:
                    pipe = _build_svm_pipeline()
                    pipe.fit(train_slice[ML_FEATURE_COLUMNS].to_numpy(dtype=float), y_train)
                    fitted_pipe = pipe

        if fitted_pipe is None:
            continue

        pos_idx = list(fitted_pipe.classes_).index(1)
        prob_pos = float(fitted_pipe.predict_proba(X_all[i : i + 1])[0][pos_idx]) * 100.0
        ml_score = round(prob_pos, 2)

        if ml_score >= BULL_THRESHOLD:
            regime = "BULL"
        elif ml_score <= BEAR_THRESHOLD:
            regime = "BEAR"

        records.append(
            {
                "date": valid_df.index[i],
                "close": float(valid_df["Close"].iloc[i]),
                "vol_20d": float(valid_df["vol_20d"].iloc[i]),
                "ml_score": ml_score,
                "regime": regime,
            }
        )

    if not records:
        print("skipped (no valid predictions).")
        return None

    elapsed = time.perf_counter() - ticker_start
    print(f"done in {elapsed:.1f}s", flush=True)

    out_df = pd.DataFrame(records).set_index("date")
    out_df = out_df[~out_df.index.duplicated(keep="last")].sort_index()
    return out_df


def _compute_equal_weights(active_tickers: list[str]) -> dict[str, float]:
    """Allocate equal weights across active BULL stocks capped at 25% per stock."""
    if not active_tickers:
        return {}
    per_stock = min(1.0 / len(active_tickers), MAX_STOCK_WEIGHT)
    return {ticker: per_stock for ticker in active_tickers}


def _compute_inv_vol_capped_weights(
    active_vols: dict[str, float],
    nifty_bear: bool,
) -> dict[str, float]:
    """Allocate capped inverse-volatility weights with 50% total cap in Nifty BEAR."""
    if not active_vols:
        return {}
    base_weights = _compute_inverse_vol_weights(active_vols)
    cap_factor = BEAR_REGIME_CAPITAL_CAP if nifty_bear else 1.0
    return {ticker: weight * cap_factor for ticker, weight in base_weights.items()}


def _compute_target_weights(
    use_inv_vol: bool,
    use_nifty_cap: bool,
    bull_tickers: list[str],
    active_vols: dict[str, float],
    nifty_is_bear: bool,
    active_tickers: list[str],
) -> dict[str, float]:
    """Compute target allocation dict across all active tickers for a strategy variant."""
    if use_inv_vol:
        target = _compute_inv_vol_capped_weights(
            active_vols=active_vols,
            nifty_bear=(nifty_is_bear if use_nifty_cap else False),
        )
    else:
        target = _compute_equal_weights(bull_tickers)
    return {t: target.get(t, 0.0) for t in active_tickers}


def simulate_portfolios(
    ticker_signals: dict[str, pd.DataFrame],
    nifty_features: pd.DataFrame,
    capital: float,
    tx_cost_bps: float,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Align common OOS dates and run event-rebalanced drift portfolio simulations."""
    active_tickers = sorted(ticker_signals.keys())
    common_dates = nifty_features.index
    for df in ticker_signals.values():
        common_dates = common_dates.intersection(df.index)
    common_dates = common_dates.sort_values()

    if len(common_dates) < 2:
        raise RuntimeError(
            f"Insufficient common OOS trading dates across tickers ({len(common_dates)})."
        )

    closes = pd.DataFrame(
        {
            ticker: ticker_signals[ticker]["close"].reindex(common_dates).astype(float)
            for ticker in active_tickers
        },
        index=common_dates,
    )
    vols = pd.DataFrame(
        {
            ticker: ticker_signals[ticker]["vol_20d"].reindex(common_dates).astype(float)
            for ticker in active_tickers
        },
        index=common_dates,
    )
    regimes = pd.DataFrame(
        {
            ticker: ticker_signals[ticker]["regime"].reindex(common_dates)
            for ticker in active_tickers
        },
        index=common_dates,
    )

    nifty_aligned = nifty_features.reindex(common_dates)
    nifty_close = nifty_aligned["nifty_close"].astype(float)
    nifty_sma200 = nifty_aligned["nifty_sma200"].astype(float)
    nifty_bear_signal = (nifty_close < nifty_sma200).fillna(False)

    stock_daily_rets = closes.pct_change()
    nifty_daily_rets = nifty_close.pct_change()
    fee_rate = tx_cost_bps / 10000.0

    strategy_specs = [
        {
            "prefix": "inv_vol",
            "name": "Inv-Vol + Nifty Cap (Net)",
            "use_inv_vol": True,
            "use_nifty_cap": True,
        },
        {
            "prefix": "inv_vol_nocap",
            "name": "Inv-Vol (No Cap, Net)",
            "use_inv_vol": True,
            "use_nifty_cap": False,
        },
        {
            "prefix": "eq_weight",
            "name": "Equal-Weight (Net)",
            "use_inv_vol": False,
            "use_nifty_cap": False,
        },
    ]

    states: dict[str, dict[str, Any]] = {
        spec["prefix"]: {
            "drifted_weights": {t: 0.0 for t in active_tickers},
            "equity": capital,
            "peak": capital,
            "rebalances": 0,
        }
        for spec in strategy_specs
    }

    nifty_equity = capital
    nifty_peak = capital
    prev_regimes: dict[str, str] | None = None
    prev_nifty_bear: bool | None = None

    init_row: dict[str, Any] = {"date": common_dates[0].strftime("%Y-%m-%d")}
    for spec in strategy_specs:
        p = spec["prefix"]
        init_row[f"{p}_equity"] = round(capital, 2)
        init_row[f"{p}_dd_pct"] = 0.0
        init_row[f"{p}_exposure_pct"] = 0.0
        init_row[f"{p}_ret_pct"] = 0.0
        init_row[f"{p}_tx_cost_pct"] = 0.0
    init_row.update(
        {
            "nifty_equity": round(nifty_equity, 2),
            "nifty_dd_pct": 0.0,
            "nifty_exposure_pct": 100.0,
            "nifty_ret_pct": 0.0,
            "nifty_below_sma200": bool(nifty_bear_signal.iloc[0]),
            "bull_count": int((regimes.iloc[0] == "BULL").sum()),
        }
    )
    rows: list[dict[str, Any]] = [init_row]

    for k in range(1, len(common_dates)):
        sig_idx = k - 1
        cur_date = common_dates[k]

        cur_regimes = {t: str(regimes[t].iloc[sig_idx]) for t in active_tickers}
        nifty_is_bear = bool(nifty_bear_signal.iloc[sig_idx])

        regime_changed = (prev_regimes is None) or (cur_regimes != prev_regimes)
        breaker_changed = (prev_nifty_bear is None) or (
            nifty_is_bear != prev_nifty_bear
        )

        bull_tickers = [t for t in active_tickers if cur_regimes[t] == "BULL"]
        active_vols = {
            t: float(vols[t].iloc[sig_idx])
            for t in bull_tickers
            if pd.notna(vols[t].iloc[sig_idx]) and float(vols[t].iloc[sig_idx]) > 0.0
        }

        day_stock_rets_raw = stock_daily_rets.iloc[k]
        day_rets = {
            t: (
                float(day_stock_rets_raw[t])
                if pd.notna(day_stock_rets_raw[t])
                else 0.0
            )
            for t in active_tickers
        }

        row: dict[str, Any] = {"date": cur_date.strftime("%Y-%m-%d")}

        for spec in strategy_specs:
            p = spec["prefix"]
            st = states[p]
            drifted = st["drifted_weights"]

            should_rebalance = regime_changed or (
                spec["use_nifty_cap"] and breaker_changed
            )
            if should_rebalance:
                start_weights = _compute_target_weights(
                    use_inv_vol=spec["use_inv_vol"],
                    use_nifty_cap=spec["use_nifty_cap"],
                    bull_tickers=bull_tickers,
                    active_vols=active_vols,
                    nifty_is_bear=nifty_is_bear,
                    active_tickers=active_tickers,
                )
                turnover = sum(
                    abs(start_weights[t] - drifted[t]) for t in active_tickers
                )
                tx_cost = turnover * fee_rate
                st["rebalances"] += 1
            else:
                start_weights = dict(drifted)
                tx_cost = 0.0

            gross_ret = sum(start_weights[t] * day_rets[t] for t in active_tickers)
            gross_mult = 1.0 + gross_ret
            if gross_mult > 0.0:
                st["drifted_weights"] = {
                    t: max(0.0, (start_weights[t] * (1.0 + day_rets[t])) / gross_mult)
                    for t in active_tickers
                }
            else:
                st["drifted_weights"] = {t: 0.0 for t in active_tickers}

            net_ret = gross_ret - tx_cost
            st["equity"] *= 1.0 + net_ret
            st["peak"] = max(st["peak"], st["equity"])
            dd_pct = ((st["equity"] / st["peak"]) - 1.0) * 100.0
            exposure_pct = sum(start_weights.values()) * 100.0

            row[f"{p}_equity"] = round(st["equity"], 2)
            row[f"{p}_dd_pct"] = round(dd_pct, 4)
            row[f"{p}_exposure_pct"] = round(exposure_pct, 2)
            row[f"{p}_ret_pct"] = round(net_ret * 100.0, 6)
            row[f"{p}_tx_cost_pct"] = round(tx_cost * 100.0, 6)

        nifty_ret_val = nifty_daily_rets.iloc[k]
        nifty_ret = float(nifty_ret_val) if pd.notna(nifty_ret_val) else 0.0
        nifty_equity *= 1.0 + nifty_ret
        nifty_peak = max(nifty_peak, nifty_equity)
        nifty_dd = ((nifty_equity / nifty_peak) - 1.0) * 100.0

        row.update(
            {
                "nifty_equity": round(nifty_equity, 2),
                "nifty_dd_pct": round(nifty_dd, 4),
                "nifty_exposure_pct": 100.0,
                "nifty_ret_pct": round(nifty_ret * 100.0, 6),
                "nifty_below_sma200": nifty_is_bear,
                "bull_count": len(bull_tickers),
            }
        )
        rows.append(row)

        prev_regimes = cur_regimes
        prev_nifty_bear = nifty_is_bear

    backtest_df = pd.DataFrame(rows)
    active_df = backtest_df.iloc[1:]
    cal_days = (common_dates[-1] - common_dates[0]).days
    years = cal_days / 365.25 if cal_days > 0 else len(active_df) / 252.0

    summaries = [
        _summarize_strategy(
            name=spec["name"],
            equity_col=f"{spec['prefix']}_equity",
            dd_col=f"{spec['prefix']}_dd_pct",
            exp_col=f"{spec['prefix']}_exposure_pct",
            ret_col=f"{spec['prefix']}_ret_pct",
            tx_col=f"{spec['prefix']}_tx_cost_pct",
            backtest_df=backtest_df,
            active_df=active_df,
            capital=capital,
            years=years,
            rebalances=states[spec["prefix"]]["rebalances"],
        )
        for spec in strategy_specs
    ]
    summaries.append(
        _summarize_strategy(
            name="Nifty 50 Buy & Hold",
            equity_col="nifty_equity",
            dd_col="nifty_dd_pct",
            exp_col="nifty_exposure_pct",
            ret_col="nifty_ret_pct",
            tx_col=None,
            backtest_df=backtest_df,
            active_df=active_df,
            capital=capital,
            years=years,
            rebalances=1,
        )
    )
    return backtest_df, summaries


def _summarize_strategy(
    name: str,
    equity_col: str,
    dd_col: str,
    exp_col: str,
    ret_col: str,
    tx_col: str | None,
    backtest_df: pd.DataFrame,
    active_df: pd.DataFrame,
    capital: float,
    years: float,
    rebalances: int,
) -> dict[str, Any]:
    """Compute final value, return, CAGR, Sharpe, max drawdown, exposure, and tx cost."""
    final_value = float(backtest_df[equity_col].iloc[-1])
    total_ret_pct = ((final_value / capital) - 1.0) * 100.0 if capital > 0.0 else 0.0
    if years > 0.0 and final_value > 0.0 and capital > 0.0:
        cagr_pct = (((final_value / capital) ** (1.0 / years)) - 1.0) * 100.0
    else:
        cagr_pct = 0.0

    daily_rets = active_df[ret_col].astype(float) / 100.0
    std = float(daily_rets.std(ddof=1)) if len(daily_rets) > 1 else 0.0
    sharpe = (
        float((daily_rets.mean() / std) * np.sqrt(252.0))
        if len(daily_rets) > 1 and std > 0.0 and np.isfinite(std)
        else 0.0
    )
    max_dd_pct = float(backtest_df[dd_col].min())
    avg_exp_pct = float(active_df[exp_col].mean())
    total_tx_pct = float(active_df[tx_col].sum()) if tx_col is not None else 0.0

    return {
        "strategy": name,
        "final_value": final_value,
        "total_ret_pct": total_ret_pct,
        "cagr_pct": cagr_pct,
        "sharpe": sharpe,
        "max_dd_pct": max_dd_pct,
        "avg_exp_pct": avg_exp_pct,
        "total_tx_pct": total_tx_pct,
        "rebalances": rebalances,
    }


def print_summary_table(
    summaries: list[dict[str, Any]],
    backtest_df: pd.DataFrame,
    capital: float,
    retrain_every: int,
    max_train_rows: int,
    tx_cost_bps: float,
    csv_path: Path,
    timestamped_png: Path,
    latest_png: Path,
) -> None:
    """Print strategy comparison metrics and saved artifact paths."""
    start_date = backtest_df["date"].iloc[0]
    end_date = backtest_df["date"].iloc[-1]
    oos_days = len(backtest_df) - 1
    breaker_days = int(backtest_df["nifty_below_sma200"].iloc[1:].sum())

    print(
        f"\nWalk-Forward Portfolio Backtest ({start_date} to {end_date}, "
        f"{oos_days} trading days | Circuit Breaker Active: {breaker_days} days)"
    )
    rebalance_info = " | ".join(
        f"{row['strategy']}: {row['rebalances']} rebal"
        for row in summaries[:-1]
    )
    print(
        f"Capital: Rs {capital:,.2f} | retrain_every={retrain_every} | "
        f"max_train_rows={max_train_rows} | tx_cost={tx_cost_bps:.1f} bps/side"
    )
    print(f"Event-Driven Drift Rebalances: {rebalance_info}\n")

    header = (
        f"{'Strategy':<26} | {'Final Value (₹)':>15} | {'Total Ret%':>10} | "
        f"{'CAGR%':>7} | {'Sharpe':>6} | {'MaxDD%':>8} | "
        f"{'Avg Exp%':>8} | {'Total Tx Cost%':>14}"
    )
    print(header)
    print("-" * len(header))
    for row in summaries:
        print(
            f"{row['strategy']:<26} | "
            f"{row['final_value']:>15,.2f} | "
            f"{row['total_ret_pct']:>+9.2f}% | "
            f"{row['cagr_pct']:>+6.2f}% | "
            f"{row['sharpe']:>6.2f} | "
            f"{row['max_dd_pct']:>+7.2f}% | "
            f"{row['avg_exp_pct']:>7.1f}% | "
            f"{row['total_tx_pct']:>13.2f}%"
        )

    print(f"\nCSV saved to         : {csv_path}")
    print(f"Archived PNG saved   : {timestamped_png}")
    print(f"Latest PNG saved     : {latest_png}")


def _extract_true_spans(
    dates: pd.Series,
    mask: pd.Series,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Find contiguous [start, end] date spans where boolean mask is True."""
    spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    span_start: pd.Timestamp | None = None
    prev_date: pd.Timestamp | None = None

    for dt, active in zip(dates, mask):
        if bool(active):
            if span_start is None:
                span_start = dt
            prev_date = dt
        elif span_start is not None and prev_date is not None:
            spans.append((span_start, prev_date))
            span_start = None
            prev_date = None

    if span_start is not None and prev_date is not None:
        spans.append((span_start, prev_date))
    return spans


def _style_dark_axis(ax: plt.Axes) -> None:
    """Apply consistent dark-mode #0f172a theme styling to an axis."""
    ax.set_facecolor(DARK_BG)
    ax.grid(True, color=PANEL_GRID, linestyle="-", linewidth=0.8)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(BORDER_COLOR)
        spine.set_linewidth(0.8)


def save_dashboard_chart(
    backtest_df: pd.DataFrame,
    summaries: list[dict[str, Any]],
    capital: float,
    run_dt: datetime,
    assets_dir: Path = ASSETS_DIR,
) -> tuple[Path, Path]:
    """Build and save dark-theme 3-panel 150-DPI portfolio performance dashboard."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    timestamp_str = run_dt.strftime("%Y%m%d_%H%M%S")
    timestamped_png = assets_dir / f"portfolio_backtest_{timestamp_str}.png"
    latest_png = assets_dir / "portfolio_backtest_latest.png"

    dates = pd.to_datetime(backtest_df["date"])
    summary_map = {row["strategy"]: row for row in summaries}
    iv_meta = summary_map["Inv-Vol + Nifty Cap (Net)"]
    iv_nc_meta = summary_map["Inv-Vol (No Cap, Net)"]
    eq_meta = summary_map["Equal-Weight (Net)"]
    nf_meta = summary_map["Nifty 50 Buy & Hold"]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(14, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.3, 1.1], "hspace": 0.16},
    )
    fig.patch.set_facecolor(DARK_BG)

    ax_eq, ax_dd, ax_exp = axes
    for ax in axes:
        _style_dark_axis(ax)

    ax_eq.axhline(capital, color="#475569", linestyle=":", linewidth=1.0)
    ax_eq.plot(
        dates,
        backtest_df["inv_vol_equity"],
        color=COLOR_INV_VOL,
        linewidth=2.3,
        label=(
            f"Inv-Vol + Nifty Cap (Net)  "
            f"[Ret: {iv_meta['total_ret_pct']:+.2f}%, Sharpe: {iv_meta['sharpe']:.2f}, "
            f"MaxDD: {iv_meta['max_dd_pct']:+.2f}%]"
        ),
    )
    ax_eq.plot(
        dates,
        backtest_df["inv_vol_nocap_equity"],
        color=COLOR_INV_VOL_NOCAP,
        linewidth=2.0,
        label=(
            f"Inv-Vol (No Cap, Net)  "
            f"[Ret: {iv_nc_meta['total_ret_pct']:+.2f}%, Sharpe: {iv_nc_meta['sharpe']:.2f}, "
            f"MaxDD: {iv_nc_meta['max_dd_pct']:+.2f}%]"
        ),
    )
    ax_eq.plot(
        dates,
        backtest_df["eq_weight_equity"],
        color=COLOR_EQ_WEIGHT,
        linewidth=1.7,
        label=(
            f"Equal-Weight (Net)  "
            f"[Ret: {eq_meta['total_ret_pct']:+.2f}%, Sharpe: {eq_meta['sharpe']:.2f}, "
            f"MaxDD: {eq_meta['max_dd_pct']:+.2f}%]"
        ),
    )
    ax_eq.plot(
        dates,
        backtest_df["nifty_equity"],
        color=COLOR_NIFTY,
        linestyle="--",
        linewidth=1.6,
        alpha=0.9,
        label=(
            f"Nifty 50 Buy & Hold  "
            f"[Ret: {nf_meta['total_ret_pct']:+.2f}%, Sharpe: {nf_meta['sharpe']:.2f}, "
            f"MaxDD: {nf_meta['max_dd_pct']:+.2f}%]"
        ),
    )
    ax_eq.set_title(
        "Portfolio Equity Curve (₹)",
        color=TEXT_PRIMARY,
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax_eq.set_ylabel("Portfolio Value (₹)", color=TEXT_PRIMARY, fontsize=9.5, fontweight="bold")
    ax_eq.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"₹{x:,.0f}"))
    ax_eq.legend(
        loc="upper left",
        frameon=True,
        facecolor="#1e293b",
        edgecolor=BORDER_COLOR,
        labelcolor=TEXT_PRIMARY,
        fontsize=8.3,
    )

    ax_dd.axhline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    ax_dd.plot(
        dates,
        backtest_df["inv_vol_dd_pct"],
        color=COLOR_INV_VOL,
        linewidth=2.0,
        label="Inv-Vol + Nifty Cap (Net)",
    )
    ax_dd.fill_between(
        dates,
        backtest_df["inv_vol_dd_pct"],
        0.0,
        color=COLOR_INV_VOL,
        alpha=0.14,
    )
    ax_dd.plot(
        dates,
        backtest_df["inv_vol_nocap_dd_pct"],
        color=COLOR_INV_VOL_NOCAP,
        linewidth=1.7,
        alpha=0.9,
        label="Inv-Vol (No Cap, Net)",
    )
    ax_dd.plot(
        dates,
        backtest_df["eq_weight_dd_pct"],
        color=COLOR_EQ_WEIGHT,
        linewidth=1.5,
        alpha=0.9,
        label="Equal-Weight (Net)",
    )
    ax_dd.plot(
        dates,
        backtest_df["nifty_dd_pct"],
        color=COLOR_NIFTY,
        linestyle="--",
        linewidth=1.5,
        alpha=0.85,
        label="Nifty 50 Buy & Hold",
    )
    ax_dd.set_title(
        "Underwater Drawdown (% Below Peak)",
        color=TEXT_PRIMARY,
        fontsize=11.0,
        fontweight="bold",
        loc="left",
        pad=6,
    )
    ax_dd.set_ylabel("Drawdown (%)", color=TEXT_PRIMARY, fontsize=9.5, fontweight="bold")
    ax_dd.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax_dd.legend(
        loc="lower left",
        ncol=4,
        frameon=True,
        facecolor="#1e293b",
        edgecolor=BORDER_COLOR,
        labelcolor=TEXT_PRIMARY,
        fontsize=8.0,
    )

    breaker_spans = _extract_true_spans(
        dates.iloc[1:], backtest_df["nifty_below_sma200"].iloc[1:]
    )
    for idx, (start_dt, end_dt) in enumerate(breaker_spans):
        ax_exp.axvspan(
            start_dt,
            end_dt + pd.Timedelta(days=1),
            color=COLOR_BREAKER,
            alpha=0.22,
            label="^NSEI < 200-SMA (50% Cap)" if idx == 0 else None,
        )

    ax_exp.axhline(50.0, color=COLOR_BREAKER, linestyle=":", linewidth=1.0, alpha=0.65)
    ax_exp.plot(
        dates.iloc[1:],
        backtest_df["inv_vol_exposure_pct"].iloc[1:],
        color=COLOR_INV_VOL,
        linewidth=1.8,
        label="Inv-Vol + Nifty Cap Exp%",
    )
    ax_exp.fill_between(
        dates.iloc[1:],
        0.0,
        backtest_df["inv_vol_exposure_pct"].iloc[1:],
        color=COLOR_INV_VOL,
        alpha=0.25,
    )
    ax_exp.plot(
        dates.iloc[1:],
        backtest_df["inv_vol_nocap_exposure_pct"].iloc[1:],
        color=COLOR_INV_VOL_NOCAP,
        linestyle="--",
        linewidth=1.4,
        alpha=0.85,
        label="Inv-Vol (No Cap) Exp%",
    )
    ax_exp.plot(
        dates.iloc[1:],
        backtest_df["eq_weight_exposure_pct"].iloc[1:],
        color=COLOR_EQ_WEIGHT,
        linestyle=":",
        linewidth=1.3,
        alpha=0.8,
        label="Equal-Weight Exp%",
    )
    ax_exp.set_ylim(-2.0, 108.0)
    ax_exp.set_yticks([0, 25, 50, 75, 100])
    ax_exp.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax_exp.set_title(
        "Daily Portfolio Exposure (%) & Nifty 50 200-SMA Circuit Breaker",
        color=TEXT_PRIMARY,
        fontsize=11.0,
        fontweight="bold",
        loc="left",
        pad=6,
    )
    ax_exp.set_ylabel("Exposure (%)", color=TEXT_PRIMARY, fontsize=9.5, fontweight="bold")
    ax_exp.set_xlabel("Date", color=TEXT_PRIMARY, fontsize=9.5, fontweight="bold")
    ax_exp.legend(
        loc="upper right",
        ncol=4,
        frameon=True,
        facecolor="#1e293b",
        edgecolor=BORDER_COLOR,
        labelcolor=TEXT_PRIMARY,
        fontsize=7.8,
    )

    locator = mdates.AutoDateLocator()
    ax_exp.xaxis.set_major_locator(locator)
    ax_exp.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    fig.suptitle(
        "Stock Sentinel (Model 1) — Walk-Forward Portfolio Backtest (Event-Rebalanced)",
        color=TEXT_PRIMARY,
        fontsize=13.5,
        fontweight="bold",
        y=0.965,
    )
    fig.subplots_adjust(top=0.91, bottom=0.06, left=0.075, right=0.975)

    fig.savefig(
        timestamped_png,
        dpi=150,
        bbox_inches="tight",
        facecolor=DARK_BG,
    )
    plt.close(fig)
    shutil.copy2(timestamped_png, latest_png)
    return timestamped_png, latest_png


def main() -> None:
    """Run leak-free walk-forward portfolio backtest across watchlist stocks."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="Walk-forward portfolio backtest for Model 1 (Company Surveyor)."
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=100000.0,
        help="Starting capital in INR (default: 100000.0).",
    )
    parser.add_argument(
        "--retrain-every",
        type=int,
        default=60,
        help="Retrain interval in trading days per ticker (default: 60).",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=500,
        help="Maximum trailing labeled training rows per fit (default: 500).",
    )
    parser.add_argument(
        "--tx-cost-bps",
        type=float,
        default=10.0,
        help="Transaction cost in bps per side applied to daily turnover (default: 10.0).",
    )
    args = parser.parse_args()

    if args.capital <= 0.0:
        parser.error("--capital must be > 0.")
    if args.retrain_every < 1:
        parser.error("--retrain-every must be >= 1.")
    if args.max_train_rows < 20:
        parser.error("--max-train-rows must be >= 20.")
    if args.tx_cost_bps < 0.0:
        parser.error("--tx-cost-bps cannot be negative.")

    tickers = list(settings.SURVEYOR_WATCHLIST.keys())
    raw_by_ticker: dict[str, pd.DataFrame] = {}
    min_dates: list[pd.Timestamp] = []
    max_dates: list[pd.Timestamp] = []

    for ticker in tickers:
        raw_df = _load_raw_ohlcv(ticker)
        if raw_df.empty:
            print(f"Skipping {ticker}: OHLCV file missing or empty.")
            continue
        raw_by_ticker[ticker] = raw_df
        norm_dates = _normalize_date_index(raw_df.index)
        min_dates.append(norm_dates.min())
        max_dates.append(norm_dates.max())

    if not raw_by_ticker:
        print("No valid ticker OHLCV files found.")
        sys.exit(1)

    earliest_date = min(min_dates)
    latest_date = max(max_dates)
    print(
        f"Fetching ^NSEI data ({earliest_date:%Y-%m-%d} to {latest_date:%Y-%m-%d} "
        "+ warmup)...",
        end=" ",
        flush=True,
    )
    nifty_raw = _fetch_nifty_raw(earliest_date, latest_date)
    nifty_features = _compute_nifty_features(nifty_raw)
    print(f"loaded {len(nifty_features)} rows.", flush=True)

    ticker_signals: dict[str, pd.DataFrame] = {}
    for ticker, raw_df in raw_by_ticker.items():
        sig_df = _run_ticker_walk_forward(
            ticker=ticker,
            raw_df=raw_df,
            nifty_features=nifty_features,
            retrain_every=args.retrain_every,
            max_train_rows=args.max_train_rows,
        )
        if sig_df is not None:
            ticker_signals[ticker] = sig_df

    if not ticker_signals:
        print("No tickers had sufficient data for walk-forward simulation.")
        sys.exit(1)

    backtest_df, summaries = simulate_portfolios(
        ticker_signals=ticker_signals,
        nifty_features=nifty_features,
        capital=args.capital,
        tx_cost_bps=args.tx_cost_bps,
    )

    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    backtest_df.to_csv(OUTPUT_CSV_PATH, index=False)

    run_dt = datetime.now()
    timestamped_png, latest_png = save_dashboard_chart(
        backtest_df=backtest_df,
        summaries=summaries,
        capital=args.capital,
        run_dt=run_dt,
    )

    print_summary_table(
        summaries=summaries,
        backtest_df=backtest_df,
        capital=args.capital,
        retrain_every=args.retrain_every,
        max_train_rows=args.max_train_rows,
        tx_cost_bps=args.tx_cost_bps,
        csv_path=OUTPUT_CSV_PATH,
        timestamped_png=timestamped_png,
        latest_png=latest_png,
    )


if __name__ == "__main__":
    main()
