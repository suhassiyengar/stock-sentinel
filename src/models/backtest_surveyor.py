"""Walk-forward historical backtester for Model 1 (Company Surveyor)."""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings
from src.features.company_features import compute_technical_features, score_technicals

DEFAULT_OUTPUT_CSV = Path(settings.CLEANED_DATA_DIR) / "surveyor_backtest.csv"
DEFAULT_OUTPUT_CHART = Path("docs/assets/surveyor_backtest_equity.png")
DEFAULT_REPORTS_DIR = Path("docs/reports")

SIGNALS_ORDER = ("BULLISH", "NEUTRAL", "BEARISH")

SIGNAL_COLORS: dict[str, str] = {
    "BULLISH": "#2ecc71",
    "NEUTRAL": "#95a5a6",
    "BEARISH": "#e74c3c",
}

BACKTEST_CSV_COLUMNS = [
    "date",
    "ticker",
    "close",
    "tech_score",
    "signal",
    "fwd_5d",
    "fwd_20d",
    "strat_cum_return",
    "bh_cum_return",
]


def _classify_signal(
    tech_score: float, bullish_threshold: float, bearish_threshold: float
) -> str:
    """Map technical score to BULLISH, NEUTRAL, or BEARISH."""
    if tech_score >= bullish_threshold:
        return "BULLISH"
    if tech_score < bearish_threshold:
        return "BEARISH"
    return "NEUTRAL"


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


def _compute_signal_stats(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute forward 5d/20d return statistics grouped by signal."""
    stats: list[dict[str, Any]] = []
    for signal in SIGNALS_ORDER:
        sub = df[df["signal"] == signal]
        count = len(sub)
        fwd_5d_valid = sub["fwd_5d"].dropna()
        fwd_20d_valid = sub["fwd_20d"].dropna()

        mean_5d = (
            float(fwd_5d_valid.mean() * 100.0) if not fwd_5d_valid.empty else None
        )
        mean_20d = (
            float(fwd_20d_valid.mean() * 100.0) if not fwd_20d_valid.empty else None
        )
        win_rate_20d = (
            float((fwd_20d_valid > 0.0).mean() * 100.0)
            if not fwd_20d_valid.empty
            else None
        )

        stats.append(
            {
                "signal": signal,
                "count": count,
                "mean_5d_pct": mean_5d,
                "mean_20d_pct": mean_20d,
                "win_rate_20d_pct": win_rate_20d,
            }
        )
    return stats


def backtest_ticker(
    ticker: str,
    bullish_threshold: float,
    bearish_threshold: float,
) -> tuple[pd.DataFrame, dict[str, Any]] | tuple[None, None]:
    """Run walk-forward technical backtest for one ticker with zero look-ahead."""
    ohlcv_path = Path(settings.COMPANY_DATA_DIR) / f"{ticker}_ohlcv.csv"
    if not ohlcv_path.exists() or ohlcv_path.stat().st_size == 0:
        print(f"Skipping {ticker}: OHLCV file not found or empty ({ohlcv_path}).")
        return None, None

    raw_df = pd.read_csv(ohlcv_path, index_col=0, parse_dates=True)
    if raw_df.empty:
        print(f"Skipping {ticker}: OHLCV DataFrame is empty.")
        return None, None

    features_df = compute_technical_features(raw_df)
    if len(features_df) <= 200:
        print(
            f"Skipping {ticker}: insufficient rows ({len(features_df)}) for 200d warmup."
        )
        return None, None

    close_series = features_df["Close"].astype(float)
    fwd_5d_series = (close_series.shift(-5) / close_series) - 1.0
    fwd_20d_series = (close_series.shift(-20) / close_series) - 1.0
    next_1d_series = (close_series.shift(-1) / close_series) - 1.0

    records: list[dict[str, Any]] = []
    strat_returns_list: list[float] = []
    bh_returns_list: list[float] = []

    for i in range(200, len(features_df)):
        row = features_df.iloc[i]
        if pd.isna(row["sma_200"]):
            continue

        scored = score_technicals(features_df.iloc[: i + 1])
        tech_score = float(scored["technical_score"])
        signal = _classify_signal(
            tech_score, bullish_threshold, bearish_threshold
        )

        position = 1.0 if signal == "BULLISH" else 0.0
        next_1d_val = next_1d_series.iloc[i]
        if pd.isna(next_1d_val):
            strat_ret = np.nan
            bh_ret = np.nan
        else:
            bh_ret = float(next_1d_val)
            strat_ret = position * bh_ret

        strat_returns_list.append(strat_ret)
        bh_returns_list.append(bh_ret)

        idx_val = features_df.index[i]
        date_str = (
            idx_val.strftime("%Y-%m-%d")
            if hasattr(idx_val, "strftime")
            else str(idx_val)[:10]
        )

        fwd_5_val = fwd_5d_series.iloc[i]
        fwd_20_val = fwd_20d_series.iloc[i]

        records.append(
            {
                "date": date_str,
                "ticker": ticker,
                "close": round(float(close_series.iloc[i]), 4),
                "tech_score": tech_score,
                "signal": signal,
                "fwd_5d": round(float(fwd_5_val), 6) if pd.notna(fwd_5_val) else np.nan,
                "fwd_20d": round(float(fwd_20_val), 6)
                if pd.notna(fwd_20_val)
                else np.nan,
            }
        )

    if not records:
        print(f"Skipping {ticker}: no post-warmup rows with valid sma_200.")
        return None, None

    strat_series = pd.Series(strat_returns_list, dtype=float)
    bh_series = pd.Series(bh_returns_list, dtype=float)

    strat_cum = ((1.0 + strat_series.fillna(0.0)).cumprod() - 1.0).round(6)
    bh_cum = ((1.0 + bh_series.fillna(0.0)).cumprod() - 1.0).round(6)

    ticker_df = pd.DataFrame(records)
    ticker_df["strat_cum_return"] = strat_cum.to_numpy()
    ticker_df["bh_cum_return"] = bh_cum.to_numpy()

    strat_perf = _compute_performance_metrics(strat_series)
    bh_perf = _compute_performance_metrics(bh_series)

    summary = {
        "ticker": ticker,
        "days": len(ticker_df),
        "strategy": strat_perf,
        "buy_and_hold": bh_perf,
        "signal_stats": _compute_signal_stats(ticker_df),
    }
    return ticker_df, summary


def _fmt_pct(value: float | None) -> str:
    """Format an optional percentage value cleanly."""
    if value is None:
        return "N/A"
    return f"{value:+.2f}%"


def _fmt_win(value: float | None) -> str:
    """Format an optional win rate percentage cleanly."""
    if value is None:
        return "N/A"
    return f"{value:.1f}%"


def _build_equity_figure(
    combined_df: pd.DataFrame,
    summaries: list[dict[str, Any]],
    figsize: tuple[float, float],
) -> plt.Figure:
    """Build multi-panel Strategy vs Buy & Hold cumulative return figure."""
    n_panels = len(summaries)
    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=figsize,
        squeeze=False,
    )

    for idx, summary in enumerate(summaries):
        ax = axes[idx, 0]
        ticker = summary["ticker"]
        sub = combined_df[combined_df["ticker"] == ticker].copy()
        dates = pd.to_datetime(sub["date"])
        strat_pct = sub["strat_cum_return"].astype(float) * 100.0
        bh_pct = sub["bh_cum_return"].astype(float) * 100.0

        sp = summary["strategy"]
        bp = summary["buy_and_hold"]

        ax.plot(
            dates,
            strat_pct,
            color="#2ecc71",
            linewidth=2.0,
            label=(
                f"Surveyor BULLISH-Only "
                f"(Ret: {sp['total_return_pct']:+.2f}%, "
                f"Sharpe: {sp['sharpe']:.2f}, "
                f"MaxDD: {sp['max_drawdown_pct']:.2f}%)"
            ),
        )
        ax.plot(
            dates,
            bh_pct,
            color="#34495e",
            linestyle="--",
            linewidth=1.6,
            alpha=0.85,
            label=(
                f"Buy & Hold "
                f"(Ret: {bp['total_return_pct']:+.2f}%, "
                f"Sharpe: {bp['sharpe']:.2f}, "
                f"MaxDD: {bp['max_drawdown_pct']:.2f}%)"
            ),
        )
        ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
        ax.set_title(
            f"{ticker} — Walk-Forward Equity Curve ({summary['days']} trading days)",
            fontsize=10.5,
            fontweight="bold",
            pad=6,
        )
        ax.set_ylabel("Cum. Return (%)", fontsize=9, fontweight="bold")
        ax.legend(loc="upper left", frameon=True, fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.tick_params(axis="both", labelsize=8)

    axes[-1, 0].set_xlabel("Date", fontsize=9.5, fontweight="bold")
    fig.suptitle(
        "Model 1 (Company Surveyor: Trend + Pullback) — Walk-Forward Equity Curves",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    return fig


def save_equity_chart(
    combined_df: pd.DataFrame,
    summaries: list[dict[str, Any]],
    output_chart: Path,
) -> Path:
    """Generate and save a 150-DPI multi-panel equity curve PNG."""
    output_chart.parent.mkdir(parents=True, exist_ok=True)
    fig = _build_equity_figure(
        combined_df=combined_df,
        summaries=summaries,
        figsize=(12, 4.2 * len(summaries)),
    )
    fig.savefig(output_chart, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_chart


def _style_pdf_table(
    ax: plt.Axes,
    col_labels: list[str],
    cell_rows: list[list[str]],
    title: str,
    highlight_scopes: set[str] | None = None,
) -> None:
    """Render a clean styled Matplotlib table onto an axes object."""
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=8)

    table = ax.table(
        cellText=cell_rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.35)

    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#d5d8dc")
        cell.set_linewidth(0.6)
        if row_idx == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            scope_val = cell_rows[row_idx - 1][0]
            if highlight_scopes and scope_val in highlight_scopes:
                cell.set_facecolor("#eaf2f8")
                cell.set_text_props(fontweight="bold")
            elif row_idx % 2 == 0:
                cell.set_facecolor("#f8f9fa")
            else:
                cell.set_facecolor("#ffffff")


def _build_pdf_summary_page(
    combined_df: pd.DataFrame,
    summaries: list[dict[str, Any]],
    run_dt: datetime,
    bullish_threshold: float,
    bearish_threshold: float,
) -> plt.Figure:
    """Build Page 1 (Validation Summary) of the PDF validation report."""
    t1_cols = ["Scope", "Signal", "Count", "Mean 5d", "Mean 20d", "20d Win%"]
    t1_rows: list[list[str]] = []
    for summary in summaries:
        ticker = summary["ticker"]
        for row in summary["signal_stats"]:
            t1_rows.append(
                [
                    ticker,
                    row["signal"],
                    str(row["count"]),
                    _fmt_pct(row["mean_5d_pct"]),
                    _fmt_pct(row["mean_20d_pct"]),
                    _fmt_win(row["win_rate_20d_pct"]),
                ]
            )
    for row in _compute_signal_stats(combined_df):
        t1_rows.append(
            [
                "ALL",
                row["signal"],
                str(row["count"]),
                _fmt_pct(row["mean_5d_pct"]),
                _fmt_pct(row["mean_20d_pct"]),
                _fmt_win(row["win_rate_20d_pct"]),
            ]
        )

    t2_cols = [
        "Ticker",
        "Days",
        "Strat Ret",
        "Strat Sharpe",
        "Strat MaxDD",
        "B&H Ret",
        "B&H Sharpe",
        "B&H MaxDD",
    ]
    t2_rows: list[list[str]] = []
    for summary in summaries:
        sp = summary["strategy"]
        bp = summary["buy_and_hold"]
        t2_rows.append(
            [
                summary["ticker"],
                str(summary["days"]),
                f"{sp['total_return_pct']:+.2f}%",
                f"{sp['sharpe']:.2f}",
                f"{sp['max_drawdown_pct']:+.2f}%",
                f"{bp['total_return_pct']:+.2f}%",
                f"{bp['sharpe']:.2f}",
                f"{bp['max_drawdown_pct']:+.2f}%",
            ]
        )

    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle(
        "Model 1 — Company Surveyor: Trend + Pullback (Validation Summary)",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.925,
        (
            f"Run Timestamp: {run_dt.strftime('%Y-%m-%d %H:%M:%S')}   |   "
            f"Thresholds: BULLISH >= {bullish_threshold:.1f}, "
            f"BEARISH < {bearish_threshold:.1f}"
        ),
        ha="center",
        va="center",
        fontsize=9.5,
        color="#34495e",
    )

    gs = fig.add_gridspec(
        2,
        1,
        height_ratios=[max(1.4, len(t1_rows) * 0.25), max(0.9, (len(t2_rows) + 1) * 0.30)],
        hspace=0.28,
        left=0.05,
        right=0.95,
        top=0.87,
        bottom=0.04,
    )
    ax_t1 = fig.add_subplot(gs[0, 0])
    ax_t2 = fig.add_subplot(gs[1, 0])

    _style_pdf_table(
        ax_t1,
        t1_cols,
        t1_rows,
        title="Table 1: Signal Predictive Power",
        highlight_scopes={"ALL"},
    )
    _style_pdf_table(
        ax_t2,
        t2_cols,
        t2_rows,
        title="Table 2: Strategy vs. Buy & Hold Performance",
    )
    return fig


def _build_pdf_signal_charts_page(
    combined_df: pd.DataFrame,
    summaries: list[dict[str, Any]],
) -> plt.Figure:
    """Build Page 3 (1x2 bar charts of Mean 20d Return and 20d Win Rate)."""
    overall_stats = _compute_signal_stats(combined_df)
    scopes: list[tuple[str, list[dict[str, Any]]]] = [
        (summary["ticker"], summary["signal_stats"]) for summary in summaries
    ]
    scopes.append(("ALL", overall_stats))

    scope_labels = [scope for scope, _ in scopes]
    x = np.arange(len(scope_labels))
    width = 0.25

    fig, (ax_ret, ax_win) = plt.subplots(1, 2, figsize=(11, 8.5))

    ret_values_all: list[float] = []
    for sig_idx, signal in enumerate(SIGNALS_ORDER):
        offset = (sig_idx - 1) * width
        ret_vals: list[float] = []
        win_vals: list[float] = []
        ret_labels: list[str] = []
        win_labels: list[str] = []

        for _, stats_list in scopes:
            stat = next(item for item in stats_list if item["signal"] == signal)
            r_val = stat["mean_20d_pct"]
            w_val = stat["win_rate_20d_pct"]
            if r_val is None:
                ret_vals.append(0.0)
                ret_labels.append("N/A")
            else:
                ret_vals.append(r_val)
                ret_labels.append(f"{r_val:+.1f}%")
                ret_values_all.append(r_val)

            if w_val is None:
                win_vals.append(0.0)
                win_labels.append("N/A")
            else:
                win_vals.append(w_val)
                win_labels.append(f"{w_val:.1f}%")

        bars_ret = ax_ret.bar(
            x + offset,
            ret_vals,
            width,
            color=SIGNAL_COLORS[signal],
            label=signal,
        )
        ax_ret.bar_label(
            bars_ret,
            labels=ret_labels,
            padding=3,
            fontsize=7.0,
            fontweight="bold",
        )

        bars_win = ax_win.bar(
            x + offset,
            win_vals,
            width,
            color=SIGNAL_COLORS[signal],
            label=signal,
        )
        ax_win.bar_label(
            bars_win,
            labels=win_labels,
            padding=3,
            fontsize=7.0,
            fontweight="bold",
        )

    min_ret = min(ret_values_all, default=0.0)
    max_ret = max(ret_values_all, default=0.0)
    y_pad = max(1.5, (max_ret - min_ret) * 0.22)
    ax_ret.set_ylim(min(0.0, min_ret) - y_pad, max(0.0, max_ret) + y_pad)
    ax_ret.axhline(0.0, color="black", linewidth=0.9)
    ax_ret.set_xticks(x)
    ax_ret.set_xticklabels(scope_labels, fontsize=9, fontweight="bold")
    ax_ret.set_ylabel("Mean 20-Day Forward Return (%)", fontsize=10, fontweight="bold")
    ax_ret.set_title("Mean 20-Day Forward Return (%)", fontsize=11, fontweight="bold")
    ax_ret.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax_ret.grid(axis="y", linestyle=":", alpha=0.5)

    ax_win.axhline(
        50.0,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label="50% Baseline",
    )
    ax_win.set_ylim(0.0, 115.0)
    ax_win.set_xticks(x)
    ax_win.set_xticklabels(scope_labels, fontsize=9, fontweight="bold")
    ax_win.set_ylabel("20-Day Win Rate (%)", fontsize=10, fontweight="bold")
    ax_win.set_title("20-Day Win Rate (% of fwd_20d > 0)", fontsize=11, fontweight="bold")
    ax_win.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax_win.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        "Model 1 (Company Surveyor: Trend + Pullback) — Signal Predictive Power",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    return fig


def save_validation_pdf_report(
    combined_df: pd.DataFrame,
    summaries: list[dict[str, Any]],
    bullish_threshold: float,
    bearish_threshold: float,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> tuple[Path, Path]:
    """Generate and archive the 3-page landscape PDF validation report."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    run_dt = datetime.now()
    timestamp_str = run_dt.strftime("%Y%m%d_%H%M%S")
    timestamped_pdf = reports_dir / f"surveyor_validation_{timestamp_str}.pdf"
    latest_pdf = reports_dir / "surveyor_validation_latest.pdf"

    with PdfPages(timestamped_pdf) as pdf:
        fig_p1 = _build_pdf_summary_page(
            combined_df=combined_df,
            summaries=summaries,
            run_dt=run_dt,
            bullish_threshold=bullish_threshold,
            bearish_threshold=bearish_threshold,
        )
        pdf.savefig(fig_p1, dpi=150)
        plt.close(fig_p1)

        fig_p2 = _build_equity_figure(
            combined_df=combined_df,
            summaries=summaries,
            figsize=(11, 8.5),
        )
        pdf.savefig(fig_p2, dpi=150)
        plt.close(fig_p2)

        fig_p3 = _build_pdf_signal_charts_page(
            combined_df=combined_df,
            summaries=summaries,
        )
        pdf.savefig(fig_p3, dpi=150)
        plt.close(fig_p3)

    shutil.copy2(timestamped_pdf, latest_pdf)
    return timestamped_pdf, latest_pdf


def print_backtest_tables(
    combined_df: pd.DataFrame,
    summaries: list[dict[str, Any]],
    output_csv: Path,
    output_chart: Path,
    timestamped_pdf: Path,
    latest_pdf: Path,
) -> None:
    """Print Signal Predictive Power and Strategy vs Buy & Hold summary tables."""
    print(f"\nBacktest CSV saved to  : {output_csv}")
    print(f"Equity chart saved to  : {output_chart}")
    print(f"Archived PDF saved to  : {timestamped_pdf}")
    print(f"Latest PDF saved to    : {latest_pdf}")

    print("\n=== Table 1: Signal Predictive Power ===")
    sig_header = (
        f"{'Scope':<14} | {'Signal':<8} | {'Count':>5} | "
        f"{'Mean 5d':>9} | {'Mean 20d':>9} | {'20d Win%':>8}"
    )
    print(sig_header)
    print("-" * len(sig_header))

    for summary in summaries:
        ticker = summary["ticker"]
        for row in summary["signal_stats"]:
            print(
                f"{ticker:<14} | {row['signal']:<8} | {row['count']:>5} | "
                f"{_fmt_pct(row['mean_5d_pct']):>9} | "
                f"{_fmt_pct(row['mean_20d_pct']):>9} | "
                f"{_fmt_win(row['win_rate_20d_pct']):>8}"
            )
        print("-" * len(sig_header))

    overall_stats = _compute_signal_stats(combined_df)
    for row in overall_stats:
        print(
            f"{'ALL':<14} | {row['signal']:<8} | {row['count']:>5} | "
            f"{_fmt_pct(row['mean_5d_pct']):>9} | "
            f"{_fmt_pct(row['mean_20d_pct']):>9} | "
            f"{_fmt_win(row['win_rate_20d_pct']):>8}"
        )

    print("\n=== Table 2: Strategy vs. Buy & Hold Performance ===")
    perf_header = (
        f"{'Ticker':<14} | {'Days':>5} | "
        f"{'Strat Ret':>9} | {'Strat Sharpe':>12} | {'Strat MaxDD':>11} | "
        f"{'B&H Ret':>9} | {'B&H Sharpe':>10} | {'B&H MaxDD':>10}"
    )
    print(perf_header)
    print("-" * len(perf_header))
    for summary in summaries:
        sp = summary["strategy"]
        bp = summary["buy_and_hold"]
        print(
            f"{summary['ticker']:<14} | {summary['days']:>5} | "
            f"{sp['total_return_pct']:>+8.2f}% | "
            f"{sp['sharpe']:>12.2f} | "
            f"{sp['max_drawdown_pct']:>+10.2f}% | "
            f"{bp['total_return_pct']:>+8.2f}% | "
            f"{bp['sharpe']:>10.2f} | "
            f"{bp['max_drawdown_pct']:>+9.2f}%"
        )


def main() -> None:
    """Parse CLI arguments and run walk-forward Model 1 backtest."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="Walk-forward historical backtester for Model 1 (Company Surveyor)."
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Optional space-separated tickers (defaults to SURVEYOR_WATCHLIST keys).",
    )
    parser.add_argument(
        "--bullish-threshold",
        type=float,
        default=60.0,
        help="Minimum technical score for BULLISH signal (default: 60.0).",
    )
    parser.add_argument(
        "--bearish-threshold",
        type=float,
        default=40.0,
        help="Upper technical score bound (exclusive) for BEARISH signal (default: 40.0).",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=str(DEFAULT_OUTPUT_CSV),
        help="Output CSV path (default: data/cleaned/surveyor_backtest.csv).",
    )
    parser.add_argument(
        "--output-chart",
        type=str,
        default=str(DEFAULT_OUTPUT_CHART),
        help="Output PNG chart path (default: docs/assets/surveyor_backtest_equity.png).",
    )
    args = parser.parse_args()

    if args.bearish_threshold > args.bullish_threshold:
        parser.error("--bearish-threshold cannot exceed --bullish-threshold.")

    tickers = (
        [t.strip().upper() for t in args.tickers if t.strip()]
        if args.tickers is not None
        else list(settings.SURVEYOR_WATCHLIST.keys())
    )

    dfs: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    for ticker in tickers:
        ticker_df, summary = backtest_ticker(
            ticker=ticker,
            bullish_threshold=args.bullish_threshold,
            bearish_threshold=args.bearish_threshold,
        )
        if ticker_df is not None and summary is not None:
            dfs.append(ticker_df)
            summaries.append(summary)

    if not dfs:
        print("No valid tickers were backtested.")
        sys.exit(1)

    combined_df = pd.concat(dfs, ignore_index=True)[BACKTEST_CSV_COLUMNS]
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output_csv, index=False)

    output_chart = save_equity_chart(
        combined_df=combined_df,
        summaries=summaries,
        output_chart=Path(args.output_chart),
    )

    timestamped_pdf, latest_pdf = save_validation_pdf_report(
        combined_df=combined_df,
        summaries=summaries,
        bullish_threshold=args.bullish_threshold,
        bearish_threshold=args.bearish_threshold,
    )

    print_backtest_tables(
        combined_df=combined_df,
        summaries=summaries,
        output_csv=output_csv,
        output_chart=output_chart,
        timestamped_pdf=timestamped_pdf,
        latest_pdf=latest_pdf,
    )


if __name__ == "__main__":
    main()
