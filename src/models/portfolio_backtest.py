"""Multi-asset leak-free walk-forward portfolio backtester with ablations, STCG tax, and significance tests."""

from __future__ import annotations

import argparse
import math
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
from config.settings import (
    BEARISH_THRESHOLD,
    BULLISH_THRESHOLD,
    REBALANCE_DRIFT_BAND,
    REBALANCE_INTERVAL_DAYS,
    SVM_ROLLING_WINDOW,
)
from src.models.surveyor import (
    BEAR_REGIME_CAPITAL_CAP,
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

OOS_START_DATE = "2019-01-01"
MIN_ELIGIBLE_HISTORY_BARS = 252
MIN_FIT_LABELED_ROWS = 60
DEFAULT_TRAIN_WINDOW = SVM_ROLLING_WINDOW
FEATURE_WARMUP_MIN_PERIODS = 60
PRIMARY_BULL_THRESHOLD = BULLISH_THRESHOLD * 100.0
PRIMARY_BEAR_THRESHOLD = BEARISH_THRESHOLD * 100.0
DEFAULT_DRIFT_BAND = REBALANCE_DRIFT_BAND
DEFAULT_REBALANCE_INTERVAL = REBALANCE_INTERVAL_DAYS
BULL_CORE_ALLOCATION = 0.75
NEUTRAL_SATELLITE_ALLOCATION = 0.25
DELIVERY_ALLIN_RT_BPS = 35.0
STCG_TAX_RATE = 0.20
BOOTSTRAP_RUNS = 1000
BOOTSTRAP_BLOCK_SIZE = 20
BOOTSTRAP_SEED = 42

TECH_ONLY_FEATURE_COLUMNS: list[str] = [
    col
    for col in ML_FEATURE_COLUMNS
    if not col.startswith("nifty_") and not col.startswith("rel_strength_")
]

SUBREGIME_WINDOWS: list[tuple[str, str, str]] = [
    ("2019-2020 (COVID Crash & Recovery)", "2019-01-01", "2020-12-31"),
    ("2021-2022 (Rate-Hike Chop)", "2021-01-01", "2022-12-31"),
    ("2023-2026 (Bull Run)", "2023-01-01", "2026-12-31"),
]

SENSITIVITY_HYSTERESIS: list[tuple[float, float]] = [
    (52.0, 48.0),
    (55.0, 45.0),
    (58.0, 42.0),
]
SENSITIVITY_WINDOWS: list[int] = [126, 252, 378]
SENSITIVITY_DRIFT_BANDS: list[float] = [0.00, 0.05, 0.08]

OUTPUT_CSV_PATH = Path(settings.CLEANED_DATA_DIR) / "portfolio_backtest.csv"
ASSETS_DIR = Path(__file__).resolve().parents[2] / "docs" / "assets"

DARK_BG = "#0f172a"
PANEL_GRID = "#1e293b"
TEXT_PRIMARY = "#f8fafc"
TEXT_MUTED = "#94a3b8"
BORDER_COLOR = "#334155"

COLOR_FULL = "#10b981"
COLOR_POST_TAX = "#38bdf8"
COLOR_CS = "#14b8a6"
COLOR_CS_TAX = "#f97316"
COLOR_TECH_ONLY = "#a855f7"
COLOR_EQ_BH = "#cbd5e1"
COLOR_NIFTY = "#f59e0b"
COLOR_BREAKER = "#ef4444"


def _build_causal_features(
    raw_df: pd.DataFrame,
    nifty_features: pd.DataFrame,
) -> pd.DataFrame:
    """Compute strictly point-in-time OHLCV technicals and Nifty macro features."""
    feat_df = _enrich_technical_features(raw_df, nifty_features)
    if feat_df.empty:
        return feat_df

    feat_df = feat_df.copy()
    feat_df.index = _normalize_date_index(feat_df.index)
    feat_df = feat_df[~feat_df.index.duplicated(keep="last")].sort_index()

    close = pd.to_numeric(feat_df["Close"], errors="coerce").astype(float)
    sma_200_causal = (
        close.rolling(window=200, min_periods=FEATURE_WARMUP_MIN_PERIODS)
        .mean()
        .replace(0.0, np.nan)
    )
    sma_50 = feat_df["sma_50"].astype(float)
    feat_df["close_to_sma200"] = feat_df["close_to_sma200"].fillna(
        (close / sma_200_causal) - 1.0
    )
    feat_df["sma50_to_sma200"] = feat_df["sma50_to_sma200"].fillna(
        (sma_50 / sma_200_causal) - 1.0
    )

    daily_ret = close.pct_change()
    feat_df["vol_20d"] = daily_ret.rolling(window=20, min_periods=20).std(
        ddof=1
    ) * np.sqrt(252.0)
    feat_df["fwd_20d"] = (close.shift(-LABEL_BUFFER_DAYS) / close) - 1.0
    feat_df["bar_num"] = np.arange(len(feat_df), dtype=int)
    return feat_df


def _generate_ticker_ml_scores(
    feat_df: pd.DataFrame,
    feature_cols: list[str],
    retrain_every: int,
    train_window: int,
) -> pd.DataFrame | None:
    """Run leak-free rolling SVM_RBF walk-forward probabilities after 252-bar warm-up."""
    if feat_df.empty:
        return None

    valid_df = feat_df.dropna(subset=ML_FEATURE_COLUMNS + ["vol_20d"]).copy()
    eligible_mask = valid_df["bar_num"] >= MIN_ELIGIBLE_HISTORY_BARS
    if not eligible_mask.any():
        return None

    first_eligible_pos = int(np.argmax(eligible_mask.to_numpy()))
    start_idx = max(first_eligible_pos, LABEL_BUFFER_DAYS + MIN_FIT_LABELED_ROWS)
    if len(valid_df) <= start_idx:
        return None

    X_all = valid_df[feature_cols].to_numpy(dtype=float)
    fitted_pipe = None
    records: list[dict[str, Any]] = []

    for step_idx, i in enumerate(range(start_idx, len(valid_df))):
        should_retrain = (step_idx % retrain_every == 0) or (fitted_pipe is None)
        if should_retrain:
            train_end = i - LABEL_BUFFER_DAYS
            train_start = max(0, train_end - train_window)
            train_slice = valid_df.iloc[train_start:train_end].dropna(subset=["fwd_20d"])
            if len(train_slice) >= MIN_FIT_LABELED_ROWS:
                y_train = (train_slice["fwd_20d"] > 0.0).astype(int).to_numpy()
                class_counts = np.bincount(y_train)
                if len(class_counts) >= 2 and int(class_counts.min()) >= 5:
                    pipe = _build_svm_pipeline()
                    pipe.fit(
                        train_slice[feature_cols].to_numpy(dtype=float),
                        y_train,
                    )
                    fitted_pipe = pipe

        if fitted_pipe is None:
            continue

        pos_idx = list(fitted_pipe.classes_).index(1)
        prob_pos = float(fitted_pipe.predict_proba(X_all[i : i + 1])[0][pos_idx]) * 100.0
        records.append(
            {
                "date": valid_df.index[i],
                "close": float(valid_df["Close"].iloc[i]),
                "vol_20d": float(valid_df["vol_20d"].iloc[i]),
                "ret_20d": float(valid_df["return_20d"].iloc[i]),
                "ml_score": round(prob_pos, 2),
            }
        )

    if not records:
        return None

    out_df = pd.DataFrame(records).set_index("date")
    out_df = out_df[~out_df.index.duplicated(keep="last")].sort_index()
    return out_df


def _generate_score_panel(
    causal_features_by_ticker: dict[str, pd.DataFrame],
    feature_cols: list[str],
    retrain_every: int,
    train_window: int,
    label: str,
) -> dict[str, pd.DataFrame]:
    """Generate walk-forward ML probability series across all tickers for one spec."""
    print(
        f"Running SVM_RBF walk-forward [{label}] "
        f"(features={len(feature_cols)}, window={train_window}d)...",
        flush=True,
    )
    t0 = time.perf_counter()
    results: dict[str, pd.DataFrame] = {}
    for ticker, feat_df in causal_features_by_ticker.items():
        df = _generate_ticker_ml_scores(
            feat_df=feat_df,
            feature_cols=feature_cols,
            retrain_every=retrain_every,
            train_window=train_window,
        )
        if df is not None:
            results[ticker] = df
    print(
        f"  Completed {len(results)} tickers in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return results


def _apply_hysteresis_matrix(
    scores_mat: np.ndarray,
    eligible_mat: np.ndarray,
    bull_thresh: float,
    bear_thresh: float,
) -> np.ndarray:
    """Convert continuous [T, M] probabilities into boolean [T, M] BULL flags."""
    num_days, num_tickers = scores_mat.shape
    bull_mat = np.zeros((num_days, num_tickers), dtype=bool)

    for j in range(num_tickers):
        is_bull = False
        for k in range(num_days):
            if not eligible_mat[k, j]:
                continue
            sc = scores_mat[k, j]
            if sc >= bull_thresh:
                is_bull = True
            elif sc <= bear_thresh:
                is_bull = False
            bull_mat[k, j] = is_bull
    return bull_mat


def _build_neutral_matrix(
    scores_mat: np.ndarray,
    bull_mat: np.ndarray,
    eligible_mat: np.ndarray,
    ret20_mat: np.ndarray,
    bear_thresh: float,
) -> np.ndarray:
    """Identify eligible non-BULLISH NEUTRAL slots with positive 20-day momentum."""
    valid_scores = np.isfinite(scores_mat) & np.isfinite(ret20_mat)
    return (
        eligible_mat
        & valid_scores
        & (~bull_mat)
        & (scores_mat >= bear_thresh)
        & (ret20_mat > 0.0)
    )


def _build_market_panel(
    ref_signals: dict[str, pd.DataFrame],
    nifty_features: pd.DataFrame,
) -> dict[str, Any]:
    """Build ^NSEI-anchored OOS calendar from 2019-01-01 with dynamic 252-bar IPO entry."""
    tickers = sorted(ref_signals.keys())
    oos_start = pd.Timestamp(OOS_START_DATE)
    oos_end = max(df.index.max() for df in ref_signals.values())

    sim_dates = nifty_features.index[
        (nifty_features.index >= oos_start) & (nifty_features.index <= oos_end)
    ].sort_values()
    if len(sim_dates) < 2:
        raise RuntimeError(
            f"Insufficient ^NSEI OOS trading dates between {OOS_START_DATE} and {oos_end}."
        )

    num_days = len(sim_dates)
    num_tickers = len(tickers)
    closes = np.full((num_days, num_tickers), np.nan, dtype=float)
    vols = np.full((num_days, num_tickers), np.nan, dtype=float)
    eligible = np.zeros((num_days, num_tickers), dtype=bool)

    for j, ticker in enumerate(tickers):
        df = ref_signals[ticker]
        first_dt = df.index.min()
        after_entry = sim_dates >= first_dt
        union_idx = df.index.union(sim_dates).sort_values()
        close_s = df["close"].reindex(union_idx).ffill().reindex(sim_dates)
        vol_s = df["vol_20d"].reindex(union_idx).ffill().reindex(sim_dates)

        closes[after_entry, j] = close_s.to_numpy(dtype=float)[after_entry]
        vols[after_entry, j] = vol_s.to_numpy(dtype=float)[after_entry]
        eligible[:, j] = after_entry & np.isfinite(closes[:, j]) & np.isfinite(vols[:, j])

    day_rets = np.zeros((num_days, num_tickers), dtype=float)
    for j in range(num_tickers):
        prev_c = closes[:-1, j]
        cur_c = closes[1:, j]
        valid = np.isfinite(prev_c) & np.isfinite(cur_c) & (prev_c > 0.0)
        day_rets[1:, j] = np.where(valid, (cur_c / np.where(valid, prev_c, 1.0)) - 1.0, 0.0)

    nifty_aligned = nifty_features.reindex(sim_dates)
    nifty_close = nifty_aligned["nifty_close"].ffill().astype(float)
    nifty_sma200 = nifty_aligned["nifty_sma200"].ffill().astype(float)
    nifty_bear = (nifty_close < nifty_sma200).fillna(False).to_numpy(dtype=bool)
    nifty_rets = nifty_close.pct_change().fillna(0.0).to_numpy(dtype=float)

    return {
        "dates": sim_dates,
        "tickers": tickers,
        "closes": closes,
        "vols": vols,
        "eligible": eligible,
        "day_rets": day_rets,
        "nifty_bear": nifty_bear,
        "nifty_rets": nifty_rets,
    }


def _extract_scores_matrix(
    panel: dict[str, Any],
    signals_by_ticker: dict[str, pd.DataFrame],
    field: str = "ml_score",
) -> np.ndarray:
    """Align [T, M] signal values from DataFrames onto the shared market panel dates."""
    sim_dates = panel["dates"]
    tickers = panel["tickers"]
    eligible = panel["eligible"]
    scores = np.full((len(sim_dates), len(tickers)), np.nan, dtype=float)

    for j, ticker in enumerate(tickers):
        df = signals_by_ticker.get(ticker)
        if df is None:
            continue
        union_idx = df.index.union(sim_dates).sort_values()
        aligned = (
            df[field].reindex(union_idx).ffill().reindex(sim_dates).to_numpy(dtype=float)
        )
        scores[eligible[:, j], j] = aligned[eligible[:, j]]
    return scores


def _compute_target_vector(
    tickers: list[str],
    bull_row: np.ndarray,
    eligible_row: np.ndarray,
    vol_row: np.ndarray,
    use_inv_vol: bool,
    cap_factor: float,
    neutral_row: np.ndarray | None = None,
) -> np.ndarray:
    """Compute target allocation vector across active universe given signals and cap factor."""
    num_tickers = len(tickers)
    target = np.zeros(num_tickers, dtype=float)
    if cap_factor <= 0.0:
        return target

    bull_indices = [
        j for j in range(num_tickers) if eligible_row[j] and bull_row[j]
    ]
    neutral_indices = (
        [
            j
            for j in range(num_tickers)
            if eligible_row[j] and neutral_row[j] and (not bull_row[j])
        ]
        if neutral_row is not None
        else []
    )

    if use_inv_vol:
        if not bull_indices:
            return target
        vols_map = {
            tickers[j]: float(vol_row[j])
            for j in bull_indices
            if np.isfinite(vol_row[j]) and vol_row[j] > 0.0
        }
        if not vols_map:
            return target
        inv_weights = _compute_inverse_vol_weights(vols_map)
        for j in bull_indices:
            target[j] = inv_weights.get(tickers[j], 0.0) * cap_factor
        return target

    if neutral_row is None:
        if not bull_indices:
            return target
        per_stock = min(1.0 / len(bull_indices), MAX_STOCK_WEIGHT) * cap_factor
        for j in bull_indices:
            target[j] = per_stock
        return target

    if not bull_indices and not neutral_indices:
        return target

    max_single = MAX_STOCK_WEIGHT * cap_factor
    core_spent = 0.0
    if bull_indices:
        core_budget = (
            cap_factor * BULL_CORE_ALLOCATION if neutral_indices else cap_factor
        )
        core_per_stock = min(core_budget / len(bull_indices), max_single)
        for j in bull_indices:
            target[j] = core_per_stock
        core_spent = core_per_stock * len(bull_indices)

    if neutral_indices:
        if bull_indices:
            sat_budget = (
                cap_factor * NEUTRAL_SATELLITE_ALLOCATION
                + max(0.0, (cap_factor * BULL_CORE_ALLOCATION) - core_spent)
            )
        else:
            sat_budget = cap_factor
        if sat_budget > 0.0:
            sat_per_stock = min(sat_budget / len(neutral_indices), max_single)
            for j in neutral_indices:
                target[j] = sat_per_stock

    return target


def _run_strategy_simulation(
    panel: dict[str, Any],
    bull_mat: np.ndarray,
    use_inv_vol: bool,
    use_nifty_cap: bool,
    drift_band: float | None,
    tx_cost_rt_bps: float,
    capital: float,
    apply_stcg_tax: bool = False,
    min_turnover: float = 0.0,
    rebalance_every: int = 1,
    neutral_mat: np.ndarray | None = None,
) -> dict[str, Any]:
    """Simulate a single dynamic-universe strategy with optional weekly schedule, drift band, and STCG tax."""
    dates: pd.DatetimeIndex = panel["dates"]
    tickers: list[str] = panel["tickers"]
    vols: np.ndarray = panel["vols"]
    eligible: np.ndarray = panel["eligible"]
    day_rets: np.ndarray = panel["day_rets"]
    nifty_bear: np.ndarray = panel["nifty_bear"]

    num_days = len(dates)
    num_tickers = len(tickers)
    fee_per_side = (tx_cost_rt_bps * 0.5) / 10000.0

    equities = np.empty(num_days, dtype=float)
    drawdowns = np.empty(num_days, dtype=float)
    exposures = np.zeros(num_days, dtype=float)
    net_rets = np.zeros(num_days, dtype=float)
    tx_costs_pct = np.zeros(num_days, dtype=float)
    one_way_turnovers = np.zeros(num_days, dtype=float)

    equities[0] = capital
    drawdowns[0] = 0.0
    peak_equity = capital

    drifted = np.zeros(num_tickers, dtype=float)
    pos_val = np.zeros(num_tickers, dtype=float)
    pos_cost = np.zeros(num_tickers, dtype=float)
    cash_bal = capital
    fy_realized_pnl = 0.0
    loss_carryforward = 0.0
    total_tax_paid = 0.0
    rebalances = 0

    prev_bull: np.ndarray | None = None
    prev_neutral: np.ndarray | None = None
    prev_elig: np.ndarray | None = None
    prev_breaker: bool | None = None
    first_elig_k: int | None = None
    prev_fy = dates[0].year if dates[0].month >= 4 else dates[0].year - 1

    for k in range(1, num_days):
        sig_idx = k - 1
        cur_date = dates[k]
        cur_fy = cur_date.year if cur_date.month >= 4 else cur_date.year - 1

        tax_due = 0.0
        if apply_stcg_tax and cur_fy != prev_fy:
            taxable_gain = fy_realized_pnl - loss_carryforward
            if taxable_gain > 0.0:
                tax_due = min(STCG_TAX_RATE * taxable_gain, cash_bal + float(pos_val.sum()))
                total_equity_now = cash_bal + float(pos_val.sum())
                if total_equity_now > 0.0 and tax_due > 0.0:
                    if cash_bal >= tax_due:
                        cash_bal -= tax_due
                    else:
                        shortfall = tax_due - cash_bal
                        cash_bal = 0.0
                        pv_sum = float(pos_val.sum())
                        if pv_sum > 0.0:
                            scale = max(0.0, (pv_sum - shortfall) / pv_sum)
                            pos_val *= scale
                            pos_cost *= scale
                    total_tax_paid += tax_due
                loss_carryforward = 0.0
            else:
                loss_carryforward = -taxable_gain
            fy_realized_pnl = 0.0
            total_after_tax = cash_bal + float(pos_val.sum())
            if tax_due > 0.0 and total_after_tax > 0.0:
                drifted = np.maximum(0.0, pos_val / total_after_tax)
        prev_fy = cur_fy

        cur_bull = bull_mat[sig_idx]
        cur_neutral = neutral_mat[sig_idx] if neutral_mat is not None else None
        cur_elig = eligible[sig_idx]
        is_bear = bool(nifty_bear[sig_idx])
        cap_factor = (
            BEAR_REGIME_CAPITAL_CAP if (use_nifty_cap and is_bear) else 1.0
        )

        target = _compute_target_vector(
            tickers=tickers,
            bull_row=cur_bull,
            eligible_row=cur_elig,
            vol_row=vols[sig_idx],
            use_inv_vol=use_inv_vol,
            cap_factor=cap_factor,
            neutral_row=cur_neutral,
        )

        if first_elig_k is None and bool(np.any(cur_elig)):
            first_elig_k = k

        if rebalance_every <= 1:
            is_scheduled = True
        else:
            is_scheduled = (first_elig_k is not None) and (
                (k - first_elig_k) % rebalance_every == 0
            )

        breaker_activated = (
            use_nifty_cap
            and is_bear
            and (not bool(prev_breaker))
            and (float(np.sum(drifted)) > BEAR_REGIME_CAPITAL_CAP + 1e-6)
        )

        candidate_turnover = float(np.sum(np.abs(target - drifted)))
        if k == 1:
            should_rebalance = bool(np.any(target > 0.0))
        elif breaker_activated:
            should_rebalance = True
        elif not is_scheduled:
            should_rebalance = False
        elif drift_band is None:
            neu_changed = (
                cur_neutral is not None
                and (
                    prev_neutral is None
                    or not np.array_equal(cur_neutral & cur_elig, prev_neutral & prev_elig)
                )
            )
            reg_changed = (
                prev_bull is None
                or not np.array_equal(cur_bull & cur_elig, prev_bull & prev_elig)
                or not np.array_equal(cur_elig, prev_elig)
                or neu_changed
            )
            brk_changed = use_nifty_cap and (
                prev_breaker is None or is_bear != prev_breaker
            )
            should_rebalance = reg_changed or brk_changed
        else:
            max_diff = float(np.max(np.abs(target - drifted)))
            exp_diff = abs(float(np.sum(target)) - float(np.sum(drifted)))
            has_exit = bool(np.any((target == 0.0) & (drifted > 1e-9)))
            band_breached = (
                (max_diff > drift_band + 1e-12)
                or (exp_diff > drift_band + 1e-12)
                or has_exit
            )
            full_exit = bool(np.sum(target) == 0.0 and np.sum(drifted) > 1e-9)
            turnover_met = (candidate_turnover >= min_turnover - 1e-12) or full_exit
            should_rebalance = band_breached and turnover_met

        pre_trade_equity = cash_bal + float(pos_val.sum())
        if should_rebalance and pre_trade_equity > 0.0:
            two_way_turnover = float(np.sum(np.abs(target - drifted)))
            tx_cost_frac = two_way_turnover * fee_per_side
            one_way_turnovers[k] = 0.5 * two_way_turnover
            after_fee_equity = max(0.0, pre_trade_equity * (1.0 - tx_cost_frac))
            target_vals = target * after_fee_equity

            if apply_stcg_tax:
                deltas = target_vals - pos_val
                for j in range(num_tickers):
                    delta = float(deltas[j])
                    if delta < -1e-9 and pos_val[j] > 0.0:
                        sell_val = min(-delta, float(pos_val[j]))
                        frac = min(1.0, sell_val / float(pos_val[j]))
                        basis_sold = float(pos_cost[j]) * frac
                        fy_realized_pnl += (sell_val * (1.0 - fee_per_side)) - basis_sold
                        pos_cost[j] = max(0.0, float(pos_cost[j]) - basis_sold)
                    elif delta > 1e-9:
                        pos_cost[j] += delta * (1.0 + fee_per_side)
                    pos_val[j] = float(target_vals[j])

                cash_bal = max(0.0, after_fee_equity - float(pos_val.sum()))
            else:
                pos_val = target_vals
                cash_bal = max(0.0, after_fee_equity - float(pos_val.sum()))

            start_weights = target
            if two_way_turnover > 1e-12:
                rebalances += 1
        else:
            tx_cost_frac = 0.0
            start_weights = drifted
            if not apply_stcg_tax:
                pos_val = drifted * pre_trade_equity
                cash_bal = max(0.0, pre_trade_equity - float(pos_val.sum()))

        r_vec = day_rets[k]
        if apply_stcg_tax:
            pos_val *= 1.0 + r_vec
            end_equity = cash_bal + float(pos_val.sum())
        else:
            gross_ret = float(np.dot(start_weights, r_vec))
            end_equity = max(0.0, (cash_bal + float(pos_val.sum())) * (1.0 + gross_ret))
            pos_val = start_weights * (1.0 + r_vec) * (cash_bal + float(pos_val.sum()))
            cash_bal = max(0.0, end_equity - float(pos_val.sum()))

        if end_equity > 0.0:
            drifted = np.maximum(0.0, pos_val / end_equity)
        else:
            drifted = np.zeros(num_tickers, dtype=float)

        prev_eq = equities[k - 1]
        equities[k] = end_equity
        net_rets[k] = ((end_equity / prev_eq) - 1.0) if prev_eq > 0.0 else 0.0
        peak_equity = max(peak_equity, end_equity)
        drawdowns[k] = ((end_equity / peak_equity) - 1.0) * 100.0
        exposures[k] = float(np.sum(start_weights)) * 100.0
        tx_costs_pct[k] = tx_cost_frac * 100.0

        prev_bull = cur_bull.copy()
        prev_neutral = cur_neutral.copy() if cur_neutral is not None else None
        prev_elig = cur_elig.copy()
        prev_breaker = is_bear

    return {
        "equities": equities,
        "drawdowns": drawdowns,
        "exposures": exposures,
        "net_rets": net_rets,
        "tx_costs_pct": tx_costs_pct,
        "one_way_turnovers": one_way_turnovers,
        "rebalances": rebalances,
        "total_tax_paid": total_tax_paid,
    }


def _run_equal_weight_buy_and_hold(
    panel: dict[str, Any],
    capital: float,
) -> dict[str, Any]:
    """Simulate costless 13-stock equal-weight buy-and-hold with dynamic IPO entry."""
    dates = panel["dates"]
    eligible = panel["eligible"]
    day_rets = panel["day_rets"]
    num_days, num_tickers = eligible.shape

    equities = np.empty(num_days, dtype=float)
    drawdowns = np.empty(num_days, dtype=float)
    exposures = np.zeros(num_days, dtype=float)
    net_rets = np.zeros(num_days, dtype=float)

    equities[0] = capital
    drawdowns[0] = 0.0
    peak_equity = capital
    drifted = np.zeros(num_tickers, dtype=float)
    prev_elig: np.ndarray | None = None
    rebalances = 0

    for k in range(1, num_days):
        sig_idx = k - 1
        cur_elig = eligible[sig_idx]
        if prev_elig is None or not np.array_equal(cur_elig, prev_elig):
            count = int(np.sum(cur_elig))
            start_weights = (
                np.where(cur_elig, 1.0 / count, 0.0)
                if count > 0
                else np.zeros(num_tickers, dtype=float)
            )
            if count > 0:
                rebalances += 1
        else:
            start_weights = drifted

        gross_ret = float(np.dot(start_weights, day_rets[k]))
        end_equity = equities[k - 1] * (1.0 + gross_ret)
        if 1.0 + gross_ret > 0.0:
            drifted = np.maximum(0.0, (start_weights * (1.0 + day_rets[k])) / (1.0 + gross_ret))
        else:
            drifted = np.zeros(num_tickers, dtype=float)

        equities[k] = end_equity
        net_rets[k] = gross_ret
        peak_equity = max(peak_equity, end_equity)
        drawdowns[k] = ((end_equity / peak_equity) - 1.0) * 100.0
        exposures[k] = float(np.sum(start_weights)) * 100.0
        prev_elig = cur_elig.copy()

    return {
        "equities": equities,
        "drawdowns": drawdowns,
        "exposures": exposures,
        "net_rets": net_rets,
        "tx_costs_pct": np.zeros(num_days, dtype=float),
        "one_way_turnovers": np.zeros(num_days, dtype=float),
        "rebalances": rebalances,
        "total_tax_paid": 0.0,
    }


def _run_nifty_buy_and_hold(
    panel: dict[str, Any],
    capital: float,
) -> dict[str, Any]:
    """Simulate Nifty 50 buy-and-hold benchmark across exact simulation dates."""
    nifty_rets = panel["nifty_rets"]
    num_days = len(nifty_rets)

    equities = np.empty(num_days, dtype=float)
    drawdowns = np.empty(num_days, dtype=float)
    exposures = np.full(num_days, 100.0, dtype=float)
    exposures[0] = 0.0

    equities[0] = capital
    drawdowns[0] = 0.0
    peak_equity = capital
    for k in range(1, num_days):
        equities[k] = equities[k - 1] * (1.0 + nifty_rets[k])
        peak_equity = max(peak_equity, equities[k])
        drawdowns[k] = ((equities[k] / peak_equity) - 1.0) * 100.0

    net_rets = nifty_rets.copy()
    net_rets[0] = 0.0
    return {
        "equities": equities,
        "drawdowns": drawdowns,
        "exposures": exposures,
        "net_rets": net_rets,
        "tx_costs_pct": np.zeros(num_days, dtype=float),
        "one_way_turnovers": np.zeros(num_days, dtype=float),
        "rebalances": 1,
        "total_tax_paid": 0.0,
    }


def _norm_cdf(z: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _compute_psr(
    daily_rets: np.ndarray,
    benchmark_daily_sr: float = 0.0,
) -> float:
    """Compute Bailey-Lopez de Prado Probabilistic Sharpe Ratio in percent (0-100)."""
    n = len(daily_rets)
    if n < 3:
        return 50.0
    mean_r = float(np.mean(daily_rets))
    std_r = float(np.std(daily_rets, ddof=1))
    if std_r <= 1e-12 or not np.isfinite(std_r):
        return 50.0

    sr_hat = mean_r / std_r
    centered = daily_rets - mean_r
    m2 = float(np.mean(centered**2))
    if m2 <= 1e-24:
        return 50.0
    skew = float(np.mean(centered**3)) / (m2**1.5)
    kurt = float(np.mean(centered**4)) / (m2**2)

    var_sr = (1.0 - (skew * sr_hat) + (((kurt - 1.0) / 4.0) * (sr_hat**2))) / max(
        1, n - 1
    )
    if var_sr <= 1e-24 or not np.isfinite(var_sr):
        return 50.0
    z_stat = (sr_hat - benchmark_daily_sr) / math.sqrt(var_sr)
    return _norm_cdf(z_stat) * 100.0


def _circular_block_bootstrap_sharpe_ci(
    daily_rets: np.ndarray,
    n_boot: int = BOOTSTRAP_RUNS,
    block_size: int = BOOTSTRAP_BLOCK_SIZE,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Compute circular block-bootstrap 95% confidence interval for annualized Sharpe."""
    n = len(daily_rets)
    if n < 2:
        return 0.0, 0.0

    num_blocks = math.ceil(n / block_size)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, num_blocks))
    offsets = np.arange(block_size, dtype=int)
    block_idx = (starts[:, :, None] + offsets[None, None, :]) % n
    flat_idx = block_idx.reshape(n_boot, num_blocks * block_size)[:, :n]
    sampled = daily_rets[flat_idx]

    means = sampled.mean(axis=1)
    stds = sampled.std(axis=1, ddof=1)
    valid = stds > 1e-12
    sharpes = np.zeros(n_boot, dtype=float)
    sharpes[valid] = (means[valid] / stds[valid]) * np.sqrt(252.0)

    low, high = np.percentile(sharpes, [2.5, 97.5])
    return float(low), float(high)


def _compute_metrics(
    name: str,
    sim: dict[str, Any],
    nifty_sim: dict[str, Any],
    dates: pd.DatetimeIndex,
    capital: float,
) -> dict[str, Any]:
    """Compute risk-adjusted performance, alpha/beta, turnover, PSR, and bootstrap CI."""
    equities = sim["equities"]
    drawdowns = sim["drawdowns"]
    exposures = sim["exposures"]
    rets = sim["net_rets"][1:]
    nifty_rets = nifty_sim["net_rets"][1:]
    active_exp = exposures[1:]

    final_value = float(equities[-1])
    total_ret_pct = ((final_value / capital) - 1.0) * 100.0 if capital > 0.0 else 0.0
    cal_days = (dates[-1] - dates[0]).days
    years = cal_days / 365.25 if cal_days > 0 else len(rets) / 252.0

    cagr_pct = (
        (((final_value / capital) ** (1.0 / years)) - 1.0) * 100.0
        if years > 0.0 and final_value > 0.0 and capital > 0.0
        else 0.0
    )

    mean_r = float(np.mean(rets)) if len(rets) > 0 else 0.0
    std_r = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = (
        float((mean_r / std_r) * np.sqrt(252.0))
        if std_r > 1e-12 and np.isfinite(std_r)
        else 0.0
    )

    downside = np.minimum(rets, 0.0)
    down_dev = float(np.sqrt(np.mean(downside**2))) if len(rets) > 0 else 0.0
    sortino = (
        float((mean_r / down_dev) * np.sqrt(252.0))
        if down_dev > 1e-12 and np.isfinite(down_dev)
        else 0.0
    )

    max_dd_pct = float(np.min(drawdowns))
    calmar = cagr_pct / abs(max_dd_pct) if max_dd_pct < -1e-9 else 0.0

    total_one_way = float(np.sum(sim["one_way_turnovers"][1:]))
    annual_turnover_pct = (total_one_way / years) * 100.0 if years > 0.0 else 0.0

    invested_mask = active_exp > 0.0
    if invested_mask.any():
        hit_rate_pct = float(np.mean(rets[invested_mask] > 0.0) * 100.0)
    else:
        hit_rate_pct = 0.0

    m_var = float(np.var(nifty_rets, ddof=1)) if len(nifty_rets) > 1 else 0.0
    if m_var > 1e-24:
        cov = float(np.cov(rets, nifty_rets, ddof=1)[0, 1])
        beta = cov / m_var
    else:
        beta = 0.0
    mean_m = float(np.mean(nifty_rets)) if len(nifty_rets) > 0 else 0.0
    alpha_ann_pct = (mean_r - (beta * mean_m)) * 252.0 * 100.0

    nifty_std = float(np.std(nifty_rets, ddof=1)) if len(nifty_rets) > 1 else 0.0
    nifty_daily_sr = (mean_m / nifty_std) if nifty_std > 1e-12 else 0.0

    psr_zero = _compute_psr(rets, benchmark_daily_sr=0.0)
    psr_nifty = _compute_psr(rets, benchmark_daily_sr=nifty_daily_sr)
    ci_low, ci_high = _circular_block_bootstrap_sharpe_ci(rets)

    return {
        "strategy": name,
        "final_value": final_value,
        "total_ret_pct": total_ret_pct,
        "cagr_pct": cagr_pct,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_dd_pct": max_dd_pct,
        "annual_turnover_pct": annual_turnover_pct,
        "hit_rate_pct": hit_rate_pct,
        "beta": beta,
        "alpha_pct": alpha_ann_pct,
        "avg_exp_pct": float(np.mean(active_exp)) if len(active_exp) > 0 else 0.0,
        "total_tx_pct": float(np.sum(sim["tx_costs_pct"][1:])),
        "total_tax_paid": float(sim["total_tax_paid"]),
        "rebalances": int(sim["rebalances"]),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "psr_zero_pct": psr_zero,
        "psr_nifty_pct": psr_nifty,
    }


def _compute_subregime_metrics(
    dates: pd.DatetimeIndex,
    sims_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute re-based CAGR, Net Sharpe, and MaxDD across market sub-regimes."""
    rows: list[dict[str, Any]] = []
    for period_label, start_str, end_str in SUBREGIME_WINDOWS:
        mask = (dates >= pd.Timestamp(start_str)) & (dates <= pd.Timestamp(end_str))
        if int(np.sum(mask)) < 20:
            continue
        sub_dates = dates[mask]
        cal_days = (sub_dates[-1] - sub_dates[0]).days
        years = cal_days / 365.25 if cal_days > 0 else len(sub_dates) / 252.0

        for name, sim in sims_map.items():
            sub_eq = sim["equities"][mask]
            sub_rets = sim["net_rets"][mask][1:]
            base_eq = float(sub_eq[0])
            end_eq = float(sub_eq[-1])
            cagr_pct = (
                (((end_eq / base_eq) ** (1.0 / years)) - 1.0) * 100.0
                if years > 0.0 and base_eq > 0.0 and end_eq > 0.0
                else 0.0
            )
            std_r = float(np.std(sub_rets, ddof=1)) if len(sub_rets) > 1 else 0.0
            sharpe = (
                float((np.mean(sub_rets) / std_r) * np.sqrt(252.0))
                if std_r > 1e-12
                else 0.0
            )
            peaks = np.maximum.accumulate(sub_eq)
            max_dd_pct = float(np.min(((sub_eq / peaks) - 1.0) * 100.0))
            rows.append(
                {
                    "period": period_label,
                    "strategy": name,
                    "cagr_pct": cagr_pct,
                    "sharpe": sharpe,
                    "max_dd_pct": max_dd_pct,
                }
            )
    return rows


def _run_sensitivity_grid(
    panel: dict[str, Any],
    macro_scores_by_window: dict[int, np.ndarray],
    tx_cost_rt_bps: float,
    capital: float,
    nifty_sim: dict[str, Any],
    rebalance_every: int = DEFAULT_REBALANCE_INTERVAL,
) -> list[dict[str, Any]]:
    """Evaluate full system stability across hysteresis, rolling window, and drift band."""
    eligible = panel["eligible"]
    dates = panel["dates"]
    grid_rows: list[dict[str, Any]] = []

    for bull_t, bear_t in SENSITIVITY_HYSTERESIS:
        for window in SENSITIVITY_WINDOWS:
            score_mat = macro_scores_by_window[window]
            bull_mat = _apply_hysteresis_matrix(
                scores_mat=score_mat,
                eligible_mat=eligible,
                bull_thresh=bull_t,
                bear_thresh=bear_t,
            )
            for band in SENSITIVITY_DRIFT_BANDS:
                sim = _run_strategy_simulation(
                    panel=panel,
                    bull_mat=bull_mat,
                    use_inv_vol=False,
                    use_nifty_cap=True,
                    drift_band=band,
                    tx_cost_rt_bps=tx_cost_rt_bps,
                    capital=capital,
                    apply_stcg_tax=False,
                    min_turnover=0.0,
                    rebalance_every=rebalance_every,
                )
                metrics = _compute_metrics(
                    name="grid",
                    sim=sim,
                    nifty_sim=nifty_sim,
                    dates=dates,
                    capital=capital,
                )
                grid_rows.append(
                    {
                        "hysteresis": f"{int(bull_t)}/{int(bear_t)}",
                        "window": window,
                        "drift_band": band,
                        "cagr_pct": metrics["cagr_pct"],
                        "sharpe": metrics["sharpe"],
                        "max_dd_pct": metrics["max_dd_pct"],
                        "annual_turnover_pct": metrics["annual_turnover_pct"],
                    }
                )
    return grid_rows


def _build_export_dataframe(
    panel: dict[str, Any],
    curves: dict[str, tuple[str, dict[str, Any]]],
) -> pd.DataFrame:
    """Assemble aligned daily portfolio curves and regime diagnostics DataFrame."""
    dates = panel["dates"]
    df_data: dict[str, Any] = {"date": [dt.strftime("%Y-%m-%d") for dt in dates]}
    for prefix, (_, sim) in curves.items():
        df_data[f"{prefix}_equity"] = np.round(sim["equities"], 2)
        df_data[f"{prefix}_dd_pct"] = np.round(sim["drawdowns"], 4)
        df_data[f"{prefix}_exposure_pct"] = np.round(sim["exposures"], 2)
        df_data[f"{prefix}_ret_pct"] = np.round(sim["net_rets"] * 100.0, 6)
        df_data[f"{prefix}_tx_cost_pct"] = np.round(sim["tx_costs_pct"], 6)
    df_data["nifty_below_sma200"] = panel["nifty_bear"]
    return pd.DataFrame(df_data)


def print_full_report(
    summaries: list[dict[str, Any]],
    subregime_rows: list[dict[str, Any]],
    grid_rows: list[dict[str, Any]],
    panel: dict[str, Any],
    capital: float,
    retrain_every: int,
    max_train_rows: int,
    rebalance_every: int,
    base_rt_bps: float,
    csv_path: Path,
    timestamped_png: Path,
    latest_png: Path,
) -> None:
    """Print complete ablation, tax, bootstrap/PSR, sub-regime, and sensitivity tables."""
    dates = panel["dates"]
    start_str = dates[0].strftime("%Y-%m-%d")
    end_str = dates[-1].strftime("%Y-%m-%d")
    oos_days = len(dates) - 1
    breaker_days = int(np.sum(panel["nifty_bear"][1:]))

    print(
        f"\nWalk-Forward Portfolio Backtest ({start_str} to {end_str}, "
        f"{oos_days} trading days | Tickers: {len(panel['tickers'])} | "
        f"Circuit Breaker Active: {breaker_days} days)"
    )
    print(
        f"Capital: Rs {capital:,.2f} | retrain_every={retrain_every} | "
        f"rolling_window={max_train_rows} | hysteresis={int(PRIMARY_BULL_THRESHOLD)}/{int(PRIMARY_BEAR_THRESHOLD)} | "
        f"rebalance_every={rebalance_every}d | drift_band={int(DEFAULT_DRIFT_BAND * 100)}% | "
        f"baseline_rt={base_rt_bps:.1f} bps | allin_rt={DELIVERY_ALLIN_RT_BPS:.1f} bps | STCG=20%"
    )

    print("\n=== Ablation Ladder, Delivery Friction, Post-Tax & Benchmarks ===")
    header = (
        f"{'Strategy':<54} | {'Final Value (₹)':>15} | {'CAGR%':>7} | "
        f"{'Sharpe':>6} | {'Sortino':>7} | {'Calmar':>6} | {'MaxDD%':>8} | "
        f"{'Turn/Yr':>7} | {'Hit%':>6} | {'Beta':>5} | {'Alpha%':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in summaries:
        print(
            f"{r['strategy']:<54} | "
            f"{r['final_value']:>15,.2f} | "
            f"{r['cagr_pct']:>+6.2f}% | "
            f"{r['sharpe']:>6.2f} | "
            f"{r['sortino']:>7.2f} | "
            f"{r['calmar']:>6.2f} | "
            f"{r['max_dd_pct']:>+7.2f}% | "
            f"{r['annual_turnover_pct']:>6.1f}% | "
            f"{r['hit_rate_pct']:>5.1f}% | "
            f"{r['beta']:>5.2f} | "
            f"{r['alpha_pct']:>+6.2f}%"
        )

    print(
        f"\n=== Statistical Significance ({BOOTSTRAP_RUNS}-Run Circular Block Bootstrap, "
        f"Block={BOOTSTRAP_BLOCK_SIZE}d & PSR) ==="
    )
    sig_header = (
        f"{'Strategy':<54} | {'Net Sharpe':>10} | {'95% Bootstrap CI':>18} | "
        f"{'PSR(SR>0)':>9} | {'PSR(SR>Nifty)':>13} | {'Rebal':>5} | {'Tax Paid (₹)':>13}"
    )
    print(sig_header)
    print("-" * len(sig_header))
    for r in summaries:
        ci_str = f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"
        print(
            f"{r['strategy']:<54} | "
            f"{r['sharpe']:>10.2f} | "
            f"{ci_str:>18} | "
            f"{r['psr_zero_pct']:>8.1f}% | "
            f"{r['psr_nifty_pct']:>12.1f}% | "
            f"{r['rebalances']:>5d} | "
            f"{r['total_tax_paid']:>13,.2f}"
        )

    print("\n=== Market Sub-Regime Breakdown ===")
    reg_header = (
        f"{'Period':<34} | {'Strategy':<54} | {'CAGR%':>7} | {'Sharpe':>6} | {'MaxDD%':>8}"
    )
    print(reg_header)
    print("-" * len(reg_header))
    for r in subregime_rows:
        print(
            f"{r['period']:<34} | "
            f"{r['strategy']:<54} | "
            f"{r['cagr_pct']:>+6.2f}% | "
            f"{r['sharpe']:>6.2f} | "
            f"{r['max_dd_pct']:>+7.2f}%"
        )

    print(f"\n=== Parameter Sensitivity Grid (Full System {rebalance_every}d Rebalance @ 20 bps RT) ===")
    grid_header = (
        f"{'Hysteresis':>10} | {'Window':>6} | {'Drift Band':>10} | "
        f"{'CAGR%':>7} | {'Sharpe':>6} | {'MaxDD%':>8} | {'Turn/Yr':>7}"
    )
    print(grid_header)
    print("-" * len(grid_header))
    for r in grid_rows:
        print(
            f"{r['hysteresis']:>10} | "
            f"{r['window']:>6d} | "
            f"{r['drift_band'] * 100.0:>9.1f}% | "
            f"{r['cagr_pct']:>+6.2f}% | "
            f"{r['sharpe']:>6.2f} | "
            f"{r['max_dd_pct']:>+7.2f}% | "
            f"{r['annual_turnover_pct']:>6.1f}%"
        )

    grid_sharpes = [r["sharpe"] for r in grid_rows]
    grid_cagrs = [r["cagr_pct"] for r in grid_rows]
    print(
        f"\nGrid Stability ({len(grid_rows)} configs) -> "
        f"Sharpe: min={min(grid_sharpes):.2f}, median={float(np.median(grid_sharpes)):.2f}, "
        f"max={max(grid_sharpes):.2f} | "
        f"CAGR: min={min(grid_cagrs):.2f}%, median={float(np.median(grid_cagrs)):.2f}%, "
        f"max={max(grid_cagrs):.2f}%"
    )
    print(f"\nCSV saved to         : {csv_path}")
    print(f"Archived PNG saved   : {timestamped_png}")
    print(f"Latest PNG saved     : {latest_png}")


def _extract_true_spans(
    dates: pd.DatetimeIndex,
    mask: np.ndarray,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Find contiguous [start, end] spans where boolean mask is True."""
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
    summary_map: dict[str, dict[str, Any]],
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
    full_meta = summary_map["Ablation 4: Full System Eq-Weight + Weekly ±5% (Net)"]
    tax_meta = summary_map["Full System Post-Tax (35 bps + 20% STCG)"]
    cs_meta = summary_map["Bull+Neutral Core-Satellite (75/25 + Overflow)"]
    cs_tax_meta = summary_map["Bull+Neutral Core-Sat Post-Tax (35 bps+STCG)"]
    tech_meta = summary_map["Ablation 1: Tech-Only Equal-Weight (Net)"]
    eqbh_meta = summary_map["13-Stock Equal-Weight Buy & Hold"]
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
        backtest_df["ab4_full_equity"],
        color=COLOR_FULL,
        linewidth=2.3,
        label=(
            f"Full System Eq-Weight + Weekly ±5% (20 bps)  "
            f"[CAGR: {full_meta['cagr_pct']:+.2f}%, Sharpe: {full_meta['sharpe']:.2f}, "
            f"MaxDD: {full_meta['max_dd_pct']:+.2f}%]"
        ),
    )
    ax_eq.plot(
        dates,
        backtest_df["post_tax_equity"],
        color=COLOR_POST_TAX,
        linewidth=2.0,
        label=(
            f"Post-Tax (35 bps + 20% STCG)  "
            f"[CAGR: {tax_meta['cagr_pct']:+.2f}%, Sharpe: {tax_meta['sharpe']:.2f}, "
            f"MaxDD: {tax_meta['max_dd_pct']:+.2f}%]"
        ),
    )
    ax_eq.plot(
        dates,
        backtest_df["cs_20_equity"],
        color=COLOR_CS,
        linewidth=2.1,
        label=(
            f"Bull+Neutral Core-Sat (75/25 + Overflow, 20 bps)  "
            f"[CAGR: {cs_meta['cagr_pct']:+.2f}%, Sharpe: {cs_meta['sharpe']:.2f}, "
            f"MaxDD: {cs_meta['max_dd_pct']:+.2f}%]"
        ),
    )
    ax_eq.plot(
        dates,
        backtest_df["cs_post_tax_equity"],
        color=COLOR_CS_TAX,
        linewidth=1.8,
        linestyle="-",
        alpha=0.92,
        label=(
            f"Core-Sat Post-Tax (35 bps + 20% STCG)  "
            f"[CAGR: {cs_tax_meta['cagr_pct']:+.2f}%, Sharpe: {cs_tax_meta['sharpe']:.2f}, "
            f"MaxDD: {cs_tax_meta['max_dd_pct']:+.2f}%]"
        ),
    )
    ax_eq.plot(
        dates,
        backtest_df["ab1_tech_equity"],
        color=COLOR_TECH_ONLY,
        linewidth=1.5,
        alpha=0.88,
        label=(
            f"Ablation 1: Tech-Only Eq-Weight  "
            f"[CAGR: {tech_meta['cagr_pct']:+.2f}%, Sharpe: {tech_meta['sharpe']:.2f}]"
        ),
    )
    ax_eq.plot(
        dates,
        backtest_df["eq_bh_equity"],
        color=COLOR_EQ_BH,
        linestyle="-.",
        linewidth=1.5,
        alpha=0.85,
        label=(
            f"13-Stock Equal-Weight B&H  "
            f"[CAGR: {eqbh_meta['cagr_pct']:+.2f}%, Sharpe: {eqbh_meta['sharpe']:.2f}, "
            f"MaxDD: {eqbh_meta['max_dd_pct']:+.2f}%]"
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
            f"[CAGR: {nf_meta['cagr_pct']:+.2f}%, Sharpe: {nf_meta['sharpe']:.2f}, "
            f"MaxDD: {nf_meta['max_dd_pct']:+.2f}%]"
        ),
    )
    ax_eq.set_title(
        "Portfolio Equity Curve (₹, 2019–2026 OOS)",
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
        fontsize=8.0,
    )

    ax_dd.axhline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    ax_dd.plot(
        dates,
        backtest_df["ab4_full_dd_pct"],
        color=COLOR_FULL,
        linewidth=2.0,
        label="Full System Eq-Weight + Weekly ±5%",
    )
    ax_dd.fill_between(
        dates,
        backtest_df["ab4_full_dd_pct"],
        0.0,
        color=COLOR_FULL,
        alpha=0.14,
    )
    ax_dd.plot(
        dates,
        backtest_df["post_tax_dd_pct"],
        color=COLOR_POST_TAX,
        linewidth=1.6,
        alpha=0.9,
        label="Post-Tax (35 bps + 20% STCG)",
    )
    ax_dd.plot(
        dates,
        backtest_df["cs_20_dd_pct"],
        color=COLOR_CS,
        linewidth=1.8,
        alpha=0.92,
        label="Bull+Neutral Core-Sat (75/25)",
    )
    ax_dd.plot(
        dates,
        backtest_df["cs_post_tax_dd_pct"],
        color=COLOR_CS_TAX,
        linewidth=1.5,
        alpha=0.88,
        label="Core-Sat Post-Tax",
    )
    ax_dd.plot(
        dates,
        backtest_df["eq_bh_dd_pct"],
        color=COLOR_EQ_BH,
        linestyle="-.",
        linewidth=1.4,
        alpha=0.85,
        label="13-Stock Equal-Weight B&H",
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
        ncol=3,
        frameon=True,
        facecolor="#1e293b",
        edgecolor=BORDER_COLOR,
        labelcolor=TEXT_PRIMARY,
        fontsize=8.0,
    )

    breaker_spans = _extract_true_spans(
        pd.DatetimeIndex(dates.iloc[1:]),
        backtest_df["nifty_below_sma200"].iloc[1:].to_numpy(dtype=bool),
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
        backtest_df["ab4_full_exposure_pct"].iloc[1:],
        color=COLOR_FULL,
        linewidth=1.8,
        label="Full System Eq-Weight + Weekly ±5% Exp%",
    )
    ax_exp.fill_between(
        dates.iloc[1:],
        0.0,
        backtest_df["ab4_full_exposure_pct"].iloc[1:],
        color=COLOR_FULL,
        alpha=0.25,
    )
    ax_exp.plot(
        dates.iloc[1:],
        backtest_df["cs_20_exposure_pct"].iloc[1:],
        color=COLOR_CS,
        linewidth=1.7,
        alpha=0.92,
        label="Bull+Neutral Core-Sat Exp%",
    )
    ax_exp.plot(
        dates.iloc[1:],
        backtest_df["ab1_tech_exposure_pct"].iloc[1:],
        color=COLOR_TECH_ONLY,
        linestyle="--",
        linewidth=1.4,
        alpha=0.85,
        label="Tech-Only Eq-Weight Exp%",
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
        ncol=3,
        frameon=True,
        facecolor="#1e293b",
        edgecolor=BORDER_COLOR,
        labelcolor=TEXT_PRIMARY,
        fontsize=8.0,
    )

    locator = mdates.AutoDateLocator()
    ax_exp.xaxis.set_major_locator(locator)
    ax_exp.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    fig.suptitle(
        "Stock Sentinel (Model 1) — 2018–2026 Walk-Forward Ablations, Post-Tax & Benchmarks",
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
    """Run 2018-2026 walk-forward ablations, benchmarks, STCG tax, bootstrap, and grid."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="2018-2026 walk-forward portfolio backtest for Model 1 (Company Surveyor)."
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
        default=DEFAULT_TRAIN_WINDOW,
        help=f"Rolling SVM_RBF training window in trading days (default: {DEFAULT_TRAIN_WINDOW}).",
    )
    parser.add_argument(
        "--rebalance-every",
        type=int,
        default=DEFAULT_REBALANCE_INTERVAL,
        help=f"Scheduled routine rebalance interval in trading days (default: {DEFAULT_REBALANCE_INTERVAL}).",
    )
    parser.add_argument(
        "--tx-cost-bps",
        type=float,
        default=10.0,
        help="Baseline NSE delivery transaction cost in bps per side (default: 10.0 = 20 bps RT).",
    )
    args = parser.parse_args()

    if args.capital <= 0.0:
        parser.error("--capital must be > 0.")
    if args.retrain_every < 1:
        parser.error("--retrain-every must be >= 1.")
    if args.max_train_rows < MIN_FIT_LABELED_ROWS:
        parser.error(f"--max-train-rows must be >= {MIN_FIT_LABELED_ROWS}.")
    if args.rebalance_every < 1:
        parser.error("--rebalance-every must be >= 1.")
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
        f"Fetching ^NSEI data ({earliest_date:%Y-%m-%d} to {latest_date:%Y-%m-%d} + warmup)...",
        end=" ",
        flush=True,
    )
    nifty_raw = _fetch_nifty_raw(earliest_date, latest_date)
    nifty_features = _compute_nifty_features(nifty_raw)
    print(f"loaded {len(nifty_features)} rows.", flush=True)

    causal_features: dict[str, pd.DataFrame] = {
        ticker: _build_causal_features(raw_df, nifty_features)
        for ticker, raw_df in raw_by_ticker.items()
    }

    tech_scores = _generate_score_panel(
        causal_features_by_ticker=causal_features,
        feature_cols=TECH_ONLY_FEATURE_COLUMNS,
        retrain_every=args.retrain_every,
        train_window=args.max_train_rows,
        label="Tech-Only",
    )

    macro_windows = sorted(set(SENSITIVITY_WINDOWS + [args.max_train_rows]))
    macro_scores_dict: dict[int, dict[str, pd.DataFrame]] = {
        win: _generate_score_panel(
            causal_features_by_ticker=causal_features,
            feature_cols=ML_FEATURE_COLUMNS,
            retrain_every=args.retrain_every,
            train_window=win,
            label=f"Tech+Macro w={win}",
        )
        for win in macro_windows
    }

    ref_signals = macro_scores_dict[args.max_train_rows]
    if not ref_signals:
        print("No tickers had sufficient history for walk-forward simulation.")
        sys.exit(1)

    panel = _build_market_panel(ref_signals=ref_signals, nifty_features=nifty_features)
    eligible = panel["eligible"]
    dates = panel["dates"]

    tech_mat = _extract_scores_matrix(panel, tech_scores)
    macro_score_mats = {
        win: _extract_scores_matrix(panel, sigs)
        for win, sigs in macro_scores_dict.items()
    }
    macro_ret20_mat = _extract_scores_matrix(panel, ref_signals, field="ret_20d")

    tech_bull = _apply_hysteresis_matrix(
        tech_mat, eligible, PRIMARY_BULL_THRESHOLD, PRIMARY_BEAR_THRESHOLD
    )
    macro_bull = _apply_hysteresis_matrix(
        macro_score_mats[args.max_train_rows],
        eligible,
        PRIMARY_BULL_THRESHOLD,
        PRIMARY_BEAR_THRESHOLD,
    )
    macro_neutral = _build_neutral_matrix(
        scores_mat=macro_score_mats[args.max_train_rows],
        bull_mat=macro_bull,
        eligible_mat=eligible,
        ret20_mat=macro_ret20_mat,
        bear_thresh=PRIMARY_BEAR_THRESHOLD,
    )

    base_rt_bps = args.tx_cost_bps * 2.0
    ab1_sim = _run_strategy_simulation(
        panel=panel,
        bull_mat=tech_bull,
        use_inv_vol=False,
        use_nifty_cap=False,
        drift_band=None,
        tx_cost_rt_bps=base_rt_bps,
        capital=args.capital,
        apply_stcg_tax=False,
        min_turnover=0.0,
        rebalance_every=1,
    )
    ab2_sim = _run_strategy_simulation(
        panel=panel,
        bull_mat=tech_bull,
        use_inv_vol=False,
        use_nifty_cap=True,
        drift_band=None,
        tx_cost_rt_bps=base_rt_bps,
        capital=args.capital,
        apply_stcg_tax=False,
        min_turnover=0.0,
        rebalance_every=1,
    )
    ab3_sim = _run_strategy_simulation(
        panel=panel,
        bull_mat=macro_bull,
        use_inv_vol=True,
        use_nifty_cap=True,
        drift_band=0.0,
        tx_cost_rt_bps=base_rt_bps,
        capital=args.capital,
        apply_stcg_tax=False,
        min_turnover=0.0,
        rebalance_every=1,
    )
    ab4_sim = _run_strategy_simulation(
        panel=panel,
        bull_mat=macro_bull,
        use_inv_vol=False,
        use_nifty_cap=True,
        drift_band=DEFAULT_DRIFT_BAND,
        tx_cost_rt_bps=base_rt_bps,
        capital=args.capital,
        apply_stcg_tax=False,
        min_turnover=0.0,
        rebalance_every=args.rebalance_every,
    )
    allin_35_sim = _run_strategy_simulation(
        panel=panel,
        bull_mat=macro_bull,
        use_inv_vol=False,
        use_nifty_cap=True,
        drift_band=DEFAULT_DRIFT_BAND,
        tx_cost_rt_bps=DELIVERY_ALLIN_RT_BPS,
        capital=args.capital,
        apply_stcg_tax=False,
        min_turnover=0.0,
        rebalance_every=args.rebalance_every,
    )
    post_tax_sim = _run_strategy_simulation(
        panel=panel,
        bull_mat=macro_bull,
        use_inv_vol=False,
        use_nifty_cap=True,
        drift_band=DEFAULT_DRIFT_BAND,
        tx_cost_rt_bps=DELIVERY_ALLIN_RT_BPS,
        capital=args.capital,
        apply_stcg_tax=True,
        min_turnover=0.0,
        rebalance_every=args.rebalance_every,
    )
    cs_20_sim = _run_strategy_simulation(
        panel=panel,
        bull_mat=macro_bull,
        use_inv_vol=False,
        use_nifty_cap=True,
        drift_band=DEFAULT_DRIFT_BAND,
        tx_cost_rt_bps=base_rt_bps,
        capital=args.capital,
        apply_stcg_tax=False,
        min_turnover=0.0,
        rebalance_every=args.rebalance_every,
        neutral_mat=macro_neutral,
    )
    cs_post_tax_sim = _run_strategy_simulation(
        panel=panel,
        bull_mat=macro_bull,
        use_inv_vol=False,
        use_nifty_cap=True,
        drift_band=DEFAULT_DRIFT_BAND,
        tx_cost_rt_bps=DELIVERY_ALLIN_RT_BPS,
        capital=args.capital,
        apply_stcg_tax=True,
        min_turnover=0.0,
        rebalance_every=args.rebalance_every,
        neutral_mat=macro_neutral,
    )
    eq_bh_sim = _run_equal_weight_buy_and_hold(panel=panel, capital=args.capital)
    nifty_sim = _run_nifty_buy_and_hold(panel=panel, capital=args.capital)

    curves: dict[str, tuple[str, dict[str, Any]]] = {
        "ab1_tech": ("Ablation 1: Tech-Only Equal-Weight (Net)", ab1_sim),
        "ab2_nifty": ("Ablation 2: Tech + Nifty 200-SMA Filter (Net)", ab2_sim),
        "ab3_invvol": ("Ablation 3: Tech + Macro + Inv-Vol Sizing (Net)", ab3_sim),
        "ab4_full": ("Ablation 4: Full System Eq-Weight + Weekly ±5% (Net)", ab4_sim),
        "allin_35": ("Full System Eq-Weight + Weekly ±5% (35 bps Net)", allin_35_sim),
        "post_tax": ("Full System Post-Tax (35 bps + 20% STCG)", post_tax_sim),
        "cs_20": ("Bull+Neutral Core-Satellite (75/25 + Overflow)", cs_20_sim),
        "cs_post_tax": ("Bull+Neutral Core-Sat Post-Tax (35 bps+STCG)", cs_post_tax_sim),
        "eq_bh": ("13-Stock Equal-Weight Buy & Hold", eq_bh_sim),
        "nifty": ("Nifty 50 Buy & Hold", nifty_sim),
    }

    summaries = [
        _compute_metrics(
            name=name,
            sim=sim,
            nifty_sim=nifty_sim,
            dates=dates,
            capital=args.capital,
        )
        for _, (name, sim) in curves.items()
    ]
    summary_map = {row["strategy"]: row for row in summaries}

    subregime_targets = {
        "Ablation 4: Full System Eq-Weight + Weekly ±5% (Net)": ab4_sim,
        "Full System Post-Tax (35 bps + 20% STCG)": post_tax_sim,
        "Bull+Neutral Core-Satellite (75/25 + Overflow)": cs_20_sim,
        "Bull+Neutral Core-Sat Post-Tax (35 bps+STCG)": cs_post_tax_sim,
        "13-Stock Equal-Weight Buy & Hold": eq_bh_sim,
        "Nifty 50 Buy & Hold": nifty_sim,
    }
    subregime_rows = _compute_subregime_metrics(dates=dates, sims_map=subregime_targets)

    grid_rows = _run_sensitivity_grid(
        panel=panel,
        macro_scores_by_window={win: macro_score_mats[win] for win in SENSITIVITY_WINDOWS},
        tx_cost_rt_bps=base_rt_bps,
        capital=args.capital,
        nifty_sim=nifty_sim,
        rebalance_every=args.rebalance_every,
    )

    backtest_df = _build_export_dataframe(panel=panel, curves=curves)
    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    backtest_df.to_csv(OUTPUT_CSV_PATH, index=False)

    run_dt = datetime.now()
    timestamped_png, latest_png = save_dashboard_chart(
        backtest_df=backtest_df,
        summary_map=summary_map,
        capital=args.capital,
        run_dt=run_dt,
    )

    print_full_report(
        summaries=summaries,
        subregime_rows=subregime_rows,
        grid_rows=grid_rows,
        panel=panel,
        capital=args.capital,
        retrain_every=args.retrain_every,
        max_train_rows=args.max_train_rows,
        rebalance_every=args.rebalance_every,
        base_rt_bps=base_rt_bps,
        csv_path=OUTPUT_CSV_PATH,
        timestamped_png=timestamped_png,
        latest_png=latest_png,
    )


if __name__ == "__main__":
    main()
