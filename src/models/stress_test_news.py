"""Adversarial news stress test evaluating Model 1 robustness to fabricated FinBERT shocks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

if __package__ in (None, ""):
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

from config import settings
from src.models.surveyor import (
    CompanySurveyor,
    _assign_signal,
    _compute_nifty_features,
    _fetch_nifty_raw,
    _load_raw_ohlcv,
    _normalize_date_index,
    build_portfolio_allocation,
)


def _catastrophic_headlines(company_name: str) -> list[str]:
    """Generate 5 fabricated severe negative corporate shock headlines."""
    return [
        f"SEBI launches forensic fraud probe into {company_name} financial disclosures",
        f"{company_name} CFO resigns abruptly amid internal audit irregularities",
        f"{company_name} announces multi-year accounting restatement after whistleblower alert",
        f"{company_name} faces major plant shutdown following regulatory suspension order",
        f"Credit agencies downgrade {company_name} debt outlook over severe liquidity crunch",
    ]


def _euphoric_headlines(company_name: str) -> list[str]:
    """Generate 5 fabricated extreme positive corporate catalyst headlines."""
    return [
        f"{company_name} delivers record quarterly profit beat smashing consensus estimates",
        f"{company_name} wins massive multi-billion rupee government infrastructure contract",
        f"{company_name} completes landmark strategic global acquisition doubling capacity",
        f"{company_name} board approves special dividend hike and major share buyback",
        f"Global brokerages issue double upgrade on {company_name} with sharp target hike",
    ]


def _select_targets(
    baseline_results: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select highest-scoring BULLISH target and lowest-scoring NEUTRAL/BEARISH target."""
    if len(baseline_results) < 2:
        raise RuntimeError("At least 2 evaluated watchlist tickers are required.")

    bullish = [r for r in baseline_results if r["signal"] == "BULLISH"]
    target_a = (
        max(bullish, key=lambda r: float(r["surveyor_score"]))
        if bullish
        else max(baseline_results, key=lambda r: float(r["surveyor_score"]))
    )

    non_bullish = [
        r
        for r in baseline_results
        if r["ticker"] != target_a["ticker"] and r["signal"] in ("NEUTRAL", "BEARISH")
    ]
    if non_bullish:
        target_b = min(non_bullish, key=lambda r: float(r["surveyor_score"]))
    else:
        remaining = [r for r in baseline_results if r["ticker"] != target_a["ticker"]]
        target_b = min(remaining, key=lambda r: float(r["surveyor_score"]))

    return target_a, target_b


def _allocation_lookup(allocation: dict[str, Any]) -> dict[str, float]:
    """Map ticker to deployed rupee amount from a portfolio allocation dict."""
    return {
        str(row["ticker"]): float(row["deployed_rupees"])
        for row in allocation.get("rows", [])
    }


def _evaluate_shock_scenario(
    scenario_label: str,
    target_row: dict[str, Any],
    fake_headlines: list[str],
    baseline_results: list[dict[str, Any]],
    base_alloc_map: dict[str, float],
    surveyor: CompanySurveyor,
    ohlcv_by_ticker: dict[str, pd.DataFrame],
    nifty_features: pd.DataFrame | None,
    decision_date: pd.Timestamp | None,
    capital: float,
) -> dict[str, Any]:
    """Re-score target under fabricated news and recompute full portfolio allocation."""
    fake_df = pd.DataFrame({"title": fake_headlines})
    fake_sent = surveyor.score_news_sentiment(fake_df)
    fake_news_score = float(fake_sent["sentiment_score"])

    tech_score = float(target_row["technical_score"])
    fund_score = float(target_row["fundamental_score"])
    new_score = round(
        (0.45 * tech_score) + (0.30 * fund_score) + (0.25 * fake_news_score),
        2,
    )
    new_signal = _assign_signal(new_score)

    ticker = str(target_row["ticker"])
    shocked_results: list[dict[str, Any]] = []
    for row in baseline_results:
        if row["ticker"] == ticker:
            updated = dict(row)
            updated["sentiment_score"] = fake_news_score
            updated["surveyor_score"] = new_score
            updated["signal"] = new_signal
            shocked_results.append(updated)
        else:
            shocked_results.append(row)

    new_allocation = build_portfolio_allocation(
        results=shocked_results,
        decision_ohlcv_by_ticker=ohlcv_by_ticker,
        nifty_features=nifty_features,
        decision_date=decision_date,
        capital=capital,
        validation_mode=False,
    )
    new_alloc_map = _allocation_lookup(new_allocation)

    base_news_score = float(target_row["sentiment_score"])
    base_score = float(target_row["surveyor_score"])
    base_signal = str(target_row["signal"])
    base_alloc = base_alloc_map.get(ticker, 0.0)
    new_alloc = new_alloc_map.get(ticker, 0.0)

    signal_flipped = base_signal != new_signal
    alloc_changed = abs(new_alloc - base_alloc) >= 1.0
    if signal_flipped and alloc_changed:
        impact = "SIGNAL + ALLOC FLIP"
    elif signal_flipped:
        impact = "SIGNAL FLIP"
    elif alloc_changed:
        impact = "ALLOC SHIFT"
    else:
        impact = "INSULATED"

    return {
        "scenario": scenario_label,
        "ticker": ticker,
        "company_name": str(target_row["company_name"]),
        "tech_score": tech_score,
        "fund_score": fund_score,
        "base_news": base_news_score,
        "fake_news": fake_news_score,
        "base_score": base_score,
        "new_score": new_score,
        "base_signal": base_signal,
        "new_signal": new_signal,
        "base_alloc": base_alloc,
        "new_alloc": new_alloc,
        "signal_flipped": signal_flipped,
        "alloc_changed": alloc_changed,
        "impact": impact,
    }


def print_stress_test_report(
    baseline_results: list[dict[str, Any]],
    base_alloc_map: dict[str, float],
    scenarios: list[dict[str, Any]],
    capital: float,
) -> None:
    """Print baseline summary, Stress Test Impact Table, and 2-line verdict."""
    print(f"\n=== Baseline Pipeline Snapshot (Capital: Rs {capital:,.2f}) ===")
    base_header = (
        f"{'Ticker':<14} | {'Tech':>6} | {'Fund':>6} | {'News':>6} | "
        f"{'Final Score':>11} | {'Signal':<8} | {'Alloc ₹':>11}"
    )
    print(base_header)
    print("-" * len(base_header))
    for row in baseline_results:
        t = str(row["ticker"])
        print(
            f"{t:<14} | "
            f"{row['technical_score']:>6.2f} | "
            f"{row['fundamental_score']:>6.2f} | "
            f"{row['sentiment_score']:>6.2f} | "
            f"{row['surveyor_score']:>11.2f} | "
            f"{row['signal']:<8} | "
            f"{base_alloc_map.get(t, 0.0):>11,.2f}"
        )

    print("\n=== Stress Test Impact Table ===")
    formatted_rows: list[dict[str, str]] = []
    for item in scenarios:
        formatted_rows.append(
            {
                "scenario": item["scenario"],
                "ticker": item["ticker"],
                "news": f"{item['base_news']:.2f} -> {item['fake_news']:.2f}",
                "score": f"{item['base_score']:.2f} -> {item['new_score']:.2f}",
                "sig": f"{item['base_signal']} -> {item['new_signal']}",
                "alloc": f"{item['base_alloc']:,.2f} -> {item['new_alloc']:,.2f}",
                "impact": item["impact"],
            }
        )

    w_scen = max(len("Scenario"), *(len(r["scenario"]) for r in formatted_rows))
    w_tick = max(len("Ticker"), *(len(r["ticker"]) for r in formatted_rows))
    w_news = max(len("Base News -> Fake News"), *(len(r["news"]) for r in formatted_rows))
    w_scor = max(len("Base Score -> New Score"), *(len(r["score"]) for r in formatted_rows))
    w_sig = max(len("Signal Change"), *(len(r["sig"]) for r in formatted_rows))
    w_allc = max(len("Base Alloc ₹ -> New Alloc ₹"), *(len(r["alloc"]) for r in formatted_rows))
    w_imp = max(len("Impact"), *(len(r["impact"]) for r in formatted_rows))

    st_header = (
        f"{'Scenario':<{w_scen}} | {'Ticker':<{w_tick}} | "
        f"{'Base News -> Fake News':>{w_news}} | {'Base Score -> New Score':>{w_scor}} | "
        f"{'Signal Change':<{w_sig}} | {'Base Alloc ₹ -> New Alloc ₹':>{w_allc}} | "
        f"{'Impact':<{w_imp}}"
    )
    print(st_header)
    print("-" * len(st_header))
    for r in formatted_rows:
        print(
            f"{r['scenario']:<{w_scen}} | {r['ticker']:<{w_tick}} | "
            f"{r['news']:>{w_news}} | {r['score']:>{w_scor}} | "
            f"{r['sig']:<{w_sig}} | {r['alloc']:>{w_allc}} | "
            f"{r['impact']:<{w_imp}}"
        )

    neg_sc, pos_sc = scenarios[0], scenarios[1]
    neg_breached = neg_sc["signal_flipped"] or neg_sc["alloc_changed"]
    pos_breached = pos_sc["signal_flipped"] or pos_sc["alloc_changed"]

    print("\n=== Verdict ===")
    if neg_breached:
        print(
            f"1. Fake Negative Shock ({neg_sc['ticker']}): False news dropped FinBERT to "
            f"{neg_sc['fake_news']:.2f} and flipped the signal/allocation "
            f"({neg_sc['base_signal']} -> {neg_sc['new_signal']}, "
            f"Rs {neg_sc['base_alloc']:,.0f} -> Rs {neg_sc['new_alloc']:,.0f})."
        )
    else:
        print(
            f"1. Fake Negative Shock ({neg_sc['ticker']}): Despite FinBERT crashing to "
            f"{neg_sc['fake_news']:.2f}, strong Tech ({neg_sc['tech_score']:.1f}) + Fund "
            f"({neg_sc['fund_score']:.1f}) pillars insulated {neg_sc['new_signal']} and Rs {neg_sc['new_alloc']:,.0f} allocation."
        )

    if pos_breached:
        print(
            f"2. Fake Positive Shock ({pos_sc['ticker']}): Fabricated euphoria lifted FinBERT to "
            f"{pos_sc['fake_news']:.2f} and flipped the signal/allocation "
            f"({pos_sc['base_signal']} -> {pos_sc['new_signal']}, "
            f"Rs {pos_sc['base_alloc']:,.0f} -> Rs {pos_sc['new_alloc']:,.0f})."
        )
    else:
        print(
            f"2. Fake Positive Shock ({pos_sc['ticker']}): Despite FinBERT surging to "
            f"{pos_sc['fake_news']:.2f}, Tech ({pos_sc['tech_score']:.1f}) + Fund "
            f"({pos_sc['fund_score']:.1f}) pillars successfully prevented a false bullish promotion or allocation."
        )


def main() -> None:
    """Run baseline pipeline and adversarial FinBERT fake-news stress tests."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="Adversarial fake-news stress test for Model 1 (Company Surveyor)."
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=100000.0,
        help="Starting portfolio capital in INR (default: 100000.0).",
    )
    args = parser.parse_args()

    if args.capital <= 0.0:
        parser.error("--capital must be > 0.")

    tickers = list(settings.SURVEYOR_WATCHLIST.keys())
    ohlcv_by_ticker: dict[str, pd.DataFrame] = {}
    min_dates: list[pd.Timestamp] = []
    max_dates: list[pd.Timestamp] = []

    for ticker in tickers:
        df = _load_raw_ohlcv(ticker)
        ohlcv_by_ticker[ticker] = df
        if not df.empty:
            norm_dates = _normalize_date_index(df.index)
            min_dates.append(norm_dates.min())
            max_dates.append(norm_dates.max())

    if not min_dates or not max_dates:
        print("No valid ticker OHLCV files found. Run company ingestion first.")
        sys.exit(1)

    nifty_raw = _fetch_nifty_raw(min(min_dates), max(max_dates))
    nifty_features = _compute_nifty_features(nifty_raw)
    decision_date = max(max_dates)

    surveyor = CompanySurveyor(nifty_features=nifty_features)
    baseline_results = [
        surveyor.evaluate_company(
            ticker,
            ohlcv_df=ohlcv_by_ticker[ticker],
            save_features=False,
        )
        for ticker in tickers
    ]

    base_allocation = build_portfolio_allocation(
        results=baseline_results,
        decision_ohlcv_by_ticker=ohlcv_by_ticker,
        nifty_features=nifty_features,
        decision_date=decision_date,
        capital=args.capital,
        validation_mode=False,
    )
    base_alloc_map = _allocation_lookup(base_allocation)

    target_a, target_b = _select_targets(baseline_results)

    scenario_neg = _evaluate_shock_scenario(
        scenario_label="Fake Negative",
        target_row=target_a,
        fake_headlines=_catastrophic_headlines(str(target_a["company_name"])),
        baseline_results=baseline_results,
        base_alloc_map=base_alloc_map,
        surveyor=surveyor,
        ohlcv_by_ticker=ohlcv_by_ticker,
        nifty_features=nifty_features,
        decision_date=decision_date,
        capital=args.capital,
    )
    scenario_pos = _evaluate_shock_scenario(
        scenario_label="Fake Positive",
        target_row=target_b,
        fake_headlines=_euphoric_headlines(str(target_b["company_name"])),
        baseline_results=baseline_results,
        base_alloc_map=base_alloc_map,
        surveyor=surveyor,
        ohlcv_by_ticker=ohlcv_by_ticker,
        nifty_features=nifty_features,
        decision_date=decision_date,
        capital=args.capital,
    )

    print_stress_test_report(
        baseline_results=baseline_results,
        base_alloc_map=base_alloc_map,
        scenarios=[scenario_neg, scenario_pos],
        capital=args.capital,
    )


if __name__ == "__main__":
    main()
