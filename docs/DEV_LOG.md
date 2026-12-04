# Engineering Development Log

## [2026-12-02]

### Summary of Milestones

- **Walk-Forward Validation & Parameter Promotion (`config/settings.py`, `src/models/surveyor.py`, `src/models/portfolio_backtest.py`):**
  - Promoted the validated walk-forward parameters to global settings (`SVM_ROLLING_WINDOW = 126`, `BULLISH_THRESHOLD = 0.58`, `BEARISH_THRESHOLD = 0.42`, `REBALANCE_DRIFT_BAND = 0.05`, `MIN_REBALANCE_TURNOVER = 0.08`, `REBALANCE_INTERVAL_DAYS = 5`, `MAX_SECTOR_WEIGHT = 0.35`).
  - Replaced raw margin decision scoring with `CalibratedClassifierCV(SVC(kernel="rbf", C=0.5), method="sigmoid", cv=3)` over the `126`-day rolling training window with a strict `20`-day label embargo (`LABEL_BUFFER_DAYS = 20`) and `58/42` hysteresis (`_apply_hysteresis_regime` in `surveyor.py` and `_apply_hysteresis_matrix` in `portfolio_backtest.py`).
  - Anchored the out-of-sample simulation calendar to `^NSEI` (`OOS_START_DATE = "2019-01-01"`) with `252`-bar dynamic IPO entry (`MIN_ELIGIBLE_HISTORY_BARS = 252`), equal-weight + Nifty `200-SMA` `50%` exposure cap, `5`-trading-day weekly rebalance cadence, `±5%` drift bands, NSE delivery cost modeling (`20 bps` statutory vs `35 bps` all-in RT), and April 1 `20%` Indian STCG accounting (`STCG_TAX_RATE = 0.20`).
  - Recorded benchmark metrics from validation (`1,481` out-of-sample trading days in `portfolio_backtest.csv` for the pre-update `20 bps` run at `1.07` Net Sharpe / `₹195,199.92`, alongside stdout validation results of `1.00` Sharpe at `35 bps` all-in NSE delivery friction and `+14.19%` post-tax CAGR in the `2023–2026` active window).
  - Added `Bull+Neutral Core-Satellite (75/25 + Overflow)` (`cs_20` at `20 bps` RT and `cs_post_tax` at `35 bps + 20% STCG`) alongside `Ablation 4` in `portfolio_backtest.py`, routing `75%` to `BULLISH` (`>= 0.58`) Core and `25%` plus unallocated Core overflow to positive-momentum `NEUTRAL` (`0.42–0.58`, `ret_20d > 0`) Satellite while holding `BEARISH` (`< 0.42`) at `0%` (pending fresh CLI backtest run).

- **Sector-Aware Fundamental Scoring (`src/features/company_features.py`, `src/models/surveyor.py`):**
  - Added automatic financial-sector detection (`sector == "Financial Services"`, `bank`/`financial`/`lending`/`insurance` tokens, or membership in `FINANCIAL_SECTOR_TICKERS`: `HDFCBANK.NS`, `KOTAKBANK.NS`, `BAJFINANCE.NS`, `FEDERALBNK.NS`, `LICI.NS`).
  - Scored financials on `returnOnEquity` (`30%`), `priceToBook` (`25%`), `earningsGrowth` / `revenueGrowth` (`25%`), and `profitMargins` (`20%`) normalized over available non-null metrics (`debt_penalty_skipped = True`), avoiding artificial penalties for missing `debtToEquity` or `freeCashflow`.

- **Resilient Ingestion (`requirements.txt`, `src/ingestion/company_data.py`):**
  - Pinned `feedparser>=6.0.14` in `requirements.txt` and added a `try / except ImportError` XML ElementTree fallback (`_parse_rss_xml_fallback`) so RSS ingestion never raises `ModuleNotFoundError`.
  - Standardized historical downloads on `DEFAULT_HISTORY_START = "2018-01-01"` with `AUTO_ADJUST = True`.
  - Added `RSS_FETCH_DELAY_RANGE = (1.0, 1.6)` jittered sleeps between tickers and `_fetch_rss_with_backoff` with up to 2 exponential-backoff retries (`2.0s`, `5.0s`) on HTTP `429`.

- **Live Portfolio Allocation & UI (`config/settings.py`, `src/api/server.py`, `frontend/index.html`):**
  - Supported arbitrary exact rupee inputs in both `/api/allocate` (`float` `gt=0.0`) and `frontend/index.html` (`min="1"`, `step="any"`, `parseFloat`, preserving two-decimal `Deployed` and `Money on Hold`), plus a budget-aware `_effective_sector_ceiling` below `₹10,000` so whole shares of affordable picks are not blocked by rigid percentage caps.
  - Enforced `MAX_SECTOR_WEIGHT = 0.35` across canonical sectors (unifying Banking/Insurance/Financial Services under `Financials`) and added two-tier Core-Satellite `75/25 + Overflow` allocation (`BULL_CORE_ALLOCATION = 0.75`, `NEUTRAL_SATELLITE_ALLOCATION = 0.25`, `NEUTRAL_MIN_FUND_SCORE = 60.0`, `NEUTRAL_MIN_COMPOSITE_SCORE = 55.0`) in `optimal` mode while keeping `BEARISH` strictly excluded and continuing Tier-1 `BULLISH` / Tier-2 `NEUTRAL` holdings governed by `±5%` drift bands in `POST /api/rebalance`.
  - Streamlined the `Signal & Allocation Breakdown` table in `frontend/index.html` to a clean `TICKER` column alongside Signal, Pillar Scores, Close, Weight %, Shares, and Invested ₹, highlighted `.pill-NEUTRAL` in warm amber (`#B45309` on `#FEF3C7`), and updated `#strategy-params` to `126d Rolling Window · 58/42 Hysteresis · 75/25 Bull-Neutral Split`.

### Files Reviewed & Updated

- `config/settings.py`, `requirements.txt`, `src/ingestion/company_data.py`, `src/features/company_features.py`, `src/models/surveyor.py`, `src/models/portfolio_backtest.py`, `src/api/server.py`, `frontend/index.html`, `docs/DEV_LOG.md`.

---

## [2026-12-04] — v1.0 Release Complete

### Summary of Milestones

- **Walk-Forward Strategy Validation (`config/settings.py`, `src/models/surveyor.py`, `src/models/portfolio_backtest.py`):**
  - Finalized `126`-day rolling `SVM_RBF` (`CalibratedClassifierCV(SVC(kernel="rbf", C=0.5), method="sigmoid", cv=3)`), `58/42` calibrated probability hysteresis (`BULLISH_THRESHOLD = 0.58`, `BEARISH_THRESHOLD = 0.42`), `5`-trading-day weekly rebalance cadence (`REBALANCE_INTERVAL_DAYS = 5`), and `±5%` drift bands (`REBALANCE_DRIFT_BAND = 0.05`, `MIN_REBALANCE_TURNOVER = 0.08`) across `1,481` out-of-sample trading days (`1.07` Net Sharpe at `20 bps` statutory NSE delivery STT in `portfolio_backtest.csv`, `1.00` Sharpe at `35 bps` all-in friction, and `+14.19%` post-tax CAGR in `2023–2026` beating Nifty 50 by `+5.00%/yr` after `20%` Section 196 STCG tax).
  - Reverted the experimental `75/25` Bull-Neutral live split from `config/settings.py`, `src/api/server.py`, and `frontend/index.html` back to the validated strictly `BULLISH`-only allocator while keeping historical Core-Satellite ablation defaults isolated locally inside `src/models/portfolio_backtest.py`.

- **Sector-Aware Three-Pillar Scoring & Resilient Ingestion (`requirements.txt`, `src/ingestion/company_data.py`, `src/features/company_features.py`, `src/models/surveyor.py`):**
  - Weighted financial-sector companies (`HDFCBANK.NS`, `KOTAKBANK.NS`, `BAJFINANCE.NS`, `FEDERALBNK.NS`, `LICI.NS`, plus any `Financial Services`, bank, lending, or insurance ticker) using `returnOnEquity` (`30%`), `priceToBook` (`25%`), `earningsGrowth` / `revenueGrowth` (`25%`), and `profitMargins` (`20%`) without penalizing missing `debtToEquity` or `freeCashflow` (`debt_penalty_skipped = True`).
  - Paired technical (`45%`), fundamental (`30%`), and `ProsusAI/finbert` news sentiment (`25%`) scoring in `CompanySurveyor`, backed by `feedparser>=6.0.14`, built-in `urllib.request` + `xml.etree.ElementTree` fallback parsing (`_parse_rss_xml_fallback`), randomized `1.0–1.6s` inter-ticker delays, and `429` exponential-backoff retries (`2.0s`, `5.0s`).

- **Model-Driven `DFS + Branch-and-Bound` Allocator & Local Portfolio Store (`src/api/server.py`):**
  - Replaced two-phase greedy allocation and stepped rupee brackets with a warm-started `DFS + Branch-and-Bound` whole-share optimizer (`_allocate_bullish_dfs_bnb`, `max_nodes = 15000`, greedy round-robin + target-weight fill warm start, O(1) parabolic final-stock solver `_best_stock_utility_in_range`) optimizing risk-adjusted `expected_edge + 0.04 * unique_stocks - 0.65 * weight_tracking_penalty`.
  - Applied continuous indivisible-share sector bounds (`_sector_rupee_limit`: `max(MAX_SECTOR_WEIGHT * deployable_capital, min_sector_price)`) and the `50%` `^NSEI < SMA_200` macro circuit breaker across both `POST /api/allocate` and `POST /api/rebalance`.
  - Added crash-safe local persistence in `data/stored_portfolio.json` (`GET /api/portfolio`, `POST /api/portfolio/commit`, `POST /api/portfolio/position`, `DELETE /api/portfolio/position/{ticker}`, `DELETE /api/portfolio`) reporting live P&L, estimated post-STT (`0.1%`) / STCG (`20%`) net gains, horizon projections, and per-holding status (`EXIT`, `TRIM`, `ADD`, `HOLD`).

- **Frontend Dashboard & Brand Intro (`frontend/index.html`):**
  - Streamlined `frontend/index.html` with arbitrary exact rupee capital inputs (`min="1"`, `step="any"`), horizon slider (`5–60` trading days), clean `TICKER` breakdown rows, restored `#strategy-params` badge (`126d Rolling Window · 58/42 Hysteresis · ±5% Drift Band`), and the interactive **My Stored Portfolio** card (**Store Allocation**, **+ Log Trade**, 4 KPI tiles, holdings status table).
  - Implemented a two-stage Netflix-style intro replacing the progress bar: an animated three-ribbon geometric `"S"` emblem SVG zooming into the multi-tone bluish `"Stock Sentinel"` gradient wordmark over a white-centered ambient-orb backdrop before fading smoothly into the dashboard (`prefers-reduced-motion` and click/keypress dismissal supported).

### Release Artifacts Verified

- `config/settings.py`, `requirements.txt`, `src/ingestion/company_data.py`, `src/features/company_features.py`, `src/models/surveyor.py`, `src/models/portfolio_backtest.py`, `src/api/server.py`, `frontend/index.html`, `LICENSE`, `NOTICE`, `README.md`, `docs/DEV_LOG.md`.

