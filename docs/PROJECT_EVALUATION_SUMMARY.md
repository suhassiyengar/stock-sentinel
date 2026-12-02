# Stock Sentinel — Quantitative & Software Engineering Evaluation Brief

> **Instructions for External Reviewer (LLM):**  
> Review this repository summary objectively from first principles as a senior quantitative researcher and staff financial systems engineer. Score Stock Sentinel on a **`1–10` scale** across each of the five evaluation dimensions below. For every dimension, provide:  
> 1. **Score (`1–10`)**  
> 2. **Concrete Strengths** (grounded in the documented equations, validation controls, and architecture)  
> 3. **Key Weaknesses / Failure Modes** (grounded in explicit limitations, sample sizes, or missing integrations)  
> 4. **Prioritized Actionable Next Steps**  
>
> ### Evaluation Rubric (1–10 Scale Each)
> 1. **Quantitative & Backtesting Rigor** *(leakage prevention, embargoing, benchmark selection, cost/tax realism, regime slicing)*
> 2. **Machine Learning & Signal Architecture** *(feature stationarity, calibration, hysteresis stability, multi-pillar design, NLP robustness)*
> 3. **Execution & Portfolio Construction Realism (Indian NSE Constraints)** *(whole-share integer allocation, cash drag, small-capital ergonomics, sector/macro risk caps, turnover suppression)*
> 4. **Software Engineering & System Architecture** *(modularity, concurrency/locking, atomic staging, API design, UI separation, licensing)*
> 5. **Production Readiness & Statistical Defensibility** *(sample sufficiency, artifact reproducibility, monitoring/alerting gaps, end-to-end test & live wiring completeness)*

---

## 1. System Architecture & Tech Stack

**Stock Sentinel** is a multi-model quantitative equity signal and NSE whole-share portfolio allocation engine targeting a 13-stock Indian equity watchlist across major NSE sectors (`config/settings.py`).

### End-to-End Pipeline
1. **Data Ingestion (`src/ingestion/company_data.py`):**
   - **OHLCV:** Downloads auto-adjusted (`AUTO_ADJUST = True`) daily bars via `yfinance` from `DEFAULT_HISTORY_START = "2018-01-01"` (`^NSEI` fetched from `"2017-01-01"` when running full watchlist CLI ingestion).
   - **Fundamentals:** Fetches snapshots via `yfinance.Ticker(ticker).info` across 16 keys (`FUNDAMENTAL_KEYS`), sanitizing non-finite values into strict JSON.
   - **Company News RSS:** Pulls up to 25 Google News RSS (`hl=en-IN&gl=IN`) headlines per ticker. Uses `feedparser>=6.0.14` when available with a `try / except ImportError` fallback to Python standard-library `urllib.request` and `xml.etree.ElementTree`. Enforces a randomized `1.0–1.6s` inter-ticker delay (`RSS_FETCH_DELAY_RANGE = (1.0, 1.6)`) and up to 2 exponential-backoff retries (`2.0s`, `5.0s`) on HTTP `429`.
2. **Feature Engineering & ML/NLP Inference (`src/features/company_features.py`, `src/models/surveyor.py`):**
   - Computes 11 stock technical indicators + 6 `^NSEI` relative/macro features, sector-aware fundamentals (`0–100`), and batched `ProsusAI/finbert` headline sentiment (`0–100`) on GPU (`FP16`) or CPU (`FP32`).
   - *(Note: A standalone macro news risk monitor—**Model 3: Silent Guardian** in `src/models/guardian.py` + atomic whiteboard in `src/state/whiteboard.py` using `facebook/bart-large-mnli`—is also implemented and benchmarked in the repository, though it is not yet wired into `src/api/server.py` or `src/models/portfolio_backtest.py`.)*
3. **Backend Serving & Scheduler (`src/api/server.py`):**
   - **FastAPI** application (`lifespan`) with an async background refresh loop that syncs every `180s` (`REFRESH_INTERVAL_SECONDS = 180`) strictly during NSE market hours (`Mon–Fri, 09:15–15:30 IST`, tz-safe `timezone(timedelta(hours=5, minutes=30))`), executes exactly **one post-close sync** after `15:30 IST`, and pauses polling until next market open.
   - Uses `asyncio.Lock` (`refresh_lock`), `threading.Lock` guards (`_CACHE_LOCK`, `_STATUS_LOCK`, `_SURVEYOR_INIT_LOCK`, `_FULL_REFRESH_THREAD_LOCK`), singleton `CompanySurveyor` reuse (preventing repeated FinBERT weights reloads), and temporary-directory atomic staging before writing CSVs/JSON to disk.
   - Exposes `GET /`, `GET /api/status`, `POST /api/refresh`, `GET /api/allocate`, `POST /api/allocate`, and `POST /api/rebalance`.
4. **Frontend Dashboard (`frontend/index.html`):**
   - Minimal single-file HTML/CSS/JS SPA using `Inter` (`tabular-nums`) and `Chart.js 4.4.6` doughnut charts.
   - Displays header strategy badge (`126d Rolling Window · 58/42 Hysteresis · ±5% Drift Band`), market-hours sync indicator, Nifty 50 regime pill, exact-capital input (`min="1"`, `step="any"`, parsed with `parseFloat` without rounding), strategy mode selector, `5–60` trading-day Horizon Slider, `Deployed ₹` / `Money on Hold ₹` (2 decimals), horizon outlook cards, and a clean 9-column `Signal & Allocation Breakdown` table.
5. **Open-Source Licensing (`LICENSE`, `NOTICE`):**
   - Licensed under **Apache License, Version 2.0** (`Copyright 2026 Suhas Sreenath Iyengar`) with an explicit `NOTICE` attribution and financial/educational non-advice disclaimer.

### Active 13-Ticker Watchlist (`config/settings.py`)
`WIPRO.NS`, `KOTAKBANK.NS`, `KALYANKJIL.NS`, `RELIANCE.NS`, `SUNPHARMA.NS`, `MARUTI.NS`, `ITC.NS`, `LT.NS`, `HAL.NS`, `BAJFINANCE.NS`, `HDFCBANK.NS`, `LICI.NS`, `FEDERALBNK.NS`.

---

## 2. Validated Constants & Three-Pillar Signal Architecture

### Core Configured Parameters (`config/settings.py`)
| Parameter | Value | Purpose |
| :--- | :--- | :--- |
| `SVM_ROLLING_WINDOW` | `126` | Rolling trading-day window for SVM probability calibration |
| `BULLISH_THRESHOLD` | `0.58` | Upper hysteresis entry (`58.0` on `0–100` probability scale) |
| `BEARISH_THRESHOLD` | `0.42` | Lower hysteresis exit (`42.0` on `0–100` probability scale) |
| `REBALANCE_DRIFT_BAND` | `0.05` | `±5%` position/exposure drift threshold before rebalancing |
| `MIN_REBALANCE_TURNOVER` | `0.08` | `8%` minimum notional turnover gate (`POST /api/rebalance`) |
| `REBALANCE_INTERVAL_DAYS` | `5` | 5-trading-day (weekly) routine rebalance cadence |
| `MAX_SECTOR_WEIGHT` | `0.35` | `35%` max allocation cap per canonical sector |

### Live Signal Aggregation (`src/models/surveyor.py` & `src/api/server.py`)
- **Composite Rating (`evaluate_company`):**  
  $$\text{surveyor\_score} = 0.45 \cdot \text{technical\_score} + 0.30 \cdot \text{fundamental\_score} + 0.25 \cdot \text{sentiment\_score}$$
  Mapped via `_assign_signal`: `>= 60.0` $\rightarrow$ `BULLISH`, `>= 40.0` $\rightarrow$ `NEUTRAL`, `< 40.0` $\rightarrow$ `BEARISH`.
- **Horizon-Adaptive Ranking Weighting (`POST /api/allocate`, horizon $h \in [5, 60]$, $t = (h - 5)/55$):**  
  $$w_{\text{tech}} = 0.65 - 0.30 t, \quad w_{\text{news}} = 0.25 - 0.15 t, \quad w_{\text{fund}} = 0.10 + 0.45 t$$

### Pillar 1 — Technical (`src/models/surveyor.py`)
- **Model:** `Pipeline([("scaler", StandardScaler()), ("svm", CalibratedClassifierCV(estimator=SVC(kernel="rbf", C=0.5, random_state=42), method="sigmoid", cv=3))])`.
- **Features (17 total):**
  - *Stock (11):* `close_to_sma20`, `close_to_sma50`, `close_to_sma200`, `sma50_to_sma200`, `rsi_14`, `macd_hist`, `bb_pct`, `atr_pct`, `vol_ratio`, `return_5d`, `return_20d`.
  - *Macro & Relative (`^NSEI`, 6):* `nifty_ret_20d`, `nifty_dist_sma50`, `nifty_dist_sma200`, `nifty_vol_20d`, `rel_strength_20d`, `rel_strength_60d`.
- **Target Label & Embargo:** `fwd_20d = (Close.shift(-20) / Close) - 1.0 > 0`, trained on the most recent `MAX_TRAIN_ROWS = 126` (`SVM_ROLLING_WINDOW`) labeled rows ending strictly `LABEL_BUFFER_DAYS = 20` trading days prior to the evaluation cut-off (`cutoff_idx = len(valid_df) - 20`).
- **Hysteresis Regime:** Applied over the 20-day unlabelled tail scores using `58.0` entry (`BULL`) and `42.0` exit (`BEAR`).

### Pillar 2 — Fundamentals (`src/features/company_features.py`)
- **Non-Financial Corporates (8 weighted metrics):** `trailingPE` (12), `forwardPE` (13), `priceToBook` (10), `revenueGrowth` (15), `earningsGrowth` (15), `profitMargins` (12), `returnOnEquity` (13), `debtToEquity` (10).
- **Financial-Sector Override (`Bank`, `Insurance`, `Financial Services`):** Automatically detected via `sector == "Financial Services"`, `industry`/`sector` substring matching (`bank`, `financial`, `lending`, `insurance`), or ticker membership in `{HDFCBANK.NS, KOTAKBANK.NS, BAJFINANCE.NS, FEDERALBNK.NS, LICI.NS}`:
  - `returnOnEquity` (`30` weight, rewards `>= 0.14`–`0.18`)
  - `priceToBook` (`25` weight, rewards `1.0 <= P/B <= 3.5`, gentle taper above `4.0`)
  - `profitMargins` (`20` weight, rewards `>= 0.15`–`0.22`)
  - `earningsGrowth` / `revenueGrowth` average (`25` weight)
  - Weights normalize strictly over non-null metrics (`debt_penalty_skipped = True`); missing `debtToEquity`, `currentRatio`, or `freeCashflow` are never penalized.
  - Observed scores in `data/cleaned/surveyor_signals.json` (`2026-12-02`): `FEDERALBNK.NS` (`89.85`), `BAJFINANCE.NS` (`88.29`), `KOTAKBANK.NS` (`85.23`), `HDFCBANK.NS` (`84.46`), `LICI.NS` (`80.95`).

### Pillar 3 — Sentiment & Robustness (`src/models/surveyor.py`, `src/models/stress_test_news.py`, `docs/guardian_validation_report.md`)
- **Company Sentiment:** Batched `ProsusAI/finbert` classification over Google News RSS headlines: $\text{sentiment\_score} = \text{clip}((\text{mean}(\text{signed\_impact}) + 1.0) \cdot 50.0,\ 0,\ 100)$.
- **Adversarial Fake-News Stress Test (`src/models/stress_test_news.py`, Day 4 log in `docs/day_1_log.md`):**
  - *Fake Negative Shock (`WIPRO.NS`):* Injecting 5 fabricated SEBI fraud/CFO resignation headlines dropped FinBERT `59.44 -> 15.14`, moving composite score `77.17 -> 66.09`; `BULLISH` signal and `₹17,393.40` allocation stayed **INSULATED**.
  - *Fake Positive Shock (`ITC.NS`):* Injecting 5 fabricated mega-contract/buyback headlines raised FinBERT `40.39 -> 92.19`, moving composite score `40.84 -> 53.79`; `NEUTRAL` signal and `₹0` allocation stayed **INSULATED**.
- **Standalone Macro Monitor (`SilentGuardian`, `docs/guardian_validation_report.md`):** `facebook/bart-large-mnli` (`sum` threat aggregation, `0.42 YELLOW / 0.80 RED`) achieved `82.2%` (`37/45`) accuracy and `100.0%` `RED` safe-capture (`0` false halts) on the 45-headline Golden Stress Test, plus `0.00%` false-halt rate (`0/3,950` positive/neutral, `4,551/4,551` non-halt) on Financial PhraseBank.

### Historical Backtest vs. Live-Only Overlay Separation
| Component | Historical Backtest (`portfolio_backtest.py`) | Live App (`surveyor.py` + `server.py`) |
| :--- | :--- | :--- |
| Technicals + `SVM_RBF` | **Yes** (strictly causal point-in-time OHLCV + `^NSEI`) | **Yes** (`CalibratedClassifierCV`, 126d window) |
| Nifty `200-SMA` 50% Cap | **Yes** (1-day execution lag `nifty_bear[k - 1]`) | **Yes** (`cap_factor = 0.50` when `^NSEI < SMA_200`) |
| Fundamentals | **No** (deliberately excluded to ensure zero `yfinance.info` look-ahead) | **Yes** (30% composite weight + horizon blend) |
| FinBERT News Sentiment | **No** (not in historical CSV backtester; replay RSS helper exists in `surveyor.py`) | **Yes** (25% composite weight + horizon blend) |
| Silent Guardian (`BART-mnli`) | **No** (separate offline safety monitor / benchmark) | **No** (separate service scaffold in `src/runners/run_guardian.py`) |

---

## 3. Walk-Forward Backtest Design & Observed Artifacts (`src/models/portfolio_backtest.py`)

### Validation & Simulation Architecture Implemented in Code
- **Calendar & Dynamic Universe Entry:** `_build_market_panel` builds `sim_dates` from `^NSEI` starting `OOS_START_DATE = "2019-01-01"` (using 2018 bars for initial warm-up). Each stock uses a causal `min_periods=60` warm-up fallback for bars `60–199` on `sma_200` and remains `NaN`/ineligible until accumulating `MIN_ELIGIBLE_HISTORY_BARS = 252` valid trading days (so post-2018 listings such as `LICI.NS` enter dynamically ~1 year post-IPO).
- **Leakage Controls:** `LABEL_BUFFER_DAYS = 20` training embargo (`train_end = i - 20`), `1`-day execution lag (`sig_idx = k - 1` determines weights applied to `day_rets[k]`), `retrain_every = 60` trading days.
- **Weekly Execution + Macro Emergency Exit:** Routine stock flips and `±5%` drift checks execute on a `rebalance_every = 5` trading-day schedule (`DEFAULT_TRAIN_WINDOW = 126`, `58/42` hysteresis, `DEFAULT_DRIFT_BAND = 0.05`). If `^NSEI` drops below `200-SMA` (`nifty_bear[k-1] == True`) while portfolio exposure exceeds `50%`, `breaker_activated` overrides the weekly schedule to cut exposure immediately on that day.
- **Friction & Indian Tax Modeling:**
  - `20 bps` RT statutory baseline (`--tx-cost-bps 10.0` per side).
  - `35 bps` RT all-in NSE delivery friction (`DELIVERY_ALLIN_RT_BPS = 35.0`).
  - `20%` Indian STCG tax (`STCG_TAX_RATE = 0.20`, Section 196 / former Section 111A): tracks per-ticker average cost basis including buy/sell fees, deducts `20%` tax on net realized short-term gains on each April 1 financial-year boundary, and carries net fiscal-year losses forward.
- **Diagnostics Printed by `print_full_report`:** 4-stage ablation ladder, benchmarks (`13-Stock Equal-Weight B&H` + `Nifty 50 B&H`), `Final Value`, `CAGR`, `Net Sharpe`, `Sortino`, `Calmar`, `MaxDD`, `Annual Turnover`, `Hit Rate`, `Beta`, `Annualized Alpha`, `1,000`-run circular block-bootstrap (`block=20`) 95% Sharpe CI, Bailey–López de Prado `PSR(SR>0)` & `PSR(SR>Nifty)`, 3 market sub-regimes (`2019-2020`, `2021-2022`, `2023-2026`), and a `3x3x3` Parameter Sensitivity Grid (`52/48, 55/45, 58/42` × `126, 252, 378` × `0%, 5%, 8%`).

### Observed Backtest Artifacts on Disk (Important Audit Note)
> [!IMPORTANT]
> **Artifact State Disclosure:** `portfolio_backtest.py` prints full summary tables (`Sortino`, `Calmar`, `Turn/Yr`, `Hit%`, `Beta`, `Alpha%`, `Bootstrap CI`, `PSR`, `Sub-Regime Breakdown`, and the `27-config Sensitivity Grid`) strictly to `stdout`—it writes only daily curves to `data/cleaned/portfolio_backtest.csv` and summary legends for 5 curves to `docs/assets/portfolio_backtest_latest.png`. Furthermore, the files currently on disk (`portfolio_backtest.csv` / `portfolio_backtest_latest.png`, dated `2020-12-02` to `2026-12-02`) reflect an earlier run before full `2018-01-01` history ingestion and before adding `CalibratedClassifierCV(method="sigmoid", cv=3)` in `surveyor.py`: rows `2020-12-02` through `2022-12-07` (500 bars) sit at `0.0%` equity exposure while awaiting 252-bar eligibility from legacy 5-year CSVs, compressing 6-year headline CAGRs relative to active years (`2022-12-08` to `2026-12-02`). Unsaved stdout-only fields below are marked transparently as not persisted on disk.

#### Table 1A — Latest Persisted Run on Disk (`2020-12-02` to `2026-12-02`, 1,482 OOS Trading Days; Equity Initially 0% Until `2022-12-08`)
*(Values read verbatim from `data/cleaned/portfolio_backtest.csv` row 1483 and `docs/assets/portfolio_backtest_latest.png` legends; initial capital ₹100,000.00)*

| Strategy | Final Value (₹) | CAGR% | Net Sharpe | MaxDD% | Other Stdout Metrics (`Sortino`, `Calmar`, `Turn/Yr`, `Hit%`, `Beta`, `Alpha%`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Ablation 1: Tech-Only Equal-Weight (Net)` | ₹192,761.32 | +11.56% | 0.88 | Not persisted on disk | Stdout-only (not saved in CSV/PNG) |
| `Ablation 2: Tech + Nifty 200-SMA Filter (Net)` | ₹177,152.80 | Not persisted | Not persisted | Not persisted on disk | Stdout-only (not saved in CSV/PNG) |
| `Ablation 3: Tech + Macro + Inv-Vol Sizing (Net)` | ₹166,581.05 | Not persisted | Not persisted | Not persisted on disk | Stdout-only (not saved in CSV/PNG) |
| `Ablation 4: Full System Eq-Weight + Weekly ±5% (Net)` *(20 bps)* | **₹195,199.92** | **+11.80%** | **1.07** | **-20.42%** | Stdout-only (not saved in CSV/PNG) |
| `Full System Eq-Weight + Weekly ±5% (35 bps Net)` | ₹185,704.32 | Not persisted | Not persisted | Not persisted on disk | Stdout-only (not saved in CSV/PNG) |
| `Full System Post-Tax (35 bps + 20% STCG)` | ₹168,521.96 | +9.09% | 0.83 | -23.24% | Stdout-only (not saved in CSV/PNG) |
| `13-Stock Equal-Weight Buy & Hold` | ₹217,963.15 | +13.87% | 1.03 | -21.74% | Stdout-only (not saved in CSV/PNG) |
| `Nifty 50 Buy & Hold` | ₹195,748.74 | +11.85% | 0.88 | -17.23% | Stdout-only (not saved in CSV/PNG) |

#### Table 1B — Active-Window Benchmark Comparison Logged in `docs/day_1_log.md` (`2023-04-13` to `2026-11-30`, 894 OOS Trading Days, 20 bps RT, Daily Event-Driven Flip Model)
*(Included for active-window context prior to the 2018–2026 weekly/calibrated upgrade; full 2019–2026 tables require running `python -m src.ingestion.company_data` + `python -m src.models.portfolio_backtest`)*

| Strategy | Final Value (₹) | Total Return | CAGR% | Net Sharpe | MaxDD% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Equal-Weight (Net)` | ₹2,26,470.65 | +126.47% | 25.23% | 1.50 | -20.04% |
| `Inv-Vol + Nifty Cap (Net)` | ₹1,84,103.35 | +84.10% | 18.29% | 1.45 | -16.84% |
| `Inv-Vol (No Cap, Net)` | ₹2,00,061.03 | +100.06% | 21.03% | 1.37 | Not recorded |
| `Nifty 50 Buy & Hold` | ₹1,46,682.47 | +46.68% | 11.12% | 0.90 | Not recorded |

#### Table 2 — Statistical Significance, Sub-Regime & Sensitivity Grid Status on Disk
- **Circular Block Bootstrap (`N = 1,000`, `block = 20d`) & `PSR(SR>0)` / `PSR(SR>Nifty)`:** Implemented in `_circular_block_bootstrap_sharpe_ci` and `_compute_psr` (`src/models/portfolio_backtest.py`); numeric outputs are stdout-only and not persisted on disk.
- **Market Sub-Regimes (`2019-2020`, `2021-2022`, `2023-2026`):** Implemented in `_compute_subregime_metrics` (`src/models/portfolio_backtest.py`); stdout-only and not persisted on disk. (Note: `portfolio_backtest.csv` shows `0%` strategy exposure throughout `2021-2022` in the unrefreshed pre-2018 CSV.)
- **27-Config Parameter Sensitivity Grid (`3x3x3`):** Evaluates `SENSITIVITY_HYSTERESIS = [(52.0, 48.0), (55.0, 45.0), (58.0, 42.0)]` $\times$ `SENSITIVITY_WINDOWS = [126, 252, 378]` $\times$ `SENSITIVITY_DRIFT_BANDS = [0.00, 0.05, 0.08]` on `use_inv_vol=False` weekly cadence (`_run_sensitivity_grid` in `src/models/portfolio_backtest.py`); `min`/`median`/`max` Sharpe & CAGR are stdout-only and not persisted on disk.

---

## 4. Live NSE Execution & Allocation Rules (`src/api/server.py`)

### Portfolio Construction (`POST /api/allocate` & `GET /api/allocate`)
1. **Exact Arbitrary Rupee Budgets:** Accepts any positive `capital: float` (`gt=0.0`, e.g., `1000`, `2345.50`), with frontend `#capital-input` using `min="1"`, `step="any"`, and `parseFloat` without rounding to `100`/`1,000`.
2. **Expectancy-Gated Qualifying Pool & Fallback:**
   - Computes probability-weighted forward expected return $E[R_h] = p \cdot \mu_{\text{up}} + (1 - p) \cdot \mu_{\text{down}}$ where $p = \text{technical\_score} / 100$ over 10d, 20d, and slider horizon $h \in [5, 60]$.
   - Selects affordable (`close <= deployable_capital`) `signal == "BULLISH"` stocks passing positive expectancy (`exp_ret_h > 0`, `exp_ret_10d > 0`, `exp_ret_20d > 0`), falling back to top-ranked affordable `BULLISH` picks sorted by `(horizon_score, conviction)` if zero candidates pass positive trailing drift.
3. **Conviction Weighting & Sector/Macro Caps:**
   - **Macro Cap:** Enforces `cap_factor = 0.50` (`BEAR_REGIME_CAPITAL_CAP`) whenever `^NSEI < 200-SMA`.
   - **Conviction (`optimal`):** $\text{conviction} = \frac{\max(E[R_h],\ 0.001) \cdot (\text{horizon\_score} / 100)}{\max(\sigma_{20d},\ 0.05)^{0.25 + t}}$, iteratively capped at `OPTIMAL_MAX_STOCK_WEIGHT = 0.40` per stock and `MAX_SECTOR_WEIGHT = 0.35` per canonical sector (grouping `Banking`, `Insurance`, and `Financial Services` tickers under `Financials`). Equal-Weight mode assigns uniform weights subject to `MAX_STOCK_WEIGHT = 0.25` and `MAX_SECTOR_WEIGHT = 0.35`.
   - **Small-Capital Sector Ceiling (`_effective_sector_ceiling`):** Strictly enforces `0.35 * deployable_capital` when `deployable_capital >= ₹10,000`; below `₹10,000`, raises the effective sector ceiling to $\max(0.35 \cdot \text{deployable\_capital},\ \min(\text{close}))$ so affordable whole shares (e.g., `FEDERALBNK.NS` at ₹357 on a ₹1,000 budget) are not blocked by rigid percentage rounding.
4. **Two-Phase Whole-Share Execution & Cash Accounting:**
   - **Pass 1 (Diversification Pass):** Allocates `1` whole share across unique qualified `BULLISH` picks whenever `price <= remaining_cash` and within the effective sector ceiling—even if `price > target_weight * deployable_capital`.
   - **Pass 2 (Remainder Deployment):** Iteratively stacks whole shares ordered by rupee deficit `(target_rupees - current_invested, conviction)`, strictly honoring `current_invested + price <= target_rupees` and the sector ceiling. Unallocated remainder (fractional residuals or risk-capped cash) stays in exact 2-decimal `money_on_hold` alongside `deployed_capital`.

### Stateful Drift-Band Rebalancing (`POST /api/rebalance`)
- Evaluates live `holdings` (share counts) + `cash` against current signals and target weights:
  - **Immediate Forced Exits:** Sells `100%` of any held position no longer `BULLISH` or failing eligibility, and immediately trims exposure toward `50%` if `^NSEI < 200-SMA` activates above `50% + REBALANCE_DRIFT_BAND`.
  - **Drift Band (`±5%`) & Min Turnover (`8%`):** Holds continuing `BULLISH` holdings within `±5%` of target weight unchanged (`HOLD`). When no forced exit or macro breaker is active, suppresses trades entirely (`rebalance_required = False`) if candidate two-way turnover falls below `MIN_REBALANCE_TURNOVER = 0.08`.
