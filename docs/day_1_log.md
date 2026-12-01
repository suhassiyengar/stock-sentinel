# My Research — Stock Sentinel

## Day 1

- **Date:** November 28, 2026
- **Timestamp:** 10:00 PM – 11:10 PM IST

### The Thesis

I am starting small and testing whether this can actually work.

Stocks don't run on probability—they run on emotions.

But what if we can predict that? Then what happens?

### The 3-Model Architecture

Instead of forcing one giant model to do everything, I am splitting the system into three specialists that communicate through a shared real-time state ("Whiteboard"):

- **The Surveyor (Model 1):** Reads company-specific news and filings, turning them into dense embeddings that capture what happened.
- **The Predictor (Model 2):** Watches live stock prices and volume every second, combining market action with Model 1's embeddings to predict short-term reactions.
- **The Silent Breaker (Model 3):** Sits quietly in the background monitoring global, geopolitical, and macroeconomic news. It stays silent on normal days (`GREEN`), signals caution (`YELLOW`), and triggers a kill switch (`RED`) when major external shocks hit so trades don't get wiped out.

### Day 1 Progress — Building & Benchmarking Model 3 (The Silent Breaker)

- **Repository Setup:** Initialized the modular `stock-sentinel` Python repository with separate layers for ingestion, cleaning, shared state, models, and tests.
- **Data Procurement:** Built `src/ingestion/global_news.py` to pull live global and market headlines via RSS feeds (CNBC World, BBC World, ET Markets, Yahoo Finance) with error handling and UTC timestamping.
- **Data Cleaning & Noise Removal:** Built and tested `src/cleaning/text_cleaner.py` to strip HTML/URLs, remove wire prefixes, filter stale articles, deduplicate near-identical headlines, fix punctuation joins, and filter out automated stock-ticker liveblog spam.
- **3-Model Benchmark (`src/models/benchmark_guardian.py`):** Ran DeBERTa-v3-small, BART-large-mnli, and FinBERT head-to-head on 15 cleaned headlines:
  - **Winner — BART-large-mnli:** Cleanly separated real military/war escalations (> 0.90, `RED`) from routine tech and corporate news (< 0.55, `GREEN`).
  - **DeBERTa-v3-small:** Eliminated—severely uncalibrated (flagged routine sports sponsorship news as 0.96 `RED`).
  - **FinBERT:** Eliminated for Model 3—measures general financial negativity rather than systemic shocks.
- **Full 75-Headline Stress Test (`--bart-only`):** Evaluated BART-large-mnli across all three active sources (`cnbc_world`, `bbc_world`, `et_markets`). BART successfully ignored BBC local crime/accident noise, but broad compound labels (`"central bank or macroeconomic shock"`, `"geopolitical crisis or war"`) triggered a 20% `RED` false-alarm rate on routine RBI previews, ECB news, and political interviews.

### Next Up (Day 2)

- **Build Model 3 (`src/models/guardian.py`):** Lock in `facebook/bart-large-mnli` with sharper, acute threat labels (e.g., `"breaking military attack or sudden war escalation"`) plus explicit `"safe"` absorber labels for routine market commentary and political interviews, then re-evaluate on all 75 headlines to verify false alarms drop.
- **Shared Whiteboard & Live Loop:** Build `src/state/whiteboard.py` to broadcast `GREEN` / `YELLOW` / `RED` status and wire it into the 15-second live news poller.


---

## Day 2

- **Date:** November 29, 2026
- **Focus:** Model 3 (Silent Guardian) Calibration, GPU Acceleration, Shared Whiteboard & Full Validation

### Day 2 Progress

- **Model 3 Calibration & Golden Stress Test (`src/models/guardian.py`, `data/validation/golden_headlines.json`, `src/models/validate_guardian.py`):**
  - Switched `SilentGuardian` to `sum` probability aggregation across 4 threat labels with 3 safe absorber labels and calibrated thresholds (`0.42` `YELLOW` / `0.80` `RED`).
  - Built the 45-headline Golden Stress Test (`15 GREEN`, `15 YELLOW`, `15 RED`) and raised Model 3 performance from **51.1%** (v1) to **82.2%** (v3) with **100.0% RED safe-capture** and **0 dangerous misses**.
- **Shared Whiteboard & Live Runner (`src/state/whiteboard.py`, `src/runners/run_guardian.py`):**
  - Implemented atomic JSON whiteboard persistence (`os.replace`) with 15-minute cooldown protection and immediate severity escalation (`RED` > `YELLOW` > `GREEN`), verified by `tests/test_whiteboard.py`.
  - Built the 15-second live runner loop integrating RSS ingestion, text cleaning, `SilentGuardian`, and `Whiteboard`, and replaced the deprecated Yahoo Finance RSS URL with Google News Business.
- **GPU Acceleration:** Reconfigured PyTorch with CUDA 12.4 (`torch-2.6.0+cu124`) on RTX 3050 Laptop GPU and updated `src/models/guardian.py` and `src/models/benchmark_models.py` for automatic CUDA `fp16` inference with VRAM cleanup (`gc.collect()` + `torch.cuda.empty_cache()`) between models.
- **Cross-Model Benchmark (45-Headline Golden Stress Test):**
  - `facebook/bart-large-mnli`: **82.2% accuracy (37/45)**, **93.3% GREEN clean**, **100% RED safe-capture**, **0 dangerous misses**, **0 false halts**.
  - `DeBERTa-v3-large` (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`): **73.3% accuracy (33/45)**, **60.0% GREEN clean**, **100% RED safe-capture**, **0 dangerous misses**, **2 false halts**.
  - **Decision:** Locked `facebook/bart-large-mnli` (`sum` aggregation, `0.42` `YELLOW` / `0.80` `RED`) as production Model 3.
- **Large-Scale False-Halt Stress Test (Financial PhraseBank, `n=4,551`):**
  - Built and ran `src/models/benchmark_phrasebank.py`.
  - Achieved **0.00% False-Halt Rate** (0 `RED` across 3,950 positive/neutral sentences and 0 `RED` overall; max score `0.7902`), **100.00% Non-Halt Accuracy** (`4,551/4,551`), and **93.92% Positive+Neutral Strict GREEN Accuracy** (`3,710/3,950`).
- **Automated Validation Report:**
  - Built `src/models/generate_validation_report.py` generating `docs/guardian_validation_report.md` and charts in `docs/assets/` (`v1_v2_v3_progression.png`, `bart_vs_deberta_confusion_matrices.png`, `bart_vs_deberta_score_distributions.png`, `phrasebank_stress_test.png`).

### Next Step

- Begin Model 1 (Company Surveyor) in `src/models/company_reader.py`.


---

## Day 3

- **Date:** November 30, 2026
- **Focus:** Model 1 (Company Surveyor) ML Benchmarking, Nifty 50 Regime Features & Production Integration

### Day 3 Progress

- **Benchmarking Infrastructure (`src/models/benchmark_surveyor_ml.py`):**
  - Added `--max-train-rows 500` rolling training window cap to eliminate $O(n^3)$ slowdowns and drop stale market regimes.
  - Added per-ticker runtime progress prints and timestamped PNG chart archiving (`docs/assets/surveyor_ml_benchmark_<timestamp>.png` + `_latest.png`).
- **5-Year Walk-Forward ML Benchmarking (897 OOS Days, Hysteresis 55/45):**
  - Benchmarked 8+ classifiers and ensembles (`GPC_RBF`, `GaussianNB`, `LogisticReg`, `LogReg_C01`, `RandomForest`, `HistGB`, `SVM_RBF`, `ExtraTrees`, `GPC_RF_Ensemble`, `GPC_LR_Ensemble`, `LogReg_HistGB_Ensemble`).
  - Identified a model-swapping ceiling (~0.69 Sharpe) on stock-only technicals.
- **Nifty 50 (`^NSEI`) Regime Feature Upgrade & Multi-Sector Stress Test:**
  - Added 6 leak-free macro/relative features (`nifty_ret_20d`, `nifty_dist_sma50`, `nifty_dist_sma200`, `nifty_vol_20d`, `rel_strength_20d`, `rel_strength_60d`).
  - Stress-tested across 9 NSE sectors (`WIPRO.NS`, `KOTAKBANK.NS`, `KALYANKJIL.NS`, `RELIANCE.NS`, `SUNPHARMA.NS`, `ITC.NS`, `LT.NS`, `HAL.NS`, `BAJFINANCE.NS`).
  - **`SVM_RBF` (`C=0.5`)** won decisively: **+99.52% Mean Return**, **0.72 Mean Sharpe**, **-25.46% Mean MaxDD** (tightest drawdown of all models), beating Buy & Hold's Sharpe on 5/9 stocks (`WIPRO.NS`, `KOTAKBANK.NS`, `KALYANKJIL.NS`, `RELIANCE.NS`, `SUNPHARMA.NS`).
- **Production Integration (`src/models/surveyor.py` & `config/settings.py`):**
  - Locked `SVM_RBF` (`C=0.5`) + Nifty 50 regime features + 55/45 hysteresis + 500-day rolling window into Model 1 (`surveyor.py`).
  - Expanded default NSE watchlist to 10 diversified stocks (replacing `TATAMOTORS.NS` with `M&M.NS`).

### Next Step

- Ingest 5-year historical data across the 10-stock NSE watchlist (`src/ingestion/company_data.py`), validate live Model 1 outputs (`src/models/surveyor.py`), and begin Model 2 (The Predictor).


---

## Day 4

- **Date:** December 1, 2026
- **Focus:** Walk-Forward Portfolio Backtest, Adversarial News Stress Test, FastAPI Allocator API & Institutional UI

### Day 4 Progress

- **Walk-Forward Portfolio Backtest (`src/models/portfolio_backtest.py`):**
  - Upgraded to event-driven regime-flip rebalancing and added `Inv-Vol (No Cap, Net)` alongside `Equal-Weight (Net)`, `Inv-Vol + Nifty Cap (Net)`, and `Nifty 50 Buy & Hold` (`2023-04-13` to `2026-11-30`, 894 OOS days, 20 bps round-trip cost, ₹100,000 capital).
  - **`Equal-Weight (Net)`:** ₹2,26,470.65 (**+126.47%**, **25.23% CAGR**, **1.50 Sharpe**, **-20.04% MaxDD**).
  - **`Inv-Vol + Nifty Cap (Net)`:** ₹1,84,103.35 (**+84.10%**, **18.29% CAGR**, **1.45 Sharpe**, **-16.84% MaxDD**).
  - **`Inv-Vol (No Cap, Net)`:** ₹2,00,061.03 (**+100.06%**, **21.03% CAGR**, **1.37 Sharpe**).
  - **`Nifty 50 Buy & Hold`:** ₹1,46,682.47 (**+46.68%**, **11.12% CAGR**, **0.90 Sharpe**).
- **Adversarial False-News Stress Test (`src/models/stress_test_news.py`):**
  - Injected fabricated catastrophic headlines into `WIPRO.NS`: FinBERT `59.44 -> 15.14`, composite score `77.17 -> 66.09`, **`BULLISH`** & ₹17,393.40 allocation **INSULATED**.
  - Injected fabricated euphoric headlines into `ITC.NS`: FinBERT `40.39 -> 92.19`, composite score `40.84 -> 53.79`, **`NEUTRAL`** & ₹0 allocation **INSULATED**.
- **FastAPI Backend (`src/api/server.py`):**
  - Built conviction-weighted `optimal` allocation mode (default) with a strict 2-phase price-aware whole-share allocator (min 3 affordable stocks, diversifies across unique optimal picks before repeating shares) and `money_on_hold` accounting.
  - Aligned 10-day and 20-day expected returns with `SVM_RBF` probability (`p * mu_up + (1 - p) * mu_down`).
  - Wired automatic `yfinance` price/OHLCV refresh + FinBERT scoring into a 3-minute `lifespan` background worker with `asyncio.Lock` (`refresh_lock`) and `GET /api/status`.
- **Minimal Institutional Frontend (`frontend/index.html`):**
  - Designed light-mode fintech dashboard (`Inter` + `tabular-nums`, Chart.js doughnut chart, 10d/20d outlook cards, loading/buffer overlay, `Money on Hold` display, and silent 3-minute `Auto-sync` polling).
- **Research Documentation:**
  - Drafted IEEE conference-format paper for Stock Sentinel (`stock_sentinel_ieee_paper.pdf`) with embedded backtest figure.

### Next Up (Day 5)

- Weekly/drift-band rebalancing to cut ~14% transaction-cost drag, optional extreme-sentiment veto (`News < 20`), and `README.md` / open-source polish.
