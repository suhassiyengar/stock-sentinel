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
