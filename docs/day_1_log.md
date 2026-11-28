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
