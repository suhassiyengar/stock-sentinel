# Stock Sentinel (v1.0)

Quantitative NSE equity signal, walk-forward validation, and whole-share portfolio optimization engine built with FastAPI, calibrated `SVM_RBF`, sector-aware fundamentals, and `FinBERT` headline sentiment.

---

## Demo

### Whole-Share Allocator & Outlook (`Optimal (Model)` · `20 Days` Balanced)
![Stock Sentinel Allocator Dashboard](docs/assets/demo_dashboard_allocator.png)
*Exact rupee budget (`₹10,000`) optimized across qualified `BULLISH` NSE picks (`Deployed ₹9,826.95`, `Money on Hold ₹173.05`) with `20-DAY OUTLOOK` vs `10-DAY BASELINE` projections and one-click `Store Allocation`.*

### My Stored Portfolio (`data/stored_portfolio.json`)
![My Stored Portfolio Tracking](docs/assets/demo_stored_portfolio.png)
*Local holdings tracker displaying `TOTAL INVESTED` (`₹9,826.95`), estimated `Net after STT & STCG`, `20D EXPECTED OUTLOOK`, and drift/signal rebalance tags (`0 EXIT · 2 TRIM · 2 ADD · 1 HOLD`).*

### Signal & Allocation Breakdown
![Signal and Allocation Breakdown](docs/assets/demo_signal_breakdown.png)
*Three-pillar (`TECH`, `FUND`, `NEWS`) scoring matrix assigning whole-share quantities strictly to qualified `BULLISH` signals while keeping `NEUTRAL` names unallocated.*

### Horizon-Adaptive Allocation (`35 Days` · `Steady / Lower Risk`)
![Horizon Slider Steady Risk Mode](docs/assets/demo_horizon_outlook.png)
*Sliding the horizon control to `35 Days` shifts factor tilts toward steady medium-term fundamentals/stability (`Deployed ₹6,749.05`, `Money on Hold ₹3,250.95`) and compares the `35-DAY OUTLOOK` against the `20-DAY BASELINE`.*

---

## Core Architecture

1. **Resilient Market & News Ingestion (`src/ingestion/company_data.py`):**
   - Fetches auto-adjusted (`auto_adjust=True`) daily OHLCV history back to `2018-01-01` via `yfinance` (`^NSEI` benchmark fetched from `2017-01-01` in watchlist CLI mode) and snapshots 16 company fundamentals (`FUNDAMENTAL_KEYS`).
   - Collects Google News RSS headlines per ticker using `feedparser>=6.0.14` with a standard-library `urllib.request` + `xml.etree.ElementTree` fallback parser, jittered `1.0–1.6s` inter-ticker pacing, and up to two exponential-backoff retries (`2.0s`, `5.0s`) on HTTP `429`.

2. **Three-Pillar Signal Engine (`src/features/company_features.py`, `src/models/surveyor.py`):**
   - **Technical Pillar (`45%`):** `CalibratedClassifierCV(SVC(kernel="rbf", C=0.5), method="sigmoid", cv=3)` trained on 17 stationary stock and `^NSEI` macro features over a `126`-trading-day rolling window with a strict `20`-trading-day forward label embargo (`LABEL_BUFFER_DAYS = 20`) and `58/42` probability hysteresis.
   - **Fundamental Pillar (`30%`):** Corporate metrics (`P/E`, `P/B`, revenue/earnings growth, margins, ROE, debt-to-equity) plus automatic financial-sector scoring (`returnOnEquity`, `priceToBook`, `earningsGrowth`/`revenueGrowth`, `profitMargins`) for banks, NBFCs, and insurers (`HDFCBANK.NS`, `KOTAKBANK.NS`, `BAJFINANCE.NS`, `FEDERALBNK.NS`, `LICI.NS`) without missing-ratio penalties.
   - **News Sentiment Pillar (`25%`):** Batched `ProsusAI/finbert` inference over company RSS headlines mapped onto a `0–100` scale.
   - **Standalone Macro Monitor (`src/models/guardian.py`, `src/state/whiteboard.py`):** `facebook/bart-large-mnli` geopolitical/macro news monitor and whiteboard (`GREEN`, `YELLOW`, `RED`).

3. **Leak-Free Walk-Forward Backtester (`src/models/portfolio_backtest.py`):**
   - Point-in-time OHLCV + `^NSEI` simulation anchored on the `^NSEI` trading calendar (`OOS_START_DATE = "2019-01-01"`) with `252`-bar dynamic IPO entry eligibility (e.g., `LICI.NS`), `1`-day signal-to-execution lag, `5`-trading-day weekly rebalance cadence, `±5%` drift bands, `50%` Nifty `200-SMA` bear circuit breaker, `20 bps` statutory vs `35 bps` all-in NSE delivery friction, `20%` April 1 Section 196 STCG tax, circular block bootstrap (`1,000` runs), and a `3x3x3` parameter sensitivity grid.

4. **Live Allocation, Rebalancing & Local Portfolio Store (`src/api/server.py`, `frontend/index.html`):**
   - Strictly filters deployable candidates to `signal == "BULLISH"` stocks under the `50%` `^NSEI < SMA_200` macro exposure cap and continuous indivisible-share sector ceilings (`max(0.35 * deployable_capital, min_sector_price)`).
   - Optimizes whole-share allocations across arbitrary rupee budgets using a warm-started `DFS + Branch-and-Bound` integer solver (`max_nodes = 15000`) maximizing `expected_edge + 0.04 * unique_stocks - 0.65 * weight_tracking_penalty`.
   - Tracks saved/manual holdings locally in `data/stored_portfolio.json` with live unrealized P&L, estimated post-STT/STCG net gains, `5–60d` horizon projections, and rebalance status tags (`EXIT`, `TRIM`, `ADD`, `HOLD`).

---

## Validated Parameters (`config/settings.py` & `src/models/surveyor.py`)

| Parameter | Value | Role |
| :--- | :--- | :--- |
| `SVM_ROLLING_WINDOW` | `126` | Rolling trading-day fit window for `SVM_RBF` probability calibration |
| `BULLISH_THRESHOLD` | `0.58` | Upper hysteresis threshold (`58.0` probability) for `BULL` regime entry |
| `BEARISH_THRESHOLD` | `0.42` | Lower hysteresis threshold (`42.0` probability) for `BEAR` regime exit |
| `REBALANCE_INTERVAL_DAYS` | `5` | Routine weekly rebalance cadence (trading days) |
| `REBALANCE_DRIFT_BAND` | `0.05` | `±5%` position/exposure drift threshold before triggering trades |
| `MIN_REBALANCE_TURNOVER` | `0.08` | `8%` minimum notional turnover filter when no forced exit is active |
| `MAX_SECTOR_WEIGHT` | `0.35` | `35%` canonical sector exposure ceiling (`Financials` grouped) |
| `MAX_STOCK_WEIGHT` / `OPTIMAL_MAX_STOCK_WEIGHT` | `0.25` / `0.40` | Per-stock caps in equal-weight vs `optimal` conviction sizing |
| `BEAR_REGIME_CAPITAL_CAP` | `0.50` | Macro circuit breaker cutting equity exposure to `50%` when `^NSEI < SMA_200` |

**Active 13-Ticker NSE Watchlist (`SURVEYOR_WATCHLIST`):**  
`WIPRO.NS`, `KOTAKBANK.NS`, `KALYANKJIL.NS`, `RELIANCE.NS`, `SUNPHARMA.NS`, `MARUTI.NS`, `ITC.NS`, `LT.NS`, `HAL.NS`, `BAJFINANCE.NS`, `HDFCBANK.NS`, `LICI.NS`, `FEDERALBNK.NS`.

---

## Project Structure

```text
stock-sentinel/
├── config/
│   ├── __init__.py
│   └── settings.py                  # Watchlist, strategy constants, and feed URLs
├── data/
│   ├── raw/companies/               # Ingested OHLCV CSVs, fundamentals JSON, RSS CSVs
│   ├── cleaned/                     # Surveyor signals JSON and backtest CSVs
│   └── stored_portfolio.json        # Local saved/manual holdings store (runtime)
├── docs/
│   ├── DEV_LOG.md                   # Engineering development & v1.0 release log
│   ├── PROJECT_EVALUATION_SUMMARY.md
│   └── assets/                      # Backtest charts & README demo screenshots
├── frontend/
│   └── index.html                   # Single-page allocator & stored portfolio UI
├── src/
│   ├── ingestion/company_data.py    # OHLCV, fundamentals, and rate-limited RSS ingestion
│   ├── features/company_features.py # Technical indicators & sector-aware fundamentals
│   ├── models/surveyor.py           # Model 1: Calibrated SVM_RBF + FinBERT engine
│   ├── models/portfolio_backtest.py # Walk-forward ablations, tax, bootstrap, & grid
│   ├── models/guardian.py           # Model 3: Silent Guardian macro risk classifier
│   └── api/server.py                # FastAPI server, DFS+B&B optimizer, & portfolio store
├── requirements.txt
├── LICENSE                          # Apache License 2.0
└── NOTICE                           # Attribution & financial non-advice disclaimer
```

---

## Quickstart

1. Create and activate the virtual environment, then install dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Fetch historical NSE OHLCV, fundamentals, and company headlines:

   ```powershell
   python -m src.ingestion.company_data
   ```

3. Run the leak-free walk-forward backtest and ablation report:

   ```powershell
   python -m src.models.portfolio_backtest
   ```

4. Start the FastAPI web dashboard server:

   ```powershell
   uvicorn src.api.server:app --reload
   ```

### API Endpoints (`src/api/server.py`)

- `GET /` — Serves the Stock Sentinel SPA (`frontend/index.html`).
- `GET /api/status` & `POST /api/refresh` — Market-hours auto-sync status and manual `CompanySurveyor` rescan.
- `GET /api/allocate` & `POST /api/allocate` — Exact-capital `DFS + Branch-and-Bound` allocation and `5–60d` horizon projections.
- `POST /api/rebalance` — Stateful drift-band (`±5%`), minimum turnover (`8%`), macro breaker (`50%`), and non-`BULLISH` exit checks.
- `GET /api/portfolio`, `POST /api/portfolio/commit`, `POST /api/portfolio/position`, `DELETE /api/portfolio/position/{ticker}`, `DELETE /api/portfolio` — Local stored portfolio persistence and live tracking.

---

## License & Disclaimer

Licensed under the **Apache License, Version 2.0** (`Copyright 2026 Suhas Sreenath Iyengar`). See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full license terms and the educational/research non-advice disclaimer.
