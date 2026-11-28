# Stock Sentinel

A modular Python scaffold for a 3-model live stock prediction and risk-gating system.

> **Status:** Initial repository scaffold and ingestion/cleaning layout only. No ML/NLP model weights, training code, or heavy inference dependencies are included yet.

## 3-Model Pipeline Architecture

```text
  [Global News Feeds (RSS / Yahoo)]
                 │
                 ▼
       src/ingestion/global_news.py
                 │  (raw headlines -> data/raw/)
                 ▼
       src/cleaning/text_cleaner.py
                 │  (deduped text -> data/cleaned/)
                 ▼
    ┌────────────────────────────────────────────────────────┐
    │  Model 3: Silent Guardian (src/models/guardian.py)     │
    │  Monitors macro/market risk -> updates shared state    │
    └────────────────────────────────────────────────────────┘
                 │  sets GREEN / YELLOW / RED
                 ▼
       src/state/whiteboard.py  ◄───────────────────────────┐
                 │                                          │
                 ▼                                          │
    ┌────────────────────────────────────┐                  │
    │ Model 1: Company News Encoder      │                  │
    │ (src/models/company_reader.py)     │                  │
    └────────────────────────────────────┘                  │
                 │  company signal                          │
                 ▼                                          │
    ┌────────────────────────────────────┐                  │
    │ Model 2: Live Price Reaction       │──────────────────┘
    │ (src/models/live_trader.py)        │  reads risk state
    └────────────────────────────────────┘
```

### Components

1. **Ingestion (`src/ingestion/`)**
   - `global_news.py`: Polls global RSS and Yahoo News feeds and stores raw payloads in `data/raw/`.
2. **Cleaning (`src/cleaning/`)**
   - `text_cleaner.py`: Normalizes text, strips markup, deduplicates headlines, and writes structured records to `data/cleaned/`.
3. **Shared State (`src/state/`)**
   - `whiteboard.py`: Holds the live market risk posture (`GREEN`, `YELLOW`, `RED`) shared across models.
4. **Models (`src/models/`)**
   - **Model 3 — Silent Guardian (`guardian.py`)**: Evaluates global news to set the macro risk posture on the whiteboard.
   - **Model 1 — Company News Encoder (`company_reader.py`)**: Encodes company-specific news into trading signals.
   - **Model 2 — Live Price Reaction (`live_trader.py`)**: Combines real-time price action with Model 1 signals while gating decisions on the Model 3 whiteboard posture.

## Project Structure

```text
stock-sentinel/
├── config/
│   ├── __init__.py
│   └── settings.py          # App config, feed URLs, polling intervals
├── data/
│   ├── raw/                 # Raw fetched headlines/data (gitignored)
│   └── cleaned/             # Cleaned output ready for models (gitignored)
├── src/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   └── global_news.py   # Placeholder for RSS/Yahoo News fetcher (Model 3)
│   ├── cleaning/
│   │   ├── __init__.py
│   │   └── text_cleaner.py  # Placeholder for deduplication & text cleaning
│   ├── state/
│   │   ├── __init__.py
│   │   └── whiteboard.py    # Placeholder for shared state (GREEN/YELLOW/RED status)
│   └── models/
│       ├── __init__.py
│       ├── guardian.py      # Placeholder for Model 3 (Silent Guardian)
│       ├── company_reader.py# Placeholder for Model 1 (Company News Encoder)
│       └── live_trader.py   # Placeholder for Model 2 (Live Price Reaction)
├── tests/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate the virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install base dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Copy environment template and configure values:

   ```powershell
   Copy-Item .env.example .env
   ```
