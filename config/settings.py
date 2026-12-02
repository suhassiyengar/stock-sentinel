"""Application configuration, feed URLs, and polling intervals."""

GLOBAL_NEWS_FEEDS: dict[str, str] = {
    "google_business": "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-US&gl=US&ceid=US:en",
    "cnbc_world": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100727362",
    "bbc_world": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "et_markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
}

POLL_INTERVAL_SECONDS = 30
REQUEST_TIMEOUT_SECONDS = 10
RAW_DATA_DIR = "data/raw"
CLEANED_DATA_DIR = "data/cleaned"
MAX_NEWS_AGE_MINUTES = 30
DEDUP_SIMILARITY_THRESHOLD = 0.75

NOISE_TITLE_PATTERNS: tuple[str, ...] = (
    "share price highlights",
    "share price live updates",
    "stock price history",
    "share price today",
)

NOISE_URL_PATTERNS: tuple[str, ...] = (
    "/stock-liveblog/",
)

GUARDIAN_CANDIDATE_LABELS: list[str] = [
    "geopolitical crisis or war",
    "central bank or macroeconomic shock",
    "major market crash",
    "routine news",
]
BENCHMARK_OUTPUT_PATH = "data/cleaned/guardian_benchmark.csv"

GUARDIAN_MODEL_NAME = "facebook/bart-large-mnli"
GUARDIAN_THREAT_LABELS: list[str] = [
    "breaking military attack, war escalation, or sudden nationwide lockdown",
    "emergency central bank intervention, banking crisis, or sovereign debt default",
    "sudden stock market crash or exchange trading halt",
    "major inflation shock, sudden tariff escalation, credit rating downgrade, or oil supply shock",
]
GUARDIAN_SAFE_LABELS: list[str] = [
    "routine financial market commentary, preview, or price wrap",
    "stock picking listicle, buying opportunity, or analyst opinion piece",
    "political interview, election, or general world news",
]
GUARDIAN_YELLOW_THRESHOLD = 0.42
GUARDIAN_RED_THRESHOLD = 0.80
GUARDIAN_EVAL_OUTPUT_PATH = "data/cleaned/guardian_v1_eval.csv"
GUARDIAN_CHARTS_DIR = "data/cleaned/charts"

WHITEBOARD_PATH = "data/whiteboard.json"
GUARDIAN_POLL_INTERVAL_SECONDS = 15
GUARDIAN_COOLDOWN_MINUTES = 15

SURVEYOR_WATCHLIST: dict[str, dict[str, str]] = {
    "WIPRO.NS": {"name": "Wipro", "sector": "IT"},
    "KOTAKBANK.NS": {"name": "Kotak Mahindra Bank", "sector": "Banking"},
    "KALYANKJIL.NS": {"name": "Kalyan Jewellers", "sector": "Consumer Retail"},
    "RELIANCE.NS": {"name": "Reliance Industries", "sector": "Energy"},
    "SUNPHARMA.NS": {"name": "Sun Pharma", "sector": "Healthcare"},
    "MARUTI.NS": {"name": "Maruti Suzuki India", "sector": "Automobile"},
    "ITC.NS": {"name": "ITC", "sector": "Consumer Staples"},
    "LT.NS": {"name": "Larsen & Toubro", "sector": "Industrials"},
    "HAL.NS": {"name": "Hindustan Aeronautics", "sector": "Aerospace & Defense"},
    "BAJFINANCE.NS": {"name": "Bajaj Finance", "sector": "Financial Services"},
    "HDFCBANK.NS": {"name": "HDFC Bank", "sector": "Banking"},
    "LICI.NS": {"name": "LIC India", "sector": "Insurance"},
    "FEDERALBNK.NS": {"name": "Federal Bank", "sector": "Banking"},
}
COMPANY_DATA_DIR = "data/raw/companies"

SVM_ROLLING_WINDOW = 126
BULLISH_THRESHOLD = 0.58
BEARISH_THRESHOLD = 0.42
REBALANCE_DRIFT_BAND = 0.05
MIN_REBALANCE_TURNOVER = 0.08
REBALANCE_INTERVAL_DAYS = 5
MAX_SECTOR_WEIGHT = 0.35
BULL_CORE_ALLOCATION = 0.75
NEUTRAL_SATELLITE_ALLOCATION = 0.25
NEUTRAL_MIN_FUND_SCORE = 60.0
NEUTRAL_MIN_COMPOSITE_SCORE = 55.0

# TODO: Load environment variable overrides from .env using python-dotenv.
