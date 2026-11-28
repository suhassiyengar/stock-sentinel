"""Application configuration, feed URLs, and polling intervals."""

GLOBAL_NEWS_FEEDS: dict[str, str] = {
    "yahoo_finance": "https://finance.yahoo.com/news/rssindex",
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

# TODO: Load environment variable overrides from .env using python-dotenv.
# TODO: Define whiteboard state constants and risk thresholds (GREEN, YELLOW, RED).
