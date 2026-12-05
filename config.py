

from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DATABASE_DIR = BASE_DIR / "database"
ASSETS_DIR = BASE_DIR / "assets"
EXPORT_DIR = BASE_DIR / "exports"

for folder in [DATA_DIR, DATABASE_DIR, ASSETS_DIR, EXPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

DB_PATH = DATABASE_DIR / "portfolio_risk.db"


# --------------------------------------------------
# APPLICATION SETTINGS
# --------------------------------------------------

APP_TITLE = "Portfolio Risk Management & VaR Simulator"
APP_ICON = "📊"

MARKET_NAME = "Pakistan Stock Exchange"
MARKET_TIMEZONE = "Asia/Karachi"
CURRENCY = "PKR"


# --------------------------------------------------
# HISTORICAL DATA SETTINGS
# --------------------------------------------------

DEFAULT_DATA_YEARS = 5
MINIMUM_DATA_POINTS = 60

DATA_SOURCE = "PSX Historical Market Data"


# --------------------------------------------------
# PSX COMPANIES AND SECTORS
# --------------------------------------------------

SECTORS = {
    "Commercial Banks": [
        "UBL",
        "MEBL",
        "HBL"
    ],

    "Oil & Gas": [
        "OGDC",
        "PPL",
        "MARI"
    ],

    "Fertilizer": [
        "FFC"
    ],

    "Cement": [
        "LUCK"
    ],

    "Power": [
        "HUBC"
    ],

    "Technology": [
        "SYS"
    ]
}

ALL_STOCKS = [
    stock
    for stocks in SECTORS.values()
    for stock in stocks
]


# --------------------------------------------------
# RISK SETTINGS
# --------------------------------------------------

DEFAULT_CONFIDENCE_LEVELS = [0.95, 0.99]

VAR_CONFIDENCE_LEVELS = [0.95, 0.99]

DEFAULT_SIMULATIONS = 10000

DEFAULT_TRADING_DAYS = 252

DEFAULT_RISK_FREE_RATE = 0.12

MONTE_CARLO_HORIZONS = [1, 5, 21]

RANDOM_SEED = 42


# --------------------------------------------------
# MODEL SETTINGS
# --------------------------------------------------

DEFAULT_INITIAL_INVESTMENT = 100000

DEFAULT_VOLATILITY_WINDOW = 252

SUPPORTED_OPTIMIZATION_METHODS = [
    "max_sharpe",
    "min_variance",
    "risk_parity"
]
