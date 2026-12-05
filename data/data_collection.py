
import time
import numpy as np
import pandas as pd
import streamlit as st

from datetime import date, timedelta
from pathlib import Path

from config import (
    DATA_DIR,
    ALL_STOCKS,
    DEFAULT_DATA_YEARS,
    MINIMUM_DATA_POINTS
)

from data.data_validation import validate_stock_data


# --------------------------------------------------
# DATE RANGE
# --------------------------------------------------

def get_date_range(years=DEFAULT_DATA_YEARS):
    end_date = date.today()
    start_date = end_date - timedelta(days=365 * years)

    return start_date, end_date


# --------------------------------------------------
# CSV FILE PATH
# --------------------------------------------------

def get_stock_file_path(symbol):
    symbol = symbol.upper().strip()
    return DATA_DIR / f"{symbol}_historical.csv"


# --------------------------------------------------
# NORMALIZE DATA
# --------------------------------------------------

def normalize_stock_data(data, symbol):
    if data is None or len(data) == 0:
        raise ValueError(f"No data received for {symbol}.")

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data = data.copy()

    data.columns = [
        str(column).strip().lower().replace(" ", "_")
        for column in data.columns
    ]

    # Identify date column
    date_candidates = [
        "date",
        "trading_date",
        "timestamp"
    ]

    date_column = next(
        (column for column in date_candidates if column in data.columns),
        None
    )

    if date_column is None:
        if isinstance(data.index, pd.DatetimeIndex):
            data = data.reset_index()
            data.rename(
                columns={data.columns[0]: "date"},
                inplace=True
            )
        else:
            raise ValueError("Date column not found in PSX data.")

    # Identify closing price
    close_candidates = [
        "close",
        "closing",
        "closing_price",
        "close_price"
    ]

    close_column = next(
        (column for column in close_candidates if column in data.columns),
        None
    )

    if close_column is None:
        raise ValueError("Closing price column not found.")

    data.rename(
        columns={
            date_column: "Date",
            close_column: "Close"
        },
        inplace=True
    )

    data["Date"] = pd.to_datetime(
        data["Date"], errors="coerce"
    )

    data["Close"] = pd.to_numeric(
        data["Close"], errors="coerce"
    )

    data = data.dropna(subset=["Date", "Close"])

    data = data[
        np.isfinite(data["Close"]) &
        (data["Close"] > 0)
    ]

    data = data.sort_values("Date")

    data = data.drop_duplicates(
        subset=["Date"],
        keep="last"
    )

    # Keep additional columns where available
    data["Symbol"] = symbol.upper()

    return data.reset_index(drop=True)


# --------------------------------------------------
# FETCH DATA FROM PSX SOURCE
# --------------------------------------------------

def fetch_stock_data(symbol, years=DEFAULT_DATA_YEARS):
    symbol = symbol.upper().strip()

    if symbol not in ALL_STOCKS:
        raise ValueError(f"{symbol} is not in the configured PSX stocks.")

    try:
        import psxdata
    except ImportError as error:
        raise ImportError(
            "psxdata is not installed. Run: "
            "python -m pip install psxdata"
        ) from error

    start_date, end_date = get_date_range(years)

    raw_data = psxdata.stocks(
        symbol,
        start=str(start_date),
        end=str(end_date)
    )

    data = normalize_stock_data(raw_data, symbol)

    data = data[
        (data["Date"].dt.date >= start_date) &
        (data["Date"].dt.date <= end_date)
    ]

    data = validate_stock_data(data, symbol)

    return data


# --------------------------------------------------
# SAVE CSV DATA
# --------------------------------------------------

def save_stock_data(symbol, data):
    symbol = symbol.upper().strip()

    clean_data = validate_stock_data(data, symbol)

    file_path = get_stock_file_path(symbol)

    clean_data.to_csv(
        file_path,
        index=False
    )

    return file_path


# --------------------------------------------------
# LOAD EXISTING CSV DATA
# --------------------------------------------------

def load_saved_stock_data(symbol):
    symbol = symbol.upper().strip()

    file_path = get_stock_file_path(symbol)

    if not file_path.exists():
        return None

    try:
        data = pd.read_csv(file_path)

        data = normalize_stock_data(data, symbol)

        data = validate_stock_data(data, symbol)

        return data

    except Exception as error:
        raise ValueError(
            f"Could not read saved data for {symbol}: {error}"
        ) from error


# --------------------------------------------------
# MAIN STOCK DATA FUNCTION
# --------------------------------------------------

@st.cache_data(ttl=3600, show_spinner=False)
def get_stock_data(symbol, refresh=False):
    symbol = symbol.upper().strip()

    if symbol not in ALL_STOCKS:
        raise ValueError(f"Unsupported PSX stock: {symbol}")

    # Use saved CSV first
    if not refresh:
        saved_data = load_saved_stock_data(symbol)

        if saved_data is not None:
            return saved_data

    # Fetch updated historical data
    try:
        new_data = fetch_stock_data(symbol)

        save_stock_data(symbol, new_data)

        return new_data

    except Exception as download_error:

        # Preserve and use previous saved data
        saved_data = load_saved_stock_data(symbol)

        if saved_data is not None:
            return saved_data

        raise RuntimeError(
            f"Unable to obtain data for {symbol}. "
            f"Source error: {download_error}"
        ) from download_error


# --------------------------------------------------
# MULTIPLE STOCK DATA
# --------------------------------------------------

def get_multiple_stock_data(symbols=None, period=None, refresh=False):
    if symbols is None:
        symbols = ALL_STOCKS

    stock_data = {}
    errors = {}

    for symbol in symbols:
        symbol = symbol.upper().strip()

        try:
            data = get_stock_data(
                symbol,
                refresh=refresh
            )

            stock_data[symbol] = data

        except Exception as error:
            errors[symbol] = str(error)

    return stock_data, errors


# --------------------------------------------------
# LOAD ALL SAVED PSX DATA
# --------------------------------------------------

def load_all_saved_stock_data():
    stock_data = {}
    errors = {}

    for symbol in ALL_STOCKS:
        try:
            data = load_saved_stock_data(symbol)

            if data is None:
                errors[symbol] = "CSV file not found."
            else:
                stock_data[symbol] = data

        except Exception as error:
            errors[symbol] = str(error)

    return stock_data, errors


# --------------------------------------------------
# CLEAR CACHE
# --------------------------------------------------

def clear_stock_data_cache():
    get_stock_data.clear()


