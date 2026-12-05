
import numpy as np
import pandas as pd

from config import MINIMUM_DATA_POINTS


def validate_stock_data(data, symbol=None):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Stock data must be a pandas DataFrame.")

    if data.empty:
        raise ValueError(f"No data available for {symbol or 'stock'}.")

    data = data.copy()

    required_columns = ["Date", "Close"]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(f"Missing required column: {column}")

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Close"] = pd.to_numeric(data["Close"], errors="coerce")

    data = data.dropna(subset=["Date", "Close"])

    data = data[
        np.isfinite(data["Close"]) &
        (data["Close"] > 0)
    ]

    data = data.sort_values("Date")
    data = data.drop_duplicates(subset=["Date"], keep="last")

    if len(data) < MINIMUM_DATA_POINTS:
        raise ValueError(
            f"Insufficient historical data for {symbol or 'stock'}. "
            f"Found {len(data)} rows; at least "
            f"{MINIMUM_DATA_POINTS} are required."
        )

    return data.reset_index(drop=True)

