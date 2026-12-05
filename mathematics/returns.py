import numpy as np
import pandas as pd


def calculate_daily_returns(prices):
    """Calculate percentage daily returns from a price DataFrame or Series."""
    if isinstance(prices, (pd.DataFrame, pd.Series)):
        return prices.pct_change()
    arr = np.asarray(prices, dtype=float)
    return np.diff(arr, axis=0) / arr[:-1]


def calculate_log_returns(prices):
    """Calculate daily logarithmic returns."""
    if isinstance(prices, (pd.DataFrame, pd.Series)):
        return np.log(prices / prices.shift(1))
    arr = np.asarray(prices, dtype=float)
    return np.log(arr[1:] / arr[:-1])


def calculate_cumulative_returns(returns):
    """Calculate cumulative compounded returns from daily returns."""
    if isinstance(returns, (pd.DataFrame, pd.Series)):
        clean = returns.fillna(0.0)
        return (1.0 + clean).cumprod() - 1.0
    arr = np.nan_to_num(np.asarray(returns, dtype=float), nan=0.0)
    return np.cumprod(1.0 + arr, axis=0) - 1.0


def calculate_annualized_return(returns, trading_days=252):
    """Calculate annualized compounded return."""
    s = pd.Series(returns).dropna().astype(float)
    if s.empty:
        return 0.0
    compounded = float(np.prod(1.0 + s.to_numpy()))
    n_periods = len(s)
    if compounded <= 0 or n_periods == 0:
        return 0.0
    return float((compounded ** (trading_days / n_periods)) - 1.0)


def calculate_annualized_volatility(returns, trading_days=252):
    """Calculate annualized volatility from daily returns."""
    s = pd.Series(returns).dropna().astype(float)
    if len(s) < 2:
        return 0.0
    return float(s.std(ddof=1) * np.sqrt(trading_days))


def calculate_maximum_drawdown(returns):
    """Calculate maximum peak-to-trough drawdown from daily returns."""
    s = pd.Series(returns).dropna().astype(float)
    if s.empty:
        return 0.0
    wealth = (1.0 + s).cumprod()
    running_max = wealth.cummax()
    drawdown = (wealth - running_max) / running_max
    return float(drawdown.min())