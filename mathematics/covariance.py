
import numpy as np
import pandas as pd


def calculate_covariance_matrix(returns, trading_days=1):
    """Calculate covariance matrix (daily by default; pass trading_days=252 for annualized)."""
    df = pd.DataFrame(returns).dropna()
    return df.cov() * trading_days


def calculate_correlation_matrix(returns):
    """Calculate correlation matrix from returns."""
    df = pd.DataFrame(returns).dropna()
    return df.corr()


def calculate_portfolio_volatility(weights, covariance_matrix, trading_days=1):
    """Calculate portfolio volatility from weights and covariance matrix."""
    w = np.asarray(weights, dtype=float).ravel()
    cov = np.asarray(covariance_matrix, dtype=float)
    var = float(w.T @ cov @ w) * trading_days
    return float(np.sqrt(max(var, 0.0)))