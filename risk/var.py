import numpy as np
from scipy.stats import norm


def _validate_confidence(confidence_level):
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")


def historical_var(returns, confidence_level=0.95, portfolio_value=1):
    """Historical Value at Risk."""
    _validate_confidence(confidence_level)

    returns = np.asarray(returns, dtype=float)
    returns = returns[np.isfinite(returns)]

    if len(returns) == 0:
        raise ValueError("No valid returns available.")

    if portfolio_value < 0:
        raise ValueError("Portfolio value cannot be negative.")

    return float(
        max(0, -np.quantile(returns, 1 - confidence_level) * portfolio_value)
    )


def parametric_var(
    returns,
    confidence_level=0.95,
    portfolio_value=1
):
    """Parametric VaR using the normal distribution."""
    _validate_confidence(confidence_level)

    returns = np.asarray(returns, dtype=float)
    returns = returns[np.isfinite(returns)]

    if len(returns) < 2:
        raise ValueError("At least two valid returns are required.")

    if portfolio_value < 0:
        raise ValueError("Portfolio value cannot be negative.")

    mean_return = np.mean(returns)
    volatility = np.std(returns, ddof=1)
    z_score = norm.ppf(confidence_level)

    estimated_loss = (
        z_score * volatility - mean_return
    ) * portfolio_value

    return float(max(0, estimated_loss))


def monte_carlo_var(
    simulated_values,
    confidence_level=0.95,
    initial_value=None
):
    """Monte Carlo VaR based on simulated terminal portfolio values."""
    _validate_confidence(confidence_level)

    values = np.asarray(simulated_values, dtype=float).ravel()
    values = values[np.isfinite(values)]

    if len(values) == 0:
        raise ValueError("No valid simulated values available.")

    if initial_value is None:
        raise ValueError("Provide the initial portfolio value.")

    if initial_value < 0:
        raise ValueError("Initial value cannot be negative.")

    losses = initial_value - values
    return float(max(0, np.quantile(losses, confidence_level)))

