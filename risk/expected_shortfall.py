

import numpy as np


def historical_expected_shortfall(
    returns,
    confidence_level=0.95,
    portfolio_value=1
):
    """Calculate Historical Expected Shortfall."""
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    returns = np.asarray(returns, dtype=float)
    returns = returns[np.isfinite(returns)]

    if len(returns) == 0:
        raise ValueError("No valid returns available.")

    losses = -returns * portfolio_value
    threshold = np.quantile(losses, confidence_level)

    tail_losses = losses[losses >= threshold]

    if len(tail_losses) == 0:
        return 0.0

    return float(max(0, np.mean(tail_losses)))


def monte_carlo_expected_shortfall(
    simulated_values,
    confidence_level=0.95,
    initial_value=None
):
    """Calculate Monte Carlo Expected Shortfall."""
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    if initial_value is None:
        raise ValueError("Provide the initial portfolio value.")

    values = np.asarray(simulated_values, dtype=float).ravel()
    values = values[np.isfinite(values)]

    if len(values) == 0:
        raise ValueError("No valid simulated values available.")

    losses = initial_value - values
    threshold = np.quantile(losses, confidence_level)

    tail_losses = losses[losses >= threshold]

    if len(tail_losses) == 0:
        return 0.0

    return float(max(0, np.mean(tail_losses)))

