
import numpy as np
import pandas as pd


def backtest_var(
    returns,
    confidence_level=0.95,
    rolling_window=252
):
    """
    Rolling historical VaR backtesting.

    VaR for each day is estimated using only previous observations.
    """
    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1.")

    returns = pd.Series(returns).astype(float).dropna()

    if len(returns) <= rolling_window:
        raise ValueError(
            "Not enough observations for the selected rolling window."
        )

    if rolling_window < 30:
        raise ValueError("Rolling window must be at least 30 days.")

    historical_var_values = []
    actual_losses = []
    dates = []

    for i in range(rolling_window, len(returns)):
        previous_returns = returns.iloc[
            i - rolling_window:i
        ]

        var_value = -np.quantile(
            previous_returns,
            1 - confidence_level
        )

        actual_loss = -returns.iloc[i]

        historical_var_values.append(max(0, var_value))
        actual_losses.append(actual_loss)
        dates.append(returns.index[i])

    results = pd.DataFrame({
        "VaR": historical_var_values,
        "Actual_Loss": actual_losses
    }, index=dates)

    results["Exception"] = (
        results["Actual_Loss"] > results["VaR"]
    )

    exception_count = int(results["Exception"].sum())
    total_observations = len(results)

    exception_rate = exception_count / total_observations
    expected_exception_rate = 1 - confidence_level

    return {
        "results": results,
        "exception_count": exception_count,
        "total_observations": total_observations,
        "exception_rate": float(exception_rate),
        "expected_exception_rate": float(
            expected_exception_rate
        ),
        "confidence_level": confidence_level
    }


