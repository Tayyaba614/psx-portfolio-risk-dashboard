

import numpy as np
import pandas as pd


def analyze_sensitivity(
    portfolio_value,
    portfolio_volatility,
    volatility_changes=None,
    confidence_level=0.95
):
    """Analyze how volatility changes affect Parametric VaR."""
    from scipy.stats import norm

    if portfolio_value < 0:
        raise ValueError("Portfolio value cannot be negative.")

    if portfolio_volatility < 0:
        raise ValueError("Volatility cannot be negative.")

    if not 0 < confidence_level < 1:
        raise ValueError("Invalid confidence level.")

    if volatility_changes is None:
        volatility_changes = [-0.30, -0.20, -0.10, 0, 0.10, 0.20, 0.30]

    z_score = norm.ppf(confidence_level)
    results = []

    for change in volatility_changes:
        adjusted_volatility = portfolio_volatility * (1 + change)

        if adjusted_volatility < 0:
            raise ValueError("Adjusted volatility cannot be negative.")

        var_amount = (
            portfolio_value * z_score * adjusted_volatility
        )

        results.append({
            "Volatility_Change": change,
            "Adjusted_Volatility": adjusted_volatility,
            "Estimated_VaR": var_amount
        })

    return pd.DataFrame(results)
