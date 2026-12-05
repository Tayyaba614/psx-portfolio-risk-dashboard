
import numpy as np
import pandas as pd


DEFAULT_SCENARIOS = {
    "Mild Correction": -0.05,
    "Market Decline": -0.10,
    "Severe Crash": -0.20,
    "Extreme Crash": -0.30,
    "Bull Market": 0.10
}


def apply_market_stress(portfolio_value, shock):
    """Apply a percentage market shock to portfolio value."""
    if portfolio_value < 0:
        raise ValueError("Portfolio value cannot be negative.")

    if shock < -1:
        raise ValueError("Shock cannot be below -100%.")

    stressed_value = portfolio_value * (1 + shock)

    return {
        "initial_value": float(portfolio_value),
        "shock": float(shock),
        "stressed_value": float(stressed_value),
        "profit_loss": float(stressed_value - portfolio_value)
    }


def run_stress_test(portfolio_value, scenarios=None):
    """Run multiple market stress scenarios."""
    scenarios = scenarios or DEFAULT_SCENARIOS

    results = []

    for scenario_name, shock in scenarios.items():
        result = apply_market_stress(portfolio_value, shock)

        results.append({
            "Scenario": scenario_name,
            "Market_Shock": shock,
            "Portfolio_Value": result["stressed_value"],
            "Profit_Loss": result["profit_loss"]
        })

    return pd.DataFrame(results)


def apply_stock_level_stress(
    holdings,
    stock_shocks,
    portfolio_value=None
):
    """
    Calculate portfolio stress using individual stock shocks.

    holdings: dictionary or Series containing stock weights.
    stock_shocks: dictionary containing percentage shocks.
    """
    weights = pd.Series(holdings, dtype=float)

    if weights.empty:
        raise ValueError("Holdings cannot be empty.")

    if not np.isfinite(weights).all():
        raise ValueError("Invalid portfolio weights.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Portfolio weights must sum to 1.")

    shocks = pd.Series(stock_shocks, dtype=float)

    if not np.isfinite(shocks).all():
        raise ValueError("Invalid stock shocks.")

    if (shocks < -1).any():
        raise ValueError("A stock shock cannot be below -100%.")

    aligned_shocks = shocks.reindex(weights.index)

    if aligned_shocks.isna().any():
        raise ValueError("Missing stress shock for a portfolio stock.")

    portfolio_return = float(
        np.sum(weights.to_numpy() * aligned_shocks.to_numpy())
    )

    result = {
        "portfolio_return": portfolio_return,
        "portfolio_loss_percentage": -portfolio_return * 100
    }

    if portfolio_value is not None:
        result["profit_loss"] = portfolio_value * portfolio_return
        result["stressed_value"] = (
            portfolio_value * (1 + portfolio_return)
        )

    return result


