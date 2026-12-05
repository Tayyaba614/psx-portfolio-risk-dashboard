

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def optimize_risk_parity(covariance_matrix):
    """Calculate long-only risk parity portfolio weights."""
    if isinstance(covariance_matrix, pd.DataFrame):
        assets = list(covariance_matrix.index)
        covariance = covariance_matrix.to_numpy(dtype=float)
    else:
        covariance = np.asarray(
            covariance_matrix, dtype=float
        )
        assets = list(range(covariance.shape[0]))

    if covariance.ndim != 2:
        raise ValueError("Covariance matrix must be two-dimensional.")

    if covariance.shape[0] != covariance.shape[1]:
        raise ValueError("Covariance matrix must be square.")

    if not np.isfinite(covariance).all():
        raise ValueError("Invalid covariance matrix.")

    if not np.allclose(covariance, covariance.T):
        raise ValueError("Covariance matrix must be symmetric.")

    if np.any(np.diag(covariance) <= 0):
        raise ValueError("Asset variances must be positive.")

    n_assets = covariance.shape[0]
    target = np.repeat(1 / n_assets, n_assets)

    def risk_contribution(weights):
        portfolio_vol = np.sqrt(
            weights @ covariance @ weights
        )

        if portfolio_vol <= 0:
            return np.zeros(n_assets)

        marginal_risk = covariance @ weights

        return weights * marginal_risk / portfolio_vol

    def objective(weights):
        contributions = risk_contribution(weights)
        total = contributions.sum()

        if total <= 0:
            return 1e10

        percentages = contributions / total

        return np.sum((percentages - target) ** 2)

    result = minimize(
        objective,
        np.repeat(1 / n_assets, n_assets),
        method="SLSQP",
        bounds=[(0.000001, 1)] * n_assets,
        constraints=[{
            "type": "eq",
            "fun": lambda weights: weights.sum() - 1
        }],
        options={"maxiter": 1000, "ftol": 1e-12}
    )

    if not result.success:
        raise RuntimeError(
            f"Risk parity optimization failed: {result.message}"
        )

    weights = np.maximum(result.x, 0)
    weights = weights / weights.sum()

    contributions = risk_contribution(weights)
    total_risk = contributions.sum()

    risk_percentages = (
        contributions / total_risk
        if total_risk > 0
        else np.zeros(n_assets)
    )

    return {
        "weights": pd.Series(weights, index=assets),
        "risk_contributions": pd.Series(
            contributions, index=assets
        ),
        "risk_percentages": pd.Series(
            risk_percentages, index=assets
        ),
        "portfolio_volatility": float(
            np.sqrt(weights @ covariance @ weights)
        )
    }
