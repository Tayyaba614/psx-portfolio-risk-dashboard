
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def portfolio_return(weights, mean_returns, trading_days=252):
    """Calculate annualized expected portfolio return."""
    return float(
        np.dot(weights, mean_returns) * trading_days
    )


def portfolio_volatility(
    weights,
    covariance_matrix,
    trading_days=252
):
    """Calculate annualized portfolio volatility."""
    variance = np.dot(
        weights.T,
        np.dot(covariance_matrix, weights)
    )

    return float(np.sqrt(max(variance, 0) * trading_days))


def portfolio_sharpe_ratio(
    weights,
    mean_returns,
    covariance_matrix,
    risk_free_rate=0.12,
    trading_days=252
):
    """Calculate annualized Sharpe ratio."""
    annual_return = portfolio_return(
        weights, mean_returns, trading_days
    )

    annual_volatility = portfolio_volatility(
        weights, covariance_matrix, trading_days
    )

    if annual_volatility <= 0:
        return -1e10

    return (
        annual_return - risk_free_rate
    ) / annual_volatility


def optimize_portfolio(
    mean_returns,
    covariance_matrix,
    method="max_sharpe",
    risk_free_rate=0.12
):
    """Optimize portfolio weights."""
    if isinstance(mean_returns, pd.Series):
        assets = list(mean_returns.index)
        mean_values = mean_returns.to_numpy(dtype=float)
    else:
        mean_values = np.asarray(mean_returns, dtype=float)
        assets = list(range(len(mean_values)))

    if isinstance(covariance_matrix, pd.DataFrame):
        covariance_values = covariance_matrix.to_numpy(dtype=float)
    else:
        covariance_values = np.asarray(
            covariance_matrix, dtype=float
        )

    n_assets = len(mean_values)

    if n_assets == 0:
        raise ValueError("No assets provided.")

    if covariance_values.shape != (n_assets, n_assets):
        raise ValueError("Covariance matrix dimensions do not match.")

    if not np.isfinite(mean_values).all():
        raise ValueError("Invalid mean returns.")

    if not np.isfinite(covariance_values).all():
        raise ValueError("Invalid covariance matrix.")

    if not np.allclose(covariance_values, covariance_values.T):
        raise ValueError("Covariance matrix must be symmetric.")

    if method not in ["max_sharpe", "min_variance"]:
        raise ValueError(
            "Method must be max_sharpe or min_variance."
        )

    initial_weights = np.repeat(1 / n_assets, n_assets)

    bounds = tuple((0, 1) for _ in range(n_assets))

    constraints = [{
        "type": "eq",
        "fun": lambda weights: np.sum(weights) - 1
    }]

    if method == "max_sharpe":
        objective = lambda weights: -portfolio_sharpe_ratio(
            weights,
            mean_values,
            covariance_values,
            risk_free_rate
        )
    else:
        objective = lambda weights: (
            portfolio_volatility(
                weights, covariance_values
            ) ** 2
        )

    result = minimize(
        objective,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-10}
    )

    if not result.success:
        raise RuntimeError(
            f"Optimization failed: {result.message}"
        )

    weights = np.maximum(result.x, 0)
    weights = weights / weights.sum()

    annual_return = portfolio_return(
        weights, mean_values
    )

    annual_volatility = portfolio_volatility(
        weights, covariance_values
    )

    sharpe = portfolio_sharpe_ratio(
        weights,
        mean_values,
        covariance_values,
        risk_free_rate
    )

    return {
        "weights": pd.Series(weights, index=assets),
        "expected_return": annual_return,
        "volatility": annual_volatility,
        "sharpe_ratio": sharpe,
        "method": method
    }


def generate_efficient_frontier(
    mean_returns,
    covariance_matrix,
    points=50,
    risk_free_rate=0.12
):
    """Generate random long-only portfolios for an efficient frontier."""
    mean_values = np.asarray(mean_returns, dtype=float)
    covariance_values = np.asarray(
        covariance_matrix, dtype=float
    )

    if points < 2:
        raise ValueError("At least two frontier points are required.")

    n_assets = len(mean_values)
    rng = np.random.default_rng(42)

    weights = rng.dirichlet(
        np.ones(n_assets), size=points
    )

    results = []

    for weight in weights:
        results.append({
            "Return": portfolio_return(weight, mean_values),
            "Volatility": portfolio_volatility(
                weight, covariance_values
            ),
            "Sharpe_Ratio": portfolio_sharpe_ratio(
                weight,
                mean_values,
                covariance_values,
                risk_free_rate
            )
        })

    return pd.DataFrame(results)
