
import numpy as np


def simulate_gbm_portfolio_values(
    initial_prices,
    shares,
    mean_returns,
    volatilities,
    correlation_matrix=None,
    simulations=5000,
    horizon_days=21,
    dt=1.0 / 252.0,
    random_seed=42,
):
    """Simulate terminal portfolio values using correlated GBM."""
    initial_prices = np.asarray(initial_prices, dtype=float).ravel()
    shares = np.asarray(shares, dtype=float).ravel()
    mean_returns = np.asarray(mean_returns, dtype=float).ravel()
    volatilities = np.asarray(volatilities, dtype=float).ravel()

    n_assets = len(initial_prices)
    if n_assets == 0:
        raise ValueError("At least one asset is required.")

    if not (
        len(shares) == n_assets
        and len(mean_returns) == n_assets
        and len(volatilities) == n_assets
    ):
        raise ValueError("Input arrays must have matching asset counts.")

    if simulations < 1 or horizon_days < 1:
        raise ValueError("Simulations and horizon_days must be positive.")

    rng = np.random.default_rng(random_seed)
    z = rng.standard_normal((simulations, horizon_days, n_assets))

    if correlation_matrix is not None:
        corr = np.asarray(correlation_matrix, dtype=float)
        if corr.shape != (n_assets, n_assets):
            raise ValueError("Correlation matrix dimensions do not match.")
        chol = np.linalg.cholesky(corr)
        correlated_z = np.einsum("shk,jk->shj", z, chol)
    else:
        correlated_z = z

    drift = (mean_returns - 0.5 * (volatilities ** 2)) * dt
    diffusion = volatilities * np.sqrt(dt) * correlated_z
    log_returns = drift[None, None, :] + diffusion
    cumulative_log_returns = np.sum(log_returns, axis=1)

    final_prices = (
        initial_prices[None, :]
        * np.exp(cumulative_log_returns)
    )

    return final_prices @ shares


def simulate_portfolio_values(
    initial_value,
    mean_returns,
    covariance_matrix,
    weights,
    simulations=5000,
    horizon_days=21,
    random_seed=42,
):
    """Simulate terminal portfolio values from daily mean returns and covariance."""
    weights = np.asarray(weights, dtype=float).ravel()
    mean_returns = np.asarray(mean_returns, dtype=float).ravel()
    cov = np.asarray(covariance_matrix, dtype=float)

    n_assets = len(weights)
    if n_assets == 0:
        raise ValueError("At least one asset is required.")

    weights = weights / np.sum(weights)
    volatilities = np.sqrt(np.maximum(np.diag(cov), 0.0))

    std_devs = np.outer(volatilities, volatilities)
    corr = np.where(std_devs > 0, cov / np.where(std_devs > 0, std_devs, 1.0), 0.0)
    np.fill_diagonal(corr, 1.0)
    corr = 0.5 * (corr + corr.T)

    # Ensure positive semi-definite correlation matrix
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-8)
    corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d_inv = 1.0 / np.sqrt(np.diag(corr))
    corr = corr * np.outer(d_inv, d_inv)
    np.fill_diagonal(corr, 1.0)

    # Map initial portfolio value across assets using weights
    initial_prices = initial_value * weights
    shares = np.ones(n_assets, dtype=float)

    return simulate_gbm_portfolio_values(
        initial_prices=initial_prices,
        shares=shares,
        mean_returns=mean_returns,
        volatilities=volatilities,
        correlation_matrix=corr,
        simulations=simulations,
        horizon_days=horizon_days,
        random_seed=random_seed,
    )