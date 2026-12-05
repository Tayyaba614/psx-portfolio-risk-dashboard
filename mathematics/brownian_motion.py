


import numpy as np


def simulate_brownian_motion(
    n_paths=1000,
    n_steps=252,
    dt=1.0 / 252.0,
    drift=0.0,
    volatility=0.2,
    random_seed=42,
):
    """Simulate standard or drifted Brownian motion paths."""
    rng = np.random.default_rng(random_seed)
    increments = rng.standard_normal((n_paths, n_steps))
    step_changes = drift * dt + volatility * np.sqrt(dt) * increments
    paths = np.zeros((n_paths, n_steps + 1), dtype=float)
    paths[:, 1:] = np.cumsum(step_changes, axis=1)
    return paths