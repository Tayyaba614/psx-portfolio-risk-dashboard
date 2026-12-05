
import numpy as np
import pandas as pd

from risk.var import historical_var, parametric_var
from risk.expected_shortfall import historical_expected_shortfall
from risk.stress_testing import run_stress_test
from mathematics.brownian_motion import (
    simulate_brownian_motion,
    simulate_geometric_brownian_motion
)
from mathematics.covariance import calculate_correlation


def test_historical_var():
    returns = np.array([-0.10, -0.05, 0.01, 0.02, 0.03])

    result = historical_var(
        returns,
        confidence_level=0.80,
        portfolio_value=10000
    )

    assert result >= 0


def test_parametric_var():
    returns = np.random.default_rng(42).normal(
        0.001, 0.02, 500
    )

    result = parametric_var(
        returns,
        confidence_level=0.95,
        portfolio_value=10000
    )

    assert result >= 0


def test_expected_shortfall():
    returns = np.array([
        -0.10, -0.08, -0.05, -0.02,
        0.01, 0.02, 0.03, 0.04
    ])

    result = historical_expected_shortfall(
        returns,
        confidence_level=0.75,
        portfolio_value=10000
    )

    assert result >= 0


def test_stress_testing():
    result = run_stress_test(100000)

    assert len(result) == 5
    assert "stressed_value" in result.columns


def test_brownian_motion():
    paths = simulate_brownian_motion(
        steps=100,
        simulations=20
    )

    assert paths.shape == (101, 20)
    assert np.all(paths[0] == 0)


def test_geometric_brownian_motion():
    paths = simulate_geometric_brownian_motion(
        initial_price=100,
        drift=0.10,
        volatility=0.20,
        steps=100,
        simulations=20
    )

    assert paths.shape == (101, 20)
    assert np.all(paths > 0)


def test_correlation():
    data = pd.DataFrame({
        "A": [0.01, 0.02, 0.03, 0.04],
        "B": [0.02, 0.04, 0.06, 0.08]
    })

    result = calculate_correlation(data)

    assert result.loc["A", "B"] > 0.99
