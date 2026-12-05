

import numpy as np
import pandas as pd
from arch import arch_model


def fit_garch_model(returns, p=1, q=1, scale_factor=100.0):
    """Fit a GARCH(p, q) model to return series."""
    s = pd.Series(returns).dropna().astype(float) * scale_factor
    if len(s) < 50:
        raise ValueError("At least 50 return observations are required for GARCH.")
    model = arch_model(s, vol="Garch", p=p, q=q, dist="normal")
    fitted = model.fit(disp="off")
    return {"fitted": fitted, "scale_factor": scale_factor}


def forecast_garch_volatility(garch_result, horizon=21, trading_days=252):
    """Forecast annualized volatility over a given horizon in trading days."""
    fitted = garch_result["fitted"]
    scale = garch_result.get("scale_factor", 100.0)
    fcast = fitted.forecast(horizon=horizon)
    var_forecast = fcast.variance.iloc[-1].to_numpy(dtype=float) / (scale ** 2)
    daily_vol = np.sqrt(np.maximum(var_forecast, 0.0))
    annualized_vol = daily_vol * np.sqrt(trading_days)
    return {
        "daily_volatility": daily_vol,
        "annualized_volatility": annualized_vol,
        "mean_annualized_volatility": float(np.mean(annualized_vol)),
    }