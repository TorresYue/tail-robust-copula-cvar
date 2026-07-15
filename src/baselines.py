from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


def cap_and_renormalize(weights: np.ndarray, cap: float = 0.35, tol: float = 1e-12) -> np.ndarray:
    """Project positive weights onto the simplex with an upper cap."""
    weights = np.asarray(weights, dtype=float)
    weights = np.maximum(weights, 0.0)
    if weights.sum() <= tol:
        weights = np.ones_like(weights) / len(weights)
    else:
        weights = weights / weights.sum()

    capped = np.minimum(weights, cap)
    for _ in range(100):
        residual = 1.0 - capped.sum()
        if abs(residual) < 1e-10:
            break
        free = capped < cap - 1e-12
        if not np.any(free):
            break
        capped[free] += residual * capped[free] / capped[free].sum()
        capped = np.minimum(np.maximum(capped, 0.0), cap)
    return capped / capped.sum()


def equal_weight(n_assets: int) -> np.ndarray:
    return np.ones(n_assets) / n_assets


def inverse_volatility(train_returns: pd.DataFrame, cap: float = 0.35) -> np.ndarray:
    vol = train_returns.std().replace(0.0, np.nan)
    raw = (1.0 / vol).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    return cap_and_renormalize(raw, cap=cap)


def minimum_variance_lw(train_returns: pd.DataFrame, cap: float = 0.35) -> np.ndarray:
    n_assets = train_returns.shape[1]
    cov = LedoitWolf().fit(train_returns.to_numpy()).covariance_

    def objective(w: np.ndarray) -> float:
        return float(w @ cov @ w)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, cap)] * n_assets
    result = minimize(
        objective,
        equal_weight(n_assets),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-12, "disp": False},
    )
    if not result.success:
        return equal_weight(n_assets)
    return cap_and_renormalize(result.x, cap=cap)
