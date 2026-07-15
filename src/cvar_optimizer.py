from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import minimize

try:
    import cvxpy as cp
except ImportError:  # pragma: no cover - depends on local environment
    cp = None


def _equal_weight(n_assets: int) -> np.ndarray:
    return np.ones(n_assets) / n_assets


def solve_cvar(
    scenario_returns: np.ndarray,
    alpha: float = 0.95,
    lambda_l2: float = 1e-3,
    weight_cap: float | np.ndarray = 0.35,
    group_caps: list[tuple[list[int], float]] | None = None,
    turnover_cap: float | None = 0.30,
    previous_weights: np.ndarray | None = None,
    fixed_weights: dict[int, float] | None = None,
) -> tuple[np.ndarray, str]:
    """Minimize CVaR of portfolio losses. Uses cvxpy if installed, scipy otherwise."""
    scenario_returns = np.asarray(scenario_returns, dtype=float)
    scenario_returns = scenario_returns[np.isfinite(scenario_returns).all(axis=1)]
    n_scenarios, n_assets = scenario_returns.shape
    if n_scenarios == 0:
        return _equal_weight(n_assets), "empty-scenarios-equal-weight"

    if cp is not None:
        weights, status = _solve_cvar_cvxpy(
            scenario_returns,
            alpha,
            lambda_l2,
            weight_cap,
            group_caps,
            turnover_cap,
            previous_weights,
            fixed_weights,
        )
        if weights is not None:
            return weights, status

    return _solve_cvar_scipy(
        scenario_returns,
        alpha,
        lambda_l2,
        weight_cap,
        group_caps,
        turnover_cap,
        previous_weights,
        fixed_weights,
    )


def _weight_caps(weight_cap: float | np.ndarray, n_assets: int) -> np.ndarray:
    caps = np.asarray(weight_cap, dtype=float)
    if caps.ndim == 0:
        return np.full(n_assets, float(caps))
    if caps.shape != (n_assets,):
        raise ValueError(f"Expected {n_assets} weight caps, received shape {caps.shape}.")
    return caps


def _solve_cvar_cvxpy(
    scenario_returns: np.ndarray,
    alpha: float,
    lambda_l2: float,
    weight_cap: float | np.ndarray,
    group_caps: list[tuple[list[int], float]] | None,
    turnover_cap: float | None,
    previous_weights: np.ndarray | None,
    fixed_weights: dict[int, float] | None,
) -> tuple[np.ndarray | None, str]:
    n_scenarios, n_assets = scenario_returns.shape
    caps = _weight_caps(weight_cap, n_assets)
    w = cp.Variable(n_assets)
    eta = cp.Variable()
    u = cp.Variable(n_scenarios)
    losses = -scenario_returns @ w
    objective = cp.Minimize(eta + cp.sum(u) / ((1.0 - alpha) * n_scenarios) + lambda_l2 * cp.sum_squares(w))
    constraints = [cp.sum(w) == 1.0, w >= 0.0, w <= caps, u >= 0.0, u >= losses - eta]
    for indices, cap in group_caps or []:
        constraints.append(cp.sum(w[indices]) <= cap)
    for index, value in (fixed_weights or {}).items():
        constraints.append(w[index] == value)
    if previous_weights is not None and turnover_cap is not None:
        constraints.append(0.5 * cp.norm1(w - previous_weights) <= turnover_cap)

    problem = cp.Problem(objective, constraints)
    for solver in ["CLARABEL", "ECOS", "SCS"]:
        try:
            problem.solve(solver=solver, verbose=False)
        except Exception:
            continue
        if problem.status in {"optimal", "optimal_inaccurate"} and w.value is not None:
            weights = np.maximum(np.asarray(w.value).ravel(), 0.0)
            return weights / weights.sum(), f"cvxpy-{solver}-{problem.status}"
    return None, "cvxpy-failed"


def _solve_cvar_scipy(
    scenario_returns: np.ndarray,
    alpha: float,
    lambda_l2: float,
    weight_cap: float | np.ndarray,
    group_caps: list[tuple[list[int], float]] | None,
    turnover_cap: float | None,
    previous_weights: np.ndarray | None,
    fixed_weights: dict[int, float] | None,
) -> tuple[np.ndarray, str]:
    n_scenarios, n_assets = scenario_returns.shape
    caps = _weight_caps(weight_cap, n_assets)
    start_weights = previous_weights.copy() if previous_weights is not None else _equal_weight(n_assets)
    if fixed_weights:
        free = [i for i in range(n_assets) if i not in fixed_weights]
        fixed_total = sum(fixed_weights.values())
        for index, value in fixed_weights.items():
            start_weights[index] = value
        free_total = start_weights[free].sum()
        if free:
            if free_total > 0:
                start_weights[free] *= (1.0 - fixed_total) / free_total
            else:
                start_weights[free] = (1.0 - fixed_total) / len(free)
    start_eta = np.quantile(-(scenario_returns @ start_weights), alpha)
    x0 = np.r_[start_weights, start_eta]
    bounds = [(0.0, float(cap)) for cap in caps] + [(None, None)]

    def objective(x: np.ndarray) -> float:
        w = x[:n_assets]
        eta = x[-1]
        losses = -scenario_returns @ w
        tail_excess = np.maximum(losses - eta, 0.0)
        return float(eta + tail_excess.mean() / (1.0 - alpha) + lambda_l2 * np.sum(w * w))

    constraints = [{"type": "eq", "fun": lambda x: np.sum(x[:n_assets]) - 1.0}]
    for indices, cap in group_caps or []:
        constraints.append(
            {"type": "ineq", "fun": lambda x, idx=indices, c=cap: c - np.sum(x[:n_assets][idx])}
        )
    for index, value in (fixed_weights or {}).items():
        constraints.append({"type": "eq", "fun": lambda x, idx=index, v=value: x[idx] - v})
    if previous_weights is not None and turnover_cap is not None:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x: turnover_cap - 0.5 * np.sum(np.abs(x[:n_assets] - previous_weights)),
            }
        )

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 300, "ftol": 1e-9, "disp": False},
    )
    if not result.success:
        warnings.warn(
            f"CVaR optimizer failed: {result.message}. Falling back to previous/equal weights.",
            stacklevel=2,
        )
        if fixed_weights:
            raise RuntimeError(
                "CVaR optimization with fixed weights failed; refusing to return a portfolio "
                "that violates the fixed-weight rule."
            )
        if previous_weights is not None:
            return previous_weights.copy(), "scipy-failed-previous"
        return _equal_weight(n_assets), "scipy-failed-equal"

    weights = np.maximum(result.x[:n_assets], 0.0)
    return weights / weights.sum(), "scipy-slsqp"
