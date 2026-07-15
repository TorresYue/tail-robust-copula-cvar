from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def pseudo_observations(returns: pd.DataFrame) -> pd.DataFrame:
    ranks = returns.rank(method="average")
    return ranks / (len(returns) + 1.0)


def nearest_psd_correlation(corr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Simple eigenvalue clipping correction for a correlation matrix."""
    corr = np.asarray(corr, dtype=float)
    corr = (corr + corr.T) / 2.0
    vals, vecs = np.linalg.eigh(corr)
    vals = np.clip(vals, eps, None)
    clipped = (vecs * vals) @ vecs.T
    diag = np.sqrt(np.diag(clipped))
    clipped = clipped / np.outer(diag, diag)
    np.fill_diagonal(clipped, 1.0)
    return (clipped + clipped.T) / 2.0


def kendall_to_copula_corr(train_returns: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    u = pseudo_observations(train_returns)
    tau = u.corr(method="kendall")
    rho = np.sin(np.pi * tau.to_numpy() / 2.0)
    rho = nearest_psd_correlation(rho)
    return rho, tau


def stressed_correlation(
    base_corr: np.ndarray, target_offdiag: float = 0.5, shrink: float = 0.35
) -> np.ndarray:
    """Create an explainable stress correlation using only the current rolling window."""
    stressed = np.array(base_corr, dtype=float, copy=True)
    n_assets = stressed.shape[0]
    for i in range(n_assets):
        for j in range(n_assets):
            if i == j:
                stressed[i, j] = 1.0
            elif stressed[i, j] < 0.0:
                stressed[i, j] *= 0.25
            else:
                stressed[i, j] = stressed[i, j] + 0.20 * (1.0 - stressed[i, j])

    target = np.full_like(stressed, target_offdiag)
    np.fill_diagonal(target, 1.0)
    stressed = (1.0 - shrink) * stressed + shrink * target
    return nearest_psd_correlation(stressed)


def blend_high_correlation(
    base_corr: np.ndarray, stress_gamma: float, target_offdiag: float = 0.5
) -> np.ndarray:
    target = np.full_like(base_corr, target_offdiag, dtype=float)
    np.fill_diagonal(target, 1.0)
    blended = (1.0 - stress_gamma) * np.asarray(base_corr, dtype=float) + stress_gamma * target
    return nearest_psd_correlation(blended)


def empirical_ppf(train_returns: pd.DataFrame, uniforms: np.ndarray) -> np.ndarray:
    uniforms = np.clip(uniforms, 1e-6, 1.0 - 1e-6)
    scenarios = np.empty_like(uniforms, dtype=float)
    for j, col in enumerate(train_returns.columns):
        scenarios[:, j] = np.quantile(train_returns[col].to_numpy(), uniforms[:, j], method="linear")
    return scenarios


def overlapping_compounded_returns(train_returns: pd.DataFrame, horizon: int = 21) -> np.ndarray:
    compounded = (1.0 + train_returns).rolling(horizon).apply(np.prod, raw=True) - 1.0
    return compounded.dropna(how="any").to_numpy()


def _compound_daily_uniforms(train_returns: pd.DataFrame, uniforms: np.ndarray) -> np.ndarray:
    n_paths, horizon, n_assets = uniforms.shape
    daily = empirical_ppf(train_returns, uniforms.reshape(n_paths * horizon, n_assets))
    daily = daily.reshape(n_paths, horizon, n_assets)
    return np.prod(1.0 + daily, axis=1) - 1.0


def gaussian_copula_scenarios(
    train_returns: pd.DataFrame,
    n_scenarios: int = 2000,
    horizon: int = 21,
    random_state: np.random.Generator | None = None,
) -> np.ndarray:
    rng = random_state or np.random.default_rng()
    rho, _ = kendall_to_copula_corr(train_returns)
    z = rng.multivariate_normal(np.zeros(train_returns.shape[1]), rho, size=(n_scenarios, horizon))
    uniforms = stats.norm.cdf(z)
    return _compound_daily_uniforms(train_returns, uniforms)


def t_copula_scenarios(
    train_returns: pd.DataFrame,
    n_scenarios: int = 2000,
    nu: int = 6,
    horizon: int = 21,
    corr: np.ndarray | None = None,
    random_state: np.random.Generator | None = None,
) -> np.ndarray:
    rng = random_state or np.random.default_rng()
    rho = corr if corr is not None else kendall_to_copula_corr(train_returns)[0]
    normal = rng.multivariate_normal(np.zeros(train_returns.shape[1]), rho, size=(n_scenarios, horizon))
    chi2 = rng.chisquare(df=nu, size=(n_scenarios, horizon, 1))
    t_samples = normal / np.sqrt(chi2 / nu)
    uniforms = stats.t.cdf(t_samples, df=nu)
    return _compound_daily_uniforms(train_returns, uniforms)


def stressed_t_copula_scenarios(
    train_returns: pd.DataFrame,
    n_scenarios: int = 2000,
    horizon: int = 21,
    random_state: np.random.Generator | None = None,
) -> np.ndarray:
    rng = random_state or np.random.default_rng()
    base_corr, _ = kendall_to_copula_corr(train_returns)
    n_normal = int(round(n_scenarios * 0.70))
    n_stressed = n_scenarios - n_normal
    normal = t_copula_scenarios(
        train_returns, n_scenarios=n_normal, nu=6, horizon=horizon, corr=base_corr, random_state=rng
    )
    stressed = t_copula_scenarios(
        train_returns,
        n_scenarios=n_stressed,
        nu=4,
        horizon=horizon,
        corr=stressed_correlation(base_corr),
        random_state=rng,
    )
    return np.vstack([normal, stressed])


def regime_t_copula_scenarios(
    train_returns: pd.DataFrame,
    n_scenarios: int = 2000,
    horizon: int = 21,
    nu: int = 6,
    stress_gamma: float = 0.0,
    random_state: np.random.Generator | None = None,
) -> np.ndarray:
    base_corr, _ = kendall_to_copula_corr(train_returns)
    regime_corr = blend_high_correlation(base_corr, stress_gamma=stress_gamma)
    return t_copula_scenarios(
        train_returns,
        n_scenarios=n_scenarios,
        nu=nu,
        horizon=horizon,
        corr=regime_corr,
        random_state=random_state,
    )


def t_copula_lower_tail_dependence(corr: np.ndarray, nu: int) -> np.ndarray:
    corr = np.clip(np.asarray(corr, dtype=float), -0.999, 0.999)
    value = -np.sqrt((nu + 1.0) * (1.0 - corr) / (1.0 + corr))
    tail = 2.0 * stats.t.cdf(value, df=nu + 1)
    np.fill_diagonal(tail, 1.0)
    return tail
