from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from baselines import equal_weight, minimum_variance_lw
from copula_scenarios import (
    gaussian_copula_scenarios,
    regime_t_copula_scenarios,
    t_copula_scenarios,
)
from cvar_optimizer import solve_cvar
from regime import monthly_regime_from_persistence, regime_parameters


STRATEGIES = [
    "Equal Weight",
    "Minimum Variance",
    "Gaussian-Copula CVaR",
    "t-Copula CVaR",
    "Regime-aware Stressed t-Copula CVaR",
]


@dataclass
class BacktestResult:
    strategy_returns: pd.DataFrame
    weights: dict[str, pd.DataFrame]
    solver_status: pd.DataFrame
    rebalance_regimes: pd.DataFrame


def month_end_rebalance_dates(returns: pd.DataFrame, estimation_window: int) -> pd.DatetimeIndex:
    month_ends = returns.resample("ME").last().index
    dates = []
    for month_end in month_ends:
        eligible = returns.index[returns.index <= month_end]
        if len(eligible) == 0:
            continue
        date = eligible[-1]
        if returns.index.get_loc(date) >= estimation_window - 1:
            dates.append(date)
    return pd.DatetimeIndex(sorted(set(dates)))


def run_backtest(
    returns: pd.DataFrame,
    estimation_window: int = 504,
    n_scenarios: int = 2000,
    alpha: float = 0.95,
    lambda_l2: float = 1e-3,
    weight_cap: float = 0.35,
    turnover_cap: float = 0.30,
    scenario_horizon: int = 21,
    t_copula_nu: int = 6,
    regime_table: pd.DataFrame | None = None,
    regime_model: str = "ma200_persistence",
    random_seed: int = 42,
) -> BacktestResult:
    assets = list(returns.columns)
    n_assets = len(assets)
    rebalance_dates = month_end_rebalance_dates(returns, estimation_window)
    out_returns = pd.DataFrame(0.0, index=returns.index, columns=STRATEGIES)
    weight_records = {strategy: [] for strategy in STRATEGIES}
    status_records = []
    regime_records = []
    prev_weights: dict[str, np.ndarray | None] = {strategy: None for strategy in STRATEGIES}
    rng = np.random.default_rng(random_seed)
    bond_group = [assets.index(asset) for asset in ["TLT", "LQD"] if asset in assets]

    for i, rebalance_date in enumerate(rebalance_dates):
        rebalance_pos = returns.index.get_loc(rebalance_date)
        # At month-end, the rebalance-date close-to-close return is known.
        train = returns.iloc[rebalance_pos - estimation_window + 1 : rebalance_pos + 1]
        next_pos = returns.index.get_loc(rebalance_dates[i + 1]) if i + 1 < len(rebalance_dates) else len(returns)
        # Apply weights starting from the next trading day to avoid lookahead in the holding return.
        hold = returns.iloc[rebalance_pos + 1 : next_pos + 1]
        if hold.empty:
            continue

        print(f"Rebalance {i + 1:03d}/{len(rebalance_dates)}: {rebalance_date.date()}")
        regime_name = "Normal"
        regime_detail = {
            "daily_risk_score_on_rebalance_date": 0,
            "avg_risk_score_last_10d": 0.0,
            "stress_days_last_10d": 0,
            "caution_or_stress_days_last_10d": 0,
            "monthly_regime": "Normal",
        }
        if regime_table is not None and rebalance_date in regime_table.index:
            regime_detail = monthly_regime_from_persistence(regime_table, rebalance_date, lookback=10)
            regime_name = str(regime_detail["monthly_regime"])
        params = regime_parameters(regime_name, model=regime_model)
        cash_weight = float(params["cash_weight"])

        weights_now: dict[str, np.ndarray] = {
            "Equal Weight": equal_weight(n_assets),
            "Minimum Variance": minimum_variance_lw(train, cap=weight_cap),
        }

        gaussian_scenarios = gaussian_copula_scenarios(
            train, n_scenarios=n_scenarios, horizon=scenario_horizon, random_state=rng
        )
        gauss_w, gauss_status = solve_cvar(
            gaussian_scenarios,
            alpha=alpha,
            lambda_l2=lambda_l2,
            weight_cap=weight_cap,
            turnover_cap=turnover_cap,
            previous_weights=prev_weights["Gaussian-Copula CVaR"],
        )
        weights_now["Gaussian-Copula CVaR"] = gauss_w

        t_scenarios = t_copula_scenarios(
            train, n_scenarios=n_scenarios, nu=t_copula_nu, horizon=scenario_horizon, random_state=rng
        )
        t_w, t_status = solve_cvar(
            t_scenarios,
            alpha=alpha,
            lambda_l2=lambda_l2,
            weight_cap=weight_cap,
            turnover_cap=turnover_cap,
            previous_weights=prev_weights["t-Copula CVaR"],
        )
        weights_now["t-Copula CVaR"] = t_w

        regime_scenarios = regime_t_copula_scenarios(
            train,
            n_scenarios=n_scenarios,
            horizon=scenario_horizon,
            nu=int(params["nu"]),
            stress_gamma=float(params["stress_gamma"]),
            random_state=rng,
        )
        previous_regime_risky = None
        if prev_weights["Regime-aware Stressed t-Copula CVaR"] is not None:
            previous_full = prev_weights["Regime-aware Stressed t-Copula CVaR"]
            previous_regime_risky = previous_full[:n_assets]
            if previous_regime_risky.sum() > 0:
                previous_regime_risky = previous_regime_risky / previous_regime_risky.sum()
        regime_risky_w, regime_status = solve_cvar(
            regime_scenarios,
            alpha=alpha,
            lambda_l2=lambda_l2,
            weight_cap=0.25,
            group_caps=[(bond_group, 0.45)] if bond_group else None,
            turnover_cap=turnover_cap,
            previous_weights=previous_regime_risky,
        )
        weights_now["Regime-aware Stressed t-Copula CVaR"] = regime_risky_w * (1.0 - cash_weight)

        status_records.append(
            {
                "date": rebalance_date,
                "Gaussian-Copula CVaR": gauss_status,
                "t-Copula CVaR": t_status,
                "Regime-aware Stressed t-Copula CVaR": regime_status,
            }
        )
        regime_records.append(
            {
                "date": rebalance_date,
                "regime_model": regime_model,
                "Regime": regime_name,
                **regime_detail,
                "nu": int(params["nu"]),
                "stress_gamma": float(params["stress_gamma"]),
                "cash_weight": cash_weight,
            }
        )

        for strategy, w in weights_now.items():
            out_returns.loc[hold.index, strategy] = hold.to_numpy() @ w[:n_assets]
            record_assets = assets + (["CASH"] if strategy == "Regime-aware Stressed t-Copula CVaR" else [])
            record_weights = np.r_[w, cash_weight] if strategy == "Regime-aware Stressed t-Copula CVaR" else w
            weight_records[strategy].append(pd.Series(record_weights, index=record_assets, name=rebalance_date))
            prev_weights[strategy] = record_weights if strategy == "Regime-aware Stressed t-Copula CVaR" else w

    first_live = returns.index[returns.index.get_loc(rebalance_dates[0]) + 1] if len(rebalance_dates) else returns.index[0]
    out_returns = out_returns.loc[first_live:]
    weights = {
        strategy: pd.DataFrame(records) if records else pd.DataFrame(columns=assets)
        for strategy, records in weight_records.items()
    }
    solver_status = pd.DataFrame(status_records).set_index("date") if status_records else pd.DataFrame()
    rebalance_regimes = pd.DataFrame(regime_records).set_index("date") if regime_records else pd.DataFrame()
    return BacktestResult(out_returns, weights, solver_status, rebalance_regimes)
