from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from baselines import equal_weight, minimum_variance_lw_constrained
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
    pretrade_weights: dict[str, pd.DataFrame]
    realized_turnover: pd.DataFrame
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


def hold_with_natural_drift(
    hold_returns: pd.DataFrame,
    target_weights: np.ndarray,
) -> tuple[pd.Series, np.ndarray]:
    """Apply target weights once, then let holdings drift until the next rebalance."""
    n_assets = hold_returns.shape[1]
    weights = np.asarray(target_weights, dtype=float).copy()
    if len(weights) not in {n_assets, n_assets + 1}:
        raise ValueError("Target weights must contain risky assets and optionally one CASH position.")
    if not np.isclose(weights.sum(), 1.0, atol=1e-8):
        raise ValueError("Target weights must sum to one.")

    portfolio_returns = []
    for date, asset_returns in hold_returns.iterrows():
        gross = np.ones_like(weights)
        gross[:n_assets] = 1.0 + asset_returns.to_numpy(dtype=float)
        updated_values = weights * gross
        portfolio_gross = float(updated_values.sum())
        if portfolio_gross <= 0.0:
            raise ValueError(f"Portfolio value became non-positive on {date}.")
        portfolio_returns.append(portfolio_gross - 1.0)
        weights = updated_values / portfolio_gross

    return pd.Series(portfolio_returns, index=hold_returns.index, dtype=float), weights


def one_way_turnover(target_weights: np.ndarray, pretrade_weights: np.ndarray) -> float:
    """Fraction of portfolio value traded, using the standard half-L1 convention."""
    target = np.asarray(target_weights, dtype=float)
    pretrade = np.asarray(pretrade_weights, dtype=float)
    if target.shape != pretrade.shape:
        raise ValueError("Target and pre-trade weights must have the same shape.")
    return 0.5 * float(np.abs(target - pretrade).sum())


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
    core_bond_group_cap: float | None = None,
    regime_table: pd.DataFrame | None = None,
    regime_model: str = "ma200_persistence",
    random_seed: int = 42,
) -> BacktestResult:
    assets = list(returns.columns)
    n_assets = len(assets)
    rebalance_dates = month_end_rebalance_dates(returns, estimation_window)
    out_returns = pd.DataFrame(0.0, index=returns.index, columns=STRATEGIES)
    weight_records = {strategy: [] for strategy in STRATEGIES}
    pretrade_records = {strategy: [] for strategy in STRATEGIES}
    turnover_records = []
    status_records = []
    regime_records = []
    pretrade_weights: dict[str, np.ndarray | None] = {strategy: None for strategy in STRATEGIES}
    rng = np.random.default_rng(random_seed)
    bond_group = [assets.index(asset) for asset in ["TLT", "LQD"] if asset in assets]
    core_group_caps = (
        [(bond_group, core_bond_group_cap)] if bond_group and core_bond_group_cap is not None else None
    )

    for i, rebalance_date in enumerate(rebalance_dates):
        rebalance_pos = returns.index.get_loc(rebalance_date)
        # At month-end, the rebalance-date close-to-close return is known.
        train = returns.iloc[rebalance_pos - estimation_window + 1 : rebalance_pos + 1]
        next_pos = (
            returns.index.get_loc(rebalance_dates[i + 1]) if i + 1 < len(rebalance_dates) else len(returns)
        )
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
            "Minimum Variance": minimum_variance_lw_constrained(
                train,
                cap=weight_cap,
                group_caps=core_group_caps,
                turnover_cap=turnover_cap,
                previous_weights=pretrade_weights["Minimum Variance"],
            ),
        }

        gaussian_scenarios = gaussian_copula_scenarios(
            train, n_scenarios=n_scenarios, horizon=scenario_horizon, random_state=rng
        )
        gauss_w, gauss_status = solve_cvar(
            gaussian_scenarios,
            alpha=alpha,
            lambda_l2=lambda_l2,
            weight_cap=weight_cap,
            group_caps=core_group_caps,
            turnover_cap=turnover_cap,
            previous_weights=pretrade_weights["Gaussian-Copula CVaR"],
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
            group_caps=core_group_caps,
            turnover_cap=turnover_cap,
            previous_weights=pretrade_weights["t-Copula CVaR"],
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
        regime_scenarios_with_cash = np.column_stack([regime_scenarios, np.zeros(n_scenarios)])
        regime_caps = np.r_[np.full(n_assets, 0.25), 1.0]
        prior_regime = pretrade_weights["Regime-aware Stressed t-Copula CVaR"]
        regime_full_w, regime_status = solve_cvar(
            regime_scenarios_with_cash,
            alpha=alpha,
            lambda_l2=lambda_l2,
            weight_cap=regime_caps,
            group_caps=[(bond_group, 0.45)] if bond_group else None,
            # The exploratory overlay treats its cash target as an exogenous rule.
            # A hard turnover cap can conflict with a 0% <-> 30% cash switch plus
            # the risky-asset caps, so turnover is measured and reported, not capped.
            turnover_cap=None,
            previous_weights=prior_regime,
            fixed_weights={n_assets: cash_weight},
        )
        weights_now["Regime-aware Stressed t-Copula CVaR"] = regime_full_w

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

        turnover_row = {"date": rebalance_date}
        next_pretrade_weights: dict[str, np.ndarray] = {}
        for strategy, target in weights_now.items():
            record_assets = assets + (["CASH"] if strategy == "Regime-aware Stressed t-Copula CVaR" else [])
            prior = pretrade_weights[strategy]
            if prior is None:
                turnover_row[strategy] = np.nan
                pretrade_records[strategy].append(
                    pd.Series(np.full(len(record_assets), np.nan), index=record_assets, name=rebalance_date)
                )
            else:
                turnover_row[strategy] = one_way_turnover(target, prior)
                pretrade_records[strategy].append(pd.Series(prior, index=record_assets, name=rebalance_date))

            realized, ending_weights = hold_with_natural_drift(hold, target)
            out_returns.loc[hold.index, strategy] = realized
            weight_records[strategy].append(pd.Series(target, index=record_assets, name=rebalance_date))
            next_pretrade_weights[strategy] = ending_weights

        turnover_records.append(turnover_row)
        pretrade_weights = next_pretrade_weights

    first_live = (
        returns.index[returns.index.get_loc(rebalance_dates[0]) + 1]
        if len(rebalance_dates)
        else returns.index[0]
    )
    out_returns = out_returns.loc[first_live:]
    weights = {
        strategy: pd.DataFrame(records) if records else pd.DataFrame(columns=assets)
        for strategy, records in weight_records.items()
    }
    pretrade = {
        strategy: pd.DataFrame(records) if records else pd.DataFrame(columns=assets)
        for strategy, records in pretrade_records.items()
    }
    realized_turnover = (
        pd.DataFrame(turnover_records).set_index("date")
        if turnover_records
        else pd.DataFrame(columns=STRATEGIES)
    )
    solver_status = pd.DataFrame(status_records).set_index("date") if status_records else pd.DataFrame()
    rebalance_regimes = pd.DataFrame(regime_records).set_index("date") if regime_records else pd.DataFrame()
    return BacktestResult(out_returns, weights, pretrade, realized_turnover, solver_status, rebalance_regimes)
