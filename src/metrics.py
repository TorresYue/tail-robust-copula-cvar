from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def drawdown_series(returns: pd.Series) -> pd.Series:
    wealth = (1.0 + returns).cumprod()
    return wealth / wealth.cummax() - 1.0


def historical_cvar(returns: pd.Series, alpha: float = 0.95) -> float:
    losses = -returns.dropna()
    if losses.empty:
        return np.nan
    var = losses.quantile(alpha)
    return float(losses[losses >= var].mean())


def performance_metrics(
    strategy_returns: pd.DataFrame,
    weights: dict[str, pd.DataFrame] | None = None,
    realized_turnover: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows = []
    for name, ret in strategy_returns.items():
        ret = ret.dropna()
        downside = ret[ret < 0]
        ann_return = (1.0 + ret).prod() ** (TRADING_DAYS / len(ret)) - 1.0
        ann_vol = ret.std() * np.sqrt(TRADING_DAYS)
        sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
        sortino_den = downside.std() * np.sqrt(TRADING_DAYS)
        sortino = ann_return / sortino_den if sortino_den > 0 else np.nan
        avg_turnover = np.nan
        eff_holdings = np.nan
        if realized_turnover is not None and name in realized_turnover:
            avg_turnover = realized_turnover[name].dropna().mean()
        elif weights and name in weights and not weights[name].empty:
            w = weights[name]
            avg_turnover = 0.5 * w.diff().abs().sum(axis=1).dropna().mean()
        if weights and name in weights and not weights[name].empty:
            w = weights[name]
            eff_holdings = (1.0 / (w.pow(2).sum(axis=1))).mean()
        rows.append(
            {
                "strategy": name,
                "cumulative_return": (1.0 + ret).prod() - 1.0,
                "annualized_return": ann_return,
                "annualized_volatility": ann_vol,
                "sharpe_ratio": sharpe,
                "sortino_ratio": sortino,
                "max_drawdown": drawdown_series(ret).min(),
                "historical_cvar_95": historical_cvar(ret, 0.95),
                "historical_cvar_99": historical_cvar(ret, 0.99),
                "average_monthly_turnover": avg_turnover,
                "effective_number_holdings": eff_holdings,
            }
        )
    return pd.DataFrame(rows).set_index("strategy")


def crisis_metrics(strategy_returns: pd.DataFrame, periods: dict[str, tuple[str, str]]) -> pd.DataFrame:
    frames = []
    for period_name, (start, end) in periods.items():
        subset = strategy_returns.loc[start:end]
        table = performance_metrics(subset)
        table.insert(0, "period", period_name)
        frames.append(table.reset_index())
    return pd.concat(frames, ignore_index=True).set_index(["period", "strategy"])
