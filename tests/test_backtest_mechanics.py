from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import hold_with_natural_drift, one_way_turnover


def test_monthly_holdings_drift_instead_of_daily_rebalancing() -> None:
    dates = pd.date_range("2024-01-02", periods=2, freq="B")
    returns = pd.DataFrame({"A": [0.10, 0.10], "B": [0.0, 0.0]}, index=dates)

    realized, ending_weights = hold_with_natural_drift(returns, np.array([0.5, 0.5]))

    assert np.isclose((1.0 + realized).prod(), 1.105)
    assert np.allclose(ending_weights, np.array([0.605, 0.5]) / 1.105)
    assert not np.isclose((1.0 + realized).prod(), 1.05**2)


def test_cash_stays_flat_while_risky_weights_drift() -> None:
    dates = pd.date_range("2024-01-02", periods=1, freq="B")
    returns = pd.DataFrame({"A": [0.10], "B": [-0.10]}, index=dates)

    realized, ending_weights = hold_with_natural_drift(returns, np.array([0.35, 0.35, 0.30]))

    assert np.isclose(realized.iloc[0], 0.0)
    assert np.allclose(ending_weights, np.array([0.385, 0.315, 0.30]))


def test_turnover_uses_half_l1_convention() -> None:
    pretrade = np.array([0.60, 0.40])
    target = np.array([0.40, 0.60])

    assert np.isclose(one_way_turnover(target, pretrade), 0.20)


def test_cash_change_sets_the_minimum_possible_turnover() -> None:
    pretrade = np.array([0.35, 0.343, 0.307])
    target = np.array([0.50, 0.50, 0.0])

    assert np.isclose(one_way_turnover(target, pretrade), 0.307)
