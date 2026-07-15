from __future__ import annotations

import numpy as np

from cvar_optimizer import solve_cvar


def test_cvar_respects_fixed_cash_and_turnover_cap() -> None:
    scenarios = np.array(
        [
            [-0.10, 0.02, 0.0],
            [-0.05, 0.01, 0.0],
            [0.03, -0.01, 0.0],
            [0.04, 0.00, 0.0],
        ]
    )
    previous = np.array([0.40, 0.40, 0.20])

    weights, status = solve_cvar(
        scenarios,
        alpha=0.75,
        weight_cap=np.array([0.60, 0.60, 1.0]),
        turnover_cap=0.20,
        previous_weights=previous,
        fixed_weights={2: 0.30},
    )

    assert "optimal" in status or status == "scipy-slsqp"
    assert np.isclose(weights.sum(), 1.0)
    assert np.isclose(weights[2], 0.30, atol=1e-6)
    assert 0.5 * np.abs(weights - previous).sum() <= 0.20 + 1e-6
