from __future__ import annotations

from pathlib import Path

import pandas as pd

from backtest import run_backtest
from data_loader import ASSETS, prepare_market_data
from diagnostics import generate_diagnostics
from metrics import crisis_metrics, performance_metrics
from regime import compute_regime_table
from report_charts import (
    save_regime_appendix_charts,
    save_performance_charts,
    save_regime_timeline,
    save_rolling_weights,
    save_t_copula_weights,
    save_vix_regime_overlay,
)


# Configurable project paths and parameters.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "etf_daily_adjusted_close_2005_2025.csv"
VIX_PATH = PROJECT_ROOT / "data" / "vix_daily_close_2005_2025.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
TABLES_DIR = OUTPUTS_DIR / "tables"
WEIGHTS_DIR = OUTPUTS_DIR / "weights"
APPENDIX_DIR = OUTPUTS_DIR / "appendix"

ESTIMATION_WINDOW = 504
REBALANCE_SCENARIOS = 3000
SCENARIO_HORIZON_DAYS = 21
T_COPULA_NU = 4  # Lower values imply stronger t-copula tail dependence.
CVaR_ALPHA = 0.95
LAMBDA_L2 = 1e-3
WEIGHT_CAP = 0.35
TURNOVER_CAP = 0.30
RANDOM_SEED = 42
REGIME_MODEL = "fast_defensive"  # Change to "ma200_persistence" to restore the previous version.

CRISIS_PERIODS = {
    "2008 Financial Crisis": ("2008-09-01", "2009-03-31"),
    "COVID Crash": ("2020-02-15", "2020-04-30"),
    "2022 Rate-Hike / Inflation Shock": ("2022-01-01", "2022-12-31"),
}


def main() -> None:
    for path in [CHARTS_DIR, TABLES_DIR, WEIGHTS_DIR, APPENDIX_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    print("Loading local adjusted close data...")
    market = prepare_market_data(DATA_PATH, ASSETS, VIX_PATH)
    market.prices_8.to_csv(TABLES_DIR / "aligned_8_etf_prices.csv")
    market.prices_7.to_csv(TABLES_DIR / "optional_7_etf_prices.csv")
    if market.vix is None:
        raise FileNotFoundError(f"VIX data not found at {VIX_PATH}. Run download_vix.py first.")
    regime_table = compute_regime_table(market.prices_8, market.vix, model=REGIME_MODEL)
    regime_table.to_csv(TABLES_DIR / "daily_regime_table.csv")
    print(f"8-ETF aligned prices: {market.prices_8.index.min().date()} to {market.prices_8.index.max().date()}")
    print(f"8-ETF simple returns shape: {market.simple_returns.shape}")

    print("Generating distribution diagnostics...")
    generate_diagnostics(market.log_returns, TABLES_DIR, CHARTS_DIR)

    print("Running rolling out-of-sample backtest...")
    result = run_backtest(
        market.simple_returns,
        estimation_window=ESTIMATION_WINDOW,
        n_scenarios=REBALANCE_SCENARIOS,
        alpha=CVaR_ALPHA,
        lambda_l2=LAMBDA_L2,
        weight_cap=WEIGHT_CAP,
        turnover_cap=TURNOVER_CAP,
        scenario_horizon=SCENARIO_HORIZON_DAYS,
        t_copula_nu=T_COPULA_NU,
        regime_table=regime_table,
        regime_model=REGIME_MODEL,
        random_seed=RANDOM_SEED,
    )

    print("Saving returns, weights, metrics, and charts...")
    result.strategy_returns.to_csv(TABLES_DIR / "strategy_daily_returns.csv")
    result.solver_status.to_csv(TABLES_DIR / "solver_status.csv")
    result.rebalance_regimes.to_csv(TABLES_DIR / "rebalance_regimes.csv")
    for strategy, weights in result.weights.items():
        safe_name = strategy.lower().replace(" ", "_").replace("-", "_")
        weights.to_csv(WEIGHTS_DIR / f"{safe_name}_weights.csv")

    full_metrics = performance_metrics(result.strategy_returns, result.weights)
    full_metrics.to_csv(TABLES_DIR / "full_sample_performance.csv")

    crisis_table = crisis_metrics(result.strategy_returns, CRISIS_PERIODS)
    crisis_table.to_csv(TABLES_DIR / "crisis_period_performance.csv")

    average_weights = pd.DataFrame({strategy: weights.mean() for strategy, weights in result.weights.items()}).T
    average_weights.to_csv(TABLES_DIR / "average_weights.csv")

    regime_weights = result.weights["Regime-aware Stressed t-Copula CVaR"]
    cash_summary = pd.DataFrame(
        {
            "average_cash_weight": [regime_weights.get("CASH", pd.Series(dtype=float)).mean()],
            "stress_months": [(result.rebalance_regimes["Regime"] == "Stress").sum()],
            "rebalance_months": [len(result.rebalance_regimes)],
        }
    )
    cash_summary.to_csv(TABLES_DIR / "regime_cash_summary.csv", index=False)

    main_chart_strategies = [
        "Equal Weight",
        "Minimum Variance",
        "Gaussian-Copula CVaR",
        "t-Copula CVaR",
    ]
    save_performance_charts(result.strategy_returns, CHARTS_DIR, strategies=main_chart_strategies)
    save_t_copula_weights(result.weights["t-Copula CVaR"], CHARTS_DIR)
    save_rolling_weights(
        result.weights["Regime-aware Stressed t-Copula CVaR"],
        APPENDIX_DIR,
        "appendix_regime_overlay_rolling_weights.png",
        "Appendix: Regime Overlay Rolling Weights",
    )
    save_regime_timeline(result.rebalance_regimes, APPENDIX_DIR)
    save_vix_regime_overlay(regime_table, APPENDIX_DIR)
    appendix_metrics = pd.concat(
        [
            full_metrics.loc[["Regime-aware Stressed t-Copula CVaR"]].assign(section="full_sample"),
            crisis_table.xs("Regime-aware Stressed t-Copula CVaR", level="strategy").assign(section="crisis_period"),
        ]
    )
    appendix_metrics.to_csv(APPENDIX_DIR / "appendix_regime_overlay_metrics.csv")
    save_regime_appendix_charts(
        result.strategy_returns,
        result.weights["Regime-aware Stressed t-Copula CVaR"],
        result.rebalance_regimes,
        crisis_table,
        APPENDIX_DIR,
    )

    print("Done.")
    print(f"Key table: {TABLES_DIR / 'full_sample_performance.csv'}")
    print(f"Key chart: {CHARTS_DIR / 'cumulative_return_curves.png'}")


if __name__ == "__main__":
    main()
