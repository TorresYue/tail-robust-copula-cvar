from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from backtest import run_backtest
from data_loader import ASSETS, prepare_market_data
from diagnostics import generate_diagnostics
from metrics import crisis_metrics, performance_metrics
from regime import compute_regime_table
from report_charts import (
    save_performance_charts,
    save_regime_appendix_charts,
    save_regime_timeline,
    save_rolling_weights,
    save_t_copula_weights,
    save_vix_regime_overlay,
)

# Configurable project paths and parameters.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "etf_daily_adjusted_close_2005_2025.csv"
VIX_PATH = PROJECT_ROOT / "data" / "vix_daily_close_2005_2025.csv"
REGIME_MODEL = "fast_defensive"  # Change to "ma200_persistence" to restore the previous version.


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    description: str
    estimation_window: int = 504
    n_scenarios: int = 3000
    scenario_horizon_days: int = 21
    t_copula_nu: int = 4
    cvar_alpha: float = 0.95
    lambda_l2: float = 1e-3
    weight_cap: float = 0.35
    bond_group_cap: float | None = None
    turnover_cap: float = 0.30
    random_seed: int = 42


EXPERIMENTS = {
    "code_current": ExperimentSpec(
        name="code_current",
        description="Parameters found in src/main.py before the GitHub-oriented revision.",
        n_scenarios=3000,
        t_copula_nu=4,
        weight_cap=0.35,
        bond_group_cap=None,
    ),
    "ppt_legacy": ExperimentSpec(
        name="ppt_legacy",
        description="Parameters stated in the May 2026 presentation.",
        n_scenarios=2000,
        t_copula_nu=6,
        weight_cap=0.25,
        bond_group_cap=0.45,
    ),
}

CRISIS_PERIODS = {
    "2008 Financial Crisis": ("2008-09-01", "2009-03-31"),
    "COVID Crash": ("2020-02-15", "2020-04-30"),
    "2022 Rate-Hike / Inflation Shock": ("2022-01-01", "2022-12-31"),
}


def run_experiment(spec: ExperimentSpec, outputs_dir: Path) -> None:
    charts_dir = outputs_dir / "charts"
    tables_dir = outputs_dir / "tables"
    weights_dir = outputs_dir / "weights"
    appendix_dir = outputs_dir / "appendix"
    for path in [charts_dir, tables_dir, weights_dir, appendix_dir]:
        path.mkdir(parents=True, exist_ok=True)
    (outputs_dir / "experiment_config.json").write_text(json.dumps(asdict(spec), indent=2), encoding="utf-8")

    print("Loading local adjusted close data...")
    market = prepare_market_data(DATA_PATH, ASSETS, VIX_PATH)
    market.prices_8.to_csv(tables_dir / "aligned_8_etf_prices.csv")
    market.prices_7.to_csv(tables_dir / "optional_7_etf_prices.csv")
    if market.vix is None:
        raise FileNotFoundError(f"VIX data not found at {VIX_PATH}. Run download_vix.py first.")
    regime_table = compute_regime_table(market.prices_8, market.vix, model=REGIME_MODEL)
    regime_table.to_csv(tables_dir / "daily_regime_table.csv")
    print(
        f"8-ETF aligned prices: {market.prices_8.index.min().date()} to {market.prices_8.index.max().date()}"
    )
    print(f"8-ETF simple returns shape: {market.simple_returns.shape}")

    print("Generating distribution diagnostics...")
    generate_diagnostics(market.log_returns, tables_dir, charts_dir)

    print("Running rolling out-of-sample backtest...")
    result = run_backtest(
        market.simple_returns,
        estimation_window=spec.estimation_window,
        n_scenarios=spec.n_scenarios,
        alpha=spec.cvar_alpha,
        lambda_l2=spec.lambda_l2,
        weight_cap=spec.weight_cap,
        turnover_cap=spec.turnover_cap,
        scenario_horizon=spec.scenario_horizon_days,
        t_copula_nu=spec.t_copula_nu,
        core_bond_group_cap=spec.bond_group_cap,
        regime_table=regime_table,
        regime_model=REGIME_MODEL,
        random_seed=spec.random_seed,
    )

    print("Saving returns, weights, metrics, and charts...")
    result.strategy_returns.to_csv(tables_dir / "strategy_daily_returns.csv")
    result.realized_turnover.to_csv(tables_dir / "realized_monthly_turnover.csv")
    result.solver_status.to_csv(tables_dir / "solver_status.csv")
    result.rebalance_regimes.to_csv(tables_dir / "rebalance_regimes.csv")
    for strategy, weights in result.weights.items():
        safe_name = strategy.lower().replace(" ", "_").replace("-", "_")
        weights.to_csv(weights_dir / f"{safe_name}_target_weights.csv")
        result.pretrade_weights[strategy].to_csv(weights_dir / f"{safe_name}_pretrade_weights.csv")

    full_metrics = performance_metrics(result.strategy_returns, result.weights, result.realized_turnover)
    full_metrics.to_csv(tables_dir / "full_sample_performance.csv")

    presentation_table = full_metrics.loc[
        ["Equal Weight", "Minimum Variance", "Gaussian-Copula CVaR", "t-Copula CVaR"],
        [
            "cumulative_return",
            "annualized_return",
            "annualized_volatility",
            "sharpe_ratio",
            "max_drawdown",
            "historical_cvar_95",
        ],
    ].copy()
    presentation_table.index = ["Equal Weight", "MinVar", "Gaussian-CVaR", "t-Copula CVaR"]
    presentation_table.to_csv(tables_dir / "main_oos_performance_ppt_table.csv", index_label="Strategy")

    crisis_table = crisis_metrics(result.strategy_returns, CRISIS_PERIODS)
    crisis_table.to_csv(tables_dir / "crisis_period_performance.csv")

    average_weights = pd.DataFrame(
        {strategy: weights.mean() for strategy, weights in result.weights.items()}
    ).T
    average_weights.to_csv(tables_dir / "average_weights.csv")

    regime_weights = result.weights["Regime-aware Stressed t-Copula CVaR"]
    cash_summary = pd.DataFrame(
        {
            "average_cash_weight": [regime_weights.get("CASH", pd.Series(dtype=float)).mean()],
            "stress_months": [(result.rebalance_regimes["Regime"] == "Stress").sum()],
            "rebalance_months": [len(result.rebalance_regimes)],
        }
    )
    cash_summary.to_csv(tables_dir / "regime_cash_summary.csv", index=False)

    main_chart_strategies = [
        "Equal Weight",
        "Minimum Variance",
        "Gaussian-Copula CVaR",
        "t-Copula CVaR",
    ]
    save_performance_charts(result.strategy_returns, charts_dir, strategies=main_chart_strategies)
    save_t_copula_weights(result.weights["t-Copula CVaR"], charts_dir)
    save_rolling_weights(
        result.weights["Regime-aware Stressed t-Copula CVaR"],
        appendix_dir,
        "appendix_regime_overlay_rolling_weights.png",
        "Appendix: Regime Overlay Rolling Weights",
    )
    save_regime_timeline(result.rebalance_regimes, appendix_dir)
    save_vix_regime_overlay(regime_table, appendix_dir)
    appendix_metrics = pd.concat(
        [
            full_metrics.loc[["Regime-aware Stressed t-Copula CVaR"]].assign(section="full_sample"),
            crisis_table.xs("Regime-aware Stressed t-Copula CVaR", level="strategy").assign(
                section="crisis_period"
            ),
        ]
    )
    appendix_metrics.to_csv(appendix_dir / "appendix_regime_overlay_metrics.csv")
    save_regime_appendix_charts(
        result.strategy_returns,
        result.weights["Regime-aware Stressed t-Copula CVaR"],
        result.rebalance_regimes,
        crisis_table,
        appendix_dir,
    )

    print("Done.")
    print(f"Experiment: {spec.name}")
    print(f"Key table: {tables_dir / 'full_sample_performance.csv'}")
    print(f"Key chart: {charts_dir / 'cumulative_return_curves.png'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a traceable Copula-CVaR experiment.")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), default="code_current")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. Defaults to outputs/ for code_current and "
            "outputs/experiments/<name>/ otherwise."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = EXPERIMENTS[args.experiment]
    if args.output_dir is not None:
        outputs_dir = args.output_dir.resolve()
    elif spec.name == "code_current":
        outputs_dir = PROJECT_ROOT / "outputs"
    else:
        outputs_dir = PROJECT_ROOT / "outputs" / "experiments" / spec.name
    run_experiment(spec, outputs_dir)


if __name__ == "__main__":
    main()
