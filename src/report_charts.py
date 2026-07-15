from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import ListedColormap

from metrics import drawdown_series


def save_performance_charts(
    strategy_returns: pd.DataFrame, charts_dir: Path, strategies: list[str] | None = None
) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)
    if strategies is not None:
        strategy_returns = strategy_returns[strategies]

    cumulative = (1.0 + strategy_returns).cumprod()
    plt.figure(figsize=(10, 6))
    for col in cumulative.columns:
        plt.plot(cumulative.index, cumulative[col], label=col, linewidth=1.7)
    plt.title("Out-of-Sample Cumulative Return")
    plt.ylabel("Growth of $1")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(charts_dir / "cumulative_return_curves.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 6))
    for col in strategy_returns.columns:
        plt.plot(strategy_returns.index, drawdown_series(strategy_returns[col]), label=col, linewidth=1.5)
    plt.title("Out-of-Sample Drawdowns")
    plt.ylabel("Drawdown")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(charts_dir / "drawdown_curves.png", dpi=160)
    plt.close()


def save_rolling_weights(weights: pd.DataFrame, charts_dir: Path, filename: str, title: str) -> None:
    if weights.empty:
        return
    plt.figure(figsize=(10, 6))
    plt.stackplot(weights.index, [weights[col] for col in weights.columns], labels=weights.columns)
    plt.title(title)
    plt.ylabel("Portfolio Weight")
    plt.ylim(0, 1)
    plt.legend(loc="upper left", ncol=4, fontsize=8)
    plt.tight_layout()
    plt.savefig(charts_dir / filename, dpi=160)
    plt.close()


def save_t_copula_weights(weights: pd.DataFrame, charts_dir: Path) -> None:
    save_rolling_weights(
        weights, charts_dir, "t_copula_cvar_rolling_weights.png", "t-Copula CVaR Rolling Weights"
    )


def save_regime_timeline(regime_table: pd.DataFrame, charts_dir: Path) -> None:
    if regime_table.empty:
        return
    regime_col = "monthly_regime" if "monthly_regime" in regime_table.columns else "Regime"
    code_series = regime_table[regime_col].map({"Normal": 0, "Caution": 1, "Stress": 2})
    colors = ListedColormap(["#4C78A8", "#F2A541", "#C44E52"])
    plt.figure(figsize=(11, 2.6))
    plt.scatter(
        regime_table.index,
        [1] * len(regime_table),
        c=code_series,
        cmap=colors,
        marker="s",
        s=26 if regime_col == "monthly_regime" else 8,
        linewidths=0,
    )
    plt.yticks([])
    title = "Monthly Rebalance Regime Timeline" if regime_col == "monthly_regime" else "Risk Regime Timeline"
    plt.title(title)
    handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#4C78A8", markersize=8, label="Normal"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#F2A541", markersize=8, label="Caution"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#C44E52", markersize=8, label="Stress"),
    ]
    plt.legend(handles=handles, loc="upper center", ncol=3, frameon=False)
    plt.tight_layout()
    plt.savefig(charts_dir / "regime_timeline.png", dpi=160)
    plt.close()


def save_vix_regime_overlay(regime_table: pd.DataFrame, charts_dir: Path) -> None:
    if regime_table.empty or "VIX" not in regime_table.columns:
        return
    plt.figure(figsize=(11, 5))
    plt.plot(regime_table.index, regime_table["VIX"], color="black", linewidth=1.2, label="VIX")
    stress = regime_table["Regime"] == "Stress"
    caution = regime_table["Regime"] == "Caution"
    plt.fill_between(
        regime_table.index, 0, regime_table["VIX"].max() * 1.05, where=caution, color="#F2A541", alpha=0.18
    )
    plt.fill_between(
        regime_table.index, 0, regime_table["VIX"].max() * 1.05, where=stress, color="#C44E52", alpha=0.20
    )
    plt.axhline(25, color="gray", linestyle="--", linewidth=1, label="VIX 25")
    plt.title("VIX with Regime Overlay")
    plt.ylabel("VIX")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(charts_dir / "vix_regime_overlay.png", dpi=160)
    plt.close()


def save_regime_appendix_charts(
    strategy_returns: pd.DataFrame,
    regime_weights: pd.DataFrame,
    rebalance_regimes: pd.DataFrame,
    crisis_table: pd.DataFrame,
    appendix_dir: Path,
) -> None:
    appendix_dir.mkdir(parents=True, exist_ok=True)
    strategy = "Regime-aware Stressed t-Copula CVaR"
    if strategy not in strategy_returns.columns:
        return

    returns = strategy_returns[strategy]
    cumulative = (1.0 + returns).cumprod()
    drawdown = drawdown_series(returns)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(cumulative.index, cumulative, color="#2F6B4F", linewidth=1.8)
    axes[0].set_title("Appendix: Regime Overlay Growth of $1")
    axes[0].set_ylabel("Growth")
    axes[1].fill_between(drawdown.index, drawdown, 0, color="#C44E52", alpha=0.35)
    axes[1].plot(drawdown.index, drawdown, color="#9B2D30", linewidth=1.0)
    axes[1].set_title("Drawdown")
    axes[1].set_ylabel("Drawdown")
    plt.tight_layout()
    plt.savefig(appendix_dir / "appendix_regime_overlay_growth_drawdown.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    code_series = rebalance_regimes["monthly_regime"].map({"Normal": 0, "Caution": 1, "Stress": 2})
    axes[0].scatter(
        rebalance_regimes.index,
        code_series,
        c=code_series,
        cmap=ListedColormap(["#4C78A8", "#F2A541", "#C44E52"]),
        s=22,
    )
    axes[0].set_yticks([0, 1, 2], ["Normal", "Caution", "Stress"])
    axes[0].set_title("Monthly Regime Used by Overlay")
    if "CASH" in regime_weights.columns:
        axes[1].step(
            regime_weights.index, regime_weights["CASH"], where="post", color="#333333", linewidth=1.5
        )
    axes[1].set_ylim(0, max(0.35, regime_weights.get("CASH", pd.Series([0])).max() + 0.05))
    axes[1].set_title("Cash Overlay")
    axes[1].set_ylabel("Cash weight")
    plt.tight_layout()
    plt.savefig(appendix_dir / "appendix_regime_cash_timeline.png", dpi=160)
    plt.close()

    crisis = crisis_table.reset_index()
    pivot = crisis[crisis["strategy"].isin(["Minimum Variance", "t-Copula CVaR", strategy])].pivot(
        index="period", columns="strategy", values="max_drawdown"
    )
    ax = pivot.plot(kind="bar", figsize=(9, 4), color=["#4C78A8", "#72B7B2", "#2F6B4F"])
    ax.set_title("Appendix: Crisis Max Drawdown")
    ax.set_ylabel("Max drawdown")
    ax.axhline(0, color="black", linewidth=0.8)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(appendix_dir / "appendix_crisis_max_drawdown.png", dpi=160)
    plt.close()
