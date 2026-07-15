from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from copula_scenarios import (
    kendall_to_copula_corr,
    stressed_correlation,
    t_copula_lower_tail_dependence,
)
from metrics import TRADING_DAYS


def summary_statistics(log_returns: pd.DataFrame) -> pd.DataFrame:
    simple = np.expm1(log_returns)
    ann_ret = simple.mean() * TRADING_DAYS
    ann_vol = simple.std() * np.sqrt(TRADING_DAYS)
    return pd.DataFrame(
        {
            "annualized_return": ann_ret,
            "annualized_volatility": ann_vol,
            "sharpe": ann_ret / ann_vol,
            "skewness": simple.skew(),
            "excess_kurtosis": simple.kurtosis(),
        }
    )


def save_heatmap(matrix: pd.DataFrame, title: str, path: Path) -> None:
    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="vlag", center=0.0, square=True)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def empirical_lower_tail_coexceedance(simple_returns: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """P(asset j is in its lower alpha tail | asset i is in its lower alpha tail)."""
    thresholds = simple_returns.quantile(alpha)
    hits = simple_returns.le(thresholds)
    matrix = pd.DataFrame(index=simple_returns.columns, columns=simple_returns.columns, dtype=float)
    for row_asset in simple_returns.columns:
        row_hits = hits[row_asset]
        denominator = row_hits.sum()
        for col_asset in simple_returns.columns:
            matrix.loc[row_asset, col_asset] = (row_hits & hits[col_asset]).sum() / denominator
    return matrix


def save_spy_cocrash_bar_chart(lower_tail: pd.DataFrame, charts_dir: Path) -> None:
    """Bar chart for P(asset is in worst 5% days | SPY is in worst 5% days)."""
    values = lower_tail.loc["SPY"].drop("SPY").sort_values(ascending=True)
    colors = [
        "#6B4E2E",
        "#8A5A24",
        "#A66A1F",
        "#BF7F22",
        "#D7982F",
        "#E4B04A",
        "#F0C96A",
    ]

    plt.figure(figsize=(9, 5.2))
    bars = plt.barh(
        values.index, values * 100.0, color=colors[: len(values)], edgecolor="#5A3A1B", linewidth=0.8
    )
    plt.title("Conditional Co-Crash Probability Relative to SPY", fontweight="bold")
    plt.xlabel("Probability that asset is also in its worst 5% days")
    plt.xlim(0, max(75, values.max() * 115))
    plt.grid(axis="x", linestyle="--", alpha=0.35, color="#9A7A4C")
    plt.gca().set_axisbelow(True)
    for bar, value in zip(bars, values, strict=True):
        plt.text(
            bar.get_width() + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{value * 100:.1f}%",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color="#3B2A18",
        )
    plt.figtext(
        0.5,
        0.01,
        "Question answered: when SPY crashes, which assets crash with it?",
        ha="center",
        fontsize=10,
        style="italic",
        color="#5A3A1B",
    )
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.savefig(charts_dir / "spy_conditional_cocrash_bar_brown_yellow.png", dpi=180)
    plt.close()


def generate_diagnostics(log_returns: pd.DataFrame, tables_dir: Path, charts_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    stats_table = summary_statistics(log_returns)
    stats_table.to_csv(tables_dir / "asset_summary_statistics.csv")

    simple_returns = np.expm1(log_returns)
    pearson = simple_returns.corr(method="pearson")
    kendall = simple_returns.corr(method="kendall")
    pearson.to_csv(tables_dir / "pearson_correlation.csv")
    kendall.to_csv(tables_dir / "kendall_tau_correlation.csv")
    save_heatmap(pearson, "Pearson Correlation", charts_dir / "pearson_correlation_heatmap.png")
    save_heatmap(kendall, "Kendall Tau Correlation", charts_dir / "kendall_tau_heatmap.png")

    lower_tail = empirical_lower_tail_coexceedance(simple_returns, alpha=0.05)
    lower_tail.to_csv(tables_dir / "lower_tail_coexceedance.csv")
    save_heatmap(
        lower_tail,
        "Empirical Lower-Tail Co-Exceedance",
        charts_dir / "lower_tail_coexceedance_heatmap.png",
    )
    save_spy_cocrash_bar_chart(lower_tail, charts_dir)

    base_corr, _ = kendall_to_copula_corr(simple_returns)
    normal_tail = pd.DataFrame(
        t_copula_lower_tail_dependence(base_corr, nu=6),
        index=simple_returns.columns,
        columns=simple_returns.columns,
    )
    stressed_tail = pd.DataFrame(
        t_copula_lower_tail_dependence(stressed_correlation(base_corr), nu=4),
        index=simple_returns.columns,
        columns=simple_returns.columns,
    )
    normal_tail.to_csv(tables_dir / "t_copula_tail_dependence_nu6.csv")
    stressed_tail.to_csv(tables_dir / "stressed_t_copula_tail_dependence_nu4.csv")
    save_heatmap(
        normal_tail,
        "t-Copula Lower-Tail Dependence (nu=6)",
        charts_dir / "t_copula_tail_dependence_heatmap.png",
    )
    save_heatmap(
        stressed_tail,
        "Stressed t-Copula Lower-Tail Dependence (nu=4)",
        charts_dir / "stressed_t_copula_tail_dependence_heatmap.png",
    )

    spy = simple_returns["SPY"].dropna()
    x = np.linspace(spy.min(), spy.max(), 300)
    plt.figure(figsize=(8, 5))
    plt.hist(spy, bins=70, density=True, alpha=0.65, label="SPY daily returns")
    plt.plot(x, stats.norm.pdf(x, spy.mean(), spy.std()), color="black", lw=2, label="Normal fit")
    plt.title("SPY Return Histogram vs Normal")
    plt.legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "spy_histogram_normal.png", dpi=160)
    plt.close()

    plt.figure(figsize=(6, 6))
    stats.probplot(spy, dist="norm", plot=plt)
    plt.title("SPY Return QQ Plot")
    plt.tight_layout()
    plt.savefig(charts_dir / "spy_qq_plot.png", dpi=160)
    plt.close()
