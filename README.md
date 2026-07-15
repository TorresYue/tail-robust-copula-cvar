# Tail-Robust Multi-Asset Portfolio Optimization with Copula Scenario Generation and CVaR Optimization

This course project asks whether a tail-aware CVaR optimizer using heavy-tailed copula scenarios can reduce crisis drawdowns and tail losses relative to traditional allocation methods.

## Data

The project reads local adjusted close prices from `data/etf_daily_adjusted_close_2005_2025.csv` for SPY, EFA, EEM, TLT, LQD, GLD, VNQ, and DBC. The default dataset aligns all 8 ETFs and starts when DBC has valid data, 2006-02-06. An optional 7-ETF aligned dataset excluding DBC is also saved for reference.

Daily simple returns are used for portfolio backtesting. Daily log returns are used for distribution diagnostics. Crisis outliers are intentionally kept.

## Strategies

The rolling out-of-sample backtest compares:

1. Equal Weight
2. Minimum Variance with Ledoit-Wolf covariance
3. Gaussian-Copula CVaR
4. t-Copula CVaR with configurable `nu`, default `nu = 6`
5. Regime-aware Stressed t-Copula CVaR

The main no-regime strategy is the t-Copula CVaR portfolio. The extended defensive strategy is the Regime-aware Stressed t-Copula CVaR portfolio.

## Method

CVaR optimization needs a scenario matrix because it optimizes the average of the worst portfolio losses rather than only mean and variance. To match the monthly holding period, CVaR scenarios are 21-day compounded return vectors.

The copula methods first transform each asset's rolling returns into rank-based pseudo-observations, estimate Kendall's tau, convert it to a copula correlation matrix, and then simulate 21 daily return vectors per path before compounding each path into one monthly scenario. This keeps the marginal return shapes observed in the data while allowing simulated joint scenarios.

The Gaussian copula is useful as a benchmark with normal dependence. The t-copula is the tail-aware version because its heavy-tailed dependence can generate more joint stress scenarios.

The regime-aware strategy adds a simple defensive overlay. Copula-CVaR does not predict crises by itself, so the regime detector uses only current and past VIX, SPY trend, TLT trend, and stock-bond stress information. Regime is monitored daily, but portfolio decisions are monthly. To avoid single-day noise, the rebalance regime is based on a 10-day persistence filter. Normal, Caution, and Stress regimes change the t-copula degrees of freedom and the amount of shrinkage toward a high-correlation stress matrix. The current `fast_defensive` preset uses 0% cash in Normal, 10% in Caution, and 30% in Stress. To restore the previous slower MA200-only version, change `REGIME_MODEL` in `src/main.py` from `"fast_defensive"` to `"ma200_persistence"`.

The regime-aware optimizer also uses simple diversification constraints: each risky ETF is capped at 25%, and TLT + LQD together are capped at 45%. These constraints help prevent the optimizer from over-concentrating in a few historically defensive ETFs.

The expected trade-off is that t-Copula CVaR may sacrifice upside or Sharpe ratio, but it aims to reduce tail loss and crisis drawdown.

## Run

```bash
python src/main.py
```

Outputs are saved under:

- `outputs/charts/`
- `outputs/tables/`
- `outputs/weights/`

Key outputs include cumulative return curves, drawdown curves, t-Copula rolling weights, correlation heatmaps, SPY histogram and QQ plot, full-sample performance, and crisis-period performance. The main comparison charts exclude the regime overlay so the core no-regime project results stay clean.

Regime-aware outputs are saved as optional appendix material under `outputs/appendix/`, with a regime overlay growth/drawdown chart, cash timeline, crisis drawdown comparison, and compact metrics table.
