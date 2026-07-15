from __future__ import annotations

import pandas as pd

REGIME_TO_CODE = {"Normal": 0, "Caution": 1, "Stress": 2}


def compute_regime_table(
    prices: pd.DataFrame, vix: pd.Series, model: str = "ma200_persistence"
) -> pd.DataFrame:
    """Simple ex-ante regime detector using only current and past observations."""
    aligned_vix = vix.reindex(prices.index).ffill()
    returns = prices.pct_change(fill_method=None)
    table = pd.DataFrame(index=prices.index)
    table["VIX"] = aligned_vix
    table["regime_model"] = model

    if model == "fast_defensive":
        table["vix_level_signal"] = aligned_vix > 25.0
        table["vix_jump_signal"] = aligned_vix / aligned_vix.rolling(20, min_periods=20).mean() > 1.15
        table["spy_21d_selloff_signal"] = prices["SPY"].pct_change(21, fill_method=None) < -0.03
        table["spy_63d_down_signal"] = prices["SPY"].pct_change(63, fill_method=None) < 0.0
        table["tlt_63d_down_signal"] = prices["TLT"].pct_change(63, fill_method=None) < 0.0
        table["spy_tlt_positive_corr_signal"] = (
            returns["SPY"].rolling(60, min_periods=60).corr(returns["TLT"]) > 0.0
        )
        table["stock_bond_pain_signal"] = (prices["SPY"].pct_change(21, fill_method=None) < 0.0) & (
            prices["TLT"].pct_change(21, fill_method=None) < 0.0
        )
        signal_cols = [
            "vix_level_signal",
            "vix_jump_signal",
            "spy_21d_selloff_signal",
            "spy_63d_down_signal",
            "tlt_63d_down_signal",
            "spy_tlt_positive_corr_signal",
            "stock_bond_pain_signal",
        ]
        table[signal_cols] = table[signal_cols].fillna(False)
        table["RiskScore"] = table[signal_cols].sum(axis=1).astype(int)
        table["Regime"] = "Normal"
        table.loc[table["RiskScore"].between(2, 3), "Regime"] = "Caution"
        table.loc[table["RiskScore"] >= 4, "Regime"] = "Stress"
        hard_stress = (table["vix_level_signal"] & table["spy_21d_selloff_signal"]) | (
            table["spy_63d_down_signal"]
            & table["tlt_63d_down_signal"]
            & table["spy_tlt_positive_corr_signal"]
        )
        table.loc[hard_stress, "Regime"] = "Stress"
    elif model == "ma200_persistence":
        table["vix_level_signal"] = aligned_vix > 25.0
        table["vix_trend_signal"] = aligned_vix > aligned_vix.rolling(60, min_periods=60).mean()
        table["spy_trend_signal"] = prices["SPY"] < prices["SPY"].rolling(200, min_periods=200).mean()
        table["tlt_trend_signal"] = prices["TLT"] < prices["TLT"].rolling(200, min_periods=200).mean()
        signal_cols = [
            "vix_level_signal",
            "vix_trend_signal",
            "spy_trend_signal",
            "tlt_trend_signal",
        ]
        table[signal_cols] = table[signal_cols].fillna(False)
        table["RiskScore"] = table[signal_cols].sum(axis=1).astype(int)
        table["Regime"] = "Normal"
        table.loc[table["RiskScore"] == 2, "Regime"] = "Caution"
        table.loc[table["RiskScore"] >= 3, "Regime"] = "Stress"
    else:
        raise ValueError(f"Unknown regime model: {model}")
    table["RegimeCode"] = table["Regime"].map(REGIME_TO_CODE)
    return table


def monthly_regime_from_persistence(
    regime_table: pd.DataFrame, rebalance_date: pd.Timestamp, lookback: int = 10
) -> dict:
    """Convert daily regimes into one rebalance regime using a short persistence filter."""
    recent = regime_table.loc[:rebalance_date].tail(lookback)
    stress_days = int((recent["Regime"] == "Stress").sum())
    caution_or_stress_days = int(recent["Regime"].isin(["Caution", "Stress"]).sum())
    if stress_days >= 3:
        monthly_regime = "Stress"
    elif caution_or_stress_days >= 4:
        monthly_regime = "Caution"
    else:
        monthly_regime = "Normal"

    return {
        "daily_risk_score_on_rebalance_date": int(regime_table.loc[rebalance_date, "RiskScore"]),
        "avg_risk_score_last_10d": float(recent["RiskScore"].mean()),
        "stress_days_last_10d": stress_days,
        "caution_or_stress_days_last_10d": caution_or_stress_days,
        "monthly_regime": monthly_regime,
    }


def regime_parameters(regime: str, model: str = "ma200_persistence") -> dict[str, float]:
    if model == "fast_defensive":
        if regime == "Stress":
            return {"nu": 3, "stress_gamma": 0.7, "cash_weight": 0.30}
        if regime == "Caution":
            return {"nu": 4, "stress_gamma": 0.3, "cash_weight": 0.10}
        return {"nu": 6, "stress_gamma": 0.0, "cash_weight": 0.0}

    if regime == "Stress":
        return {"nu": 3, "stress_gamma": 0.6, "cash_weight": 0.20}
    if regime == "Caution":
        return {"nu": 4, "stress_gamma": 0.3, "cash_weight": 0.0}
    return {"nu": 6, "stress_gamma": 0.0, "cash_weight": 0.0}
