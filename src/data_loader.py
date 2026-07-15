from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = ["SPY", "EFA", "EEM", "TLT", "LQD", "GLD", "VNQ", "DBC"]


@dataclass
class MarketData:
    prices_8: pd.DataFrame
    prices_7: pd.DataFrame
    vix: pd.Series | None
    simple_returns: pd.DataFrame
    log_returns: pd.DataFrame


def load_adjusted_close(csv_path: Path, assets: list[str] | None = None) -> pd.DataFrame:
    """Load local adjusted close data after inspecting a simple Date + ticker CSV shape."""
    assets = assets or ASSETS
    raw = pd.read_csv(csv_path)
    if "Date" not in raw.columns:
        raise ValueError(f"Expected a Date column in {csv_path}. Found columns: {list(raw.columns)}")

    prices = raw.copy()
    prices["Date"] = pd.to_datetime(prices["Date"])
    prices = prices.set_index("Date").sort_index()

    missing_assets = [asset for asset in assets if asset not in prices.columns]
    if missing_assets:
        raise ValueError(f"Missing expected asset columns: {missing_assets}")

    prices = prices[assets].apply(pd.to_numeric, errors="coerce")
    prices = prices.loc[~prices.index.duplicated(keep="first")]
    return prices


def load_vix_close(csv_path: Path) -> pd.Series:
    raw = pd.read_csv(csv_path)
    if "Date" not in raw.columns or "VIX" not in raw.columns:
        raise ValueError(f"Expected Date and VIX columns in {csv_path}. Found columns: {list(raw.columns)}")
    vix = raw.copy()
    vix["Date"] = pd.to_datetime(vix["Date"])
    return pd.to_numeric(vix.set_index("Date").sort_index()["VIX"], errors="coerce").dropna()


def prepare_market_data(
    csv_path: Path, assets: list[str] | None = None, vix_path: Path | None = None
) -> MarketData:
    assets = assets or ASSETS
    prices = load_adjusted_close(csv_path, assets)

    # Main dataset aligns all 8 ETFs and naturally starts when DBC has valid data.
    prices_8 = prices[assets].dropna(how="any")

    # Optional 7-ETF dataset preserves the 2005 start by excluding DBC.
    assets_7 = [asset for asset in assets if asset != "DBC"]
    prices_7 = prices[assets_7].dropna(how="any")
    vix = None
    if vix_path is not None and vix_path.exists():
        vix = load_vix_close(vix_path).reindex(prices_8.index).ffill()

    simple_returns = prices_8.pct_change(fill_method=None).dropna(how="any")
    log_returns = np.log(prices_8 / prices_8.shift(1)).dropna(how="any")
    if vix is not None:
        vix = vix.reindex(simple_returns.index).ffill()

    return MarketData(
        prices_8=prices_8,
        prices_7=prices_7,
        vix=vix,
        simple_returns=simple_returns,
        log_returns=log_returns,
    )
