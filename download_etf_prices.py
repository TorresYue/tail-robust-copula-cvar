from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf


TICKERS = ["SPY", "EFA", "EEM", "TLT", "LQD", "GLD", "VNQ", "DBC"]
START = "2005-01-01"
END_EXCLUSIVE = "2026-01-01"
OUT_DIR = Path("data")
OUT_CSV = OUT_DIR / "etf_daily_adjusted_close_2005_2025.csv"
OUT_META = OUT_DIR / "etf_daily_adjusted_close_2005_2025_metadata.txt"


def download_with_yfinance() -> pd.DataFrame:
    data = yf.download(
        TICKERS,
        start=START,
        end=END_EXCLUSIVE,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="column",
    )
    if data.empty:
        return pd.DataFrame(columns=TICKERS)

    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"]
    else:
        close = data[["Close"]].rename(columns={"Close": TICKERS[0]})
    return close.reindex(columns=TICKERS)


def download_adjclose_from_yahoo_chart(ticker: str) -> pd.Series:
    period1 = int(pd.Timestamp(START, tz="UTC").timestamp())
    period2 = int(pd.Timestamp(END_EXCLUSIVE, tz="UTC").timestamp())
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"
    params = {
        "period1": period1,
        "period2": period2,
        "interval": "1d",
        "events": "history",
    }
    response = requests.get(
        url,
        params=params,
        timeout=30,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    response.raise_for_status()
    payload = response.json()
    result = payload["chart"]["result"][0]
    timestamps = result["timestamp"]
    adjclose = result["indicators"]["adjclose"][0]["adjclose"]
    index = pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(None).normalize()
    return pd.Series(adjclose, index=index, name=ticker, dtype="float64")


def download_with_yahoo_chart() -> pd.DataFrame:
    series = [download_adjclose_from_yahoo_chart(ticker) for ticker in TICKERS]
    prices = pd.concat(series, axis=1).sort_index()
    return prices.reindex(columns=TICKERS)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    method = "yfinance.download(auto_adjust=True)"
    prices = download_with_yfinance()

    if prices.empty:
        method = "Yahoo chart API adjclose fallback after yfinance returned empty data"
        prices = download_with_yahoo_chart()

    prices.to_csv(OUT_CSV, index_label="Date")

    metadata = {
        "tickers": TICKERS,
        "start": START,
        "end_exclusive": END_EXCLUSIVE,
        "interval": "1d",
        "saved_field": "adjusted close",
        "primary_method": "yfinance.download(auto_adjust=True), Close column",
        "actual_method": method,
        "yfinance_version": yf.__version__,
        "rows": int(len(prices)),
        "first_date": None if prices.empty else str(prices.index.min().date()),
        "last_date": None if prices.empty else str(prices.index.max().date()),
        "missing_by_ticker": {ticker: int(prices[ticker].isna().sum()) for ticker in TICKERS},
    }
    OUT_META.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"saved: {OUT_CSV}")
    print(f"method: {method}")
    print(f"shape: {prices.shape}")
    print(f"first_date: {metadata['first_date']}")
    print(f"last_date: {metadata['last_date']}")
    print("missing_by_ticker:")
    for ticker, missing in metadata["missing_by_ticker"].items():
        print(f"  {ticker}: {missing}")


if __name__ == "__main__":
    main()
