from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf


TICKER = "^VIX"
START = "2005-01-01"
END_EXCLUSIVE = "2026-01-01"
OUT_DIR = Path("data")
OUT_CSV = OUT_DIR / "vix_daily_close_2005_2025.csv"
OUT_META = OUT_DIR / "vix_daily_close_2005_2025_metadata.txt"


def download_with_yfinance() -> pd.Series:
    data = yf.download(
        TICKER,
        start=START,
        end=END_EXCLUSIVE,
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if data.empty:
        return pd.Series(dtype="float64", name="VIX")
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.name = "VIX"
    return close


def download_with_yahoo_chart() -> pd.Series:
    period1 = int(pd.Timestamp(START, tz="UTC").timestamp())
    period2 = int(pd.Timestamp(END_EXCLUSIVE, tz="UTC").timestamp())
    response = requests.get(
        "https://query2.finance.yahoo.com/v8/finance/chart/%5EVIX",
        params={"period1": period1, "period2": period2, "interval": "1d", "events": "history"},
        timeout=30,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    response.raise_for_status()
    result = response.json()["chart"]["result"][0]
    index = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(None).normalize()
    close = result["indicators"]["quote"][0]["close"]
    return pd.Series(close, index=index, name="VIX", dtype="float64")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    method = "yfinance.download Close"
    vix = download_with_yfinance()
    if vix.empty:
        method = "Yahoo chart API close fallback after yfinance returned empty data"
        vix = download_with_yahoo_chart()
    vix = vix.dropna().sort_index()
    vix.to_frame().to_csv(OUT_CSV, index_label="Date")
    meta = {
        "ticker": TICKER,
        "start": START,
        "end_exclusive": END_EXCLUSIVE,
        "saved_field": "Close",
        "actual_method": method,
        "yfinance_version": yf.__version__,
        "rows": int(len(vix)),
        "first_date": str(vix.index.min().date()),
        "last_date": str(vix.index.max().date()),
    }
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved: {OUT_CSV}")
    print(f"method: {method}")
    print(f"shape: {vix.shape}")
    print(f"first_date: {meta['first_date']}")
    print(f"last_date: {meta['last_date']}")


if __name__ == "__main__":
    main()
