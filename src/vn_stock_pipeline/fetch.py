import argparse
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

from vn_stock_pipeline.storage import create_tables, get_engine, save_prices
from vn_stock_pipeline.validate import validate

COLUMNS = ["ticker", "date", "open", "high", "low", "close", "volume"]


def fetch_prices(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Return one row per trading day, with both `start` and `end` included.

    Raise ValueError if Yahoo Finance returns no data.
    """
    raw = yf.Ticker(f"{ticker}.VN").history(
        start=start,
        end=end + timedelta(days=1),  # yfinance does not include the `end` day
        interval="1d",
        auto_adjust=False,
    )
    if raw.empty:
        raise ValueError(f"no data for {ticker} from {start} to {end}")

    prices = raw.reset_index().rename(columns=str.lower)
    prices["ticker"] = ticker
    prices["date"] = prices["date"].dt.date
    return prices[COLUMNS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch daily prices of Vietnamese stocks")
    parser.add_argument("tickers", nargs="+", help="one or more tickers, e.g. FPT VNM")
    parser.add_argument("--start", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument(
        "--end", type=date.fromisoformat, default=date.today(), help="YYYY-MM-DD, default: today"
    )
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("--start must not be after --end")
    return args


def main() -> None:
    args = parse_args()
    engine = get_engine()
    create_tables(engine)
    for ticker in [name.upper() for name in args.tickers]:
        try:
            prices = fetch_prices(ticker, args.start, args.end)
        except ValueError as error:
            print(f"SKIP: {error}")
            continue

        issues = validate(prices)
        for issue in issues:
            print(f"{issue.level.upper()}: {ticker} {issue.day} {issue.rule}: {issue.detail}")
        if any(issue.level == "error" for issue in issues):
            print(f"SKIP: {ticker} has errors, nothing was saved")
            continue

        count = save_prices(engine, prices)
        print(f"SAVED: {count} rows for {ticker}")


if __name__ == "__main__":
    main()
