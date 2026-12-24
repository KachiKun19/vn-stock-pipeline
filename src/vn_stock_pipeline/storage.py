"""Save and load daily prices. Uses SQLite unless DATABASE_URL is set."""

import os
from datetime import date
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, create_engine, text

DATA_DIR = Path("data")
DEFAULT_URL = "sqlite:///data/prices.db"

CREATE_TICKERS = text("""
    CREATE TABLE IF NOT EXISTS tickers (
        ticker VARCHAR(10) PRIMARY KEY
    )
""")

CREATE_DAILY_PRICES = text("""
    CREATE TABLE IF NOT EXISTS daily_prices (
        ticker VARCHAR(10) NOT NULL REFERENCES tickers (ticker),
        date DATE NOT NULL,
        open DOUBLE PRECISION NOT NULL,
        high DOUBLE PRECISION NOT NULL,
        low DOUBLE PRECISION NOT NULL,
        close DOUBLE PRECISION NOT NULL,
        volume BIGINT NOT NULL,
        PRIMARY KEY (ticker, date)
    )
""")

INSERT_TICKER = text("""
    INSERT INTO tickers (ticker) VALUES (:ticker)
    ON CONFLICT (ticker) DO NOTHING
""")

UPSERT_PRICE = text("""
    INSERT INTO daily_prices (ticker, date, open, high, low, close, volume)
    VALUES (:ticker, :date, :open, :high, :low, :close, :volume)
    ON CONFLICT (ticker, date) DO UPDATE SET
        open = excluded.open,
        high = excluded.high,
        low = excluded.low,
        close = excluded.close,
        volume = excluded.volume
""")


def get_engine(url: str | None = None) -> Engine:
    """Connect to `url`, else to DATABASE_URL, else to the local SQLite file."""
    url = url or os.getenv("DATABASE_URL")
    if not url:
        DATA_DIR.mkdir(exist_ok=True)  # SQLite cannot create missing folders
        url = DEFAULT_URL
    return create_engine(url)


def create_tables(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(CREATE_TICKERS)
        conn.execute(CREATE_DAILY_PRICES)


def save_prices(engine: Engine, prices: pd.DataFrame) -> int:
    """Insert new rows, update existing ones, and return the number of rows written."""
    rows = prices.assign(date=prices["date"].astype(str)).to_dict("records")
    tickers = [{"ticker": ticker} for ticker in prices["ticker"].unique()]
    with engine.begin() as conn:  # one transaction: all rows are saved, or none
        conn.execute(INSERT_TICKER, tickers)
        conn.execute(UPSERT_PRICE, rows)
    return len(rows)


def load_prices(
    engine: Engine, ticker: str, start: date | None = None, end: date | None = None
) -> pd.DataFrame:
    """Return the prices of one ticker, oldest first. `start` and `end` are included."""
    sql = """
        SELECT ticker, date, open, high, low, close, volume
        FROM daily_prices
        WHERE ticker = :ticker
    """
    params = {"ticker": ticker}
    if start:
        sql += " AND date >= :start"
        params["start"] = start.isoformat()
    if end:
        sql += " AND date <= :end"
        params["end"] = end.isoformat()
    sql += " ORDER BY date"

    with engine.connect() as conn:
        prices = pd.read_sql(text(sql), conn, params=params)
    prices["date"] = pd.to_datetime(prices["date"]).dt.date  # SQLite returns dates as text
    return prices


def list_tickers(engine: Engine) -> list[str]:
    with engine.connect() as conn:
        return list(conn.scalars(text("SELECT ticker FROM tickers ORDER BY ticker")))
