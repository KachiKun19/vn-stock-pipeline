"""Serve prices and indicators over HTTP.

Run with: uvicorn vn_stock_pipeline.api:app --reload
"""

from datetime import date
from functools import lru_cache
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import Engine

from vn_stock_pipeline.storage import create_tables, get_engine, list_tickers, load_prices
from vn_stock_pipeline.transform import add_indicators

app = FastAPI(title="VN Stock Pipeline")


class Price(BaseModel):
    ticker: str
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: int


class Indicator(BaseModel):
    ticker: str
    date: date
    close: float
    daily_return: float | None  # 0.05 means +5%
    ma20: float | None
    ma50: float | None
    volatility20: float | None


@lru_cache
def get_db() -> Engine:
    """Connect once, then give every request the same engine."""
    engine = get_engine()
    create_tables(engine)  # a new database answers with an empty list, not with an error
    return engine


Db = Annotated[Engine, Depends(get_db)]


def load_or_404(
    db: Engine, ticker: str, start: date | None = None, end: date | None = None
) -> pd.DataFrame:
    prices = load_prices(db, ticker.upper(), start, end)
    if prices.empty:
        raise HTTPException(status_code=404, detail=f"no prices found for {ticker.upper()}")
    return prices


@app.get("/tickers")
def read_tickers(db: Db) -> list[str]:
    return list_tickers(db)


@app.get("/prices/{ticker}", response_model=list[Price])
def read_prices(
    db: Db,
    ticker: str,
    start: Annotated[date | None, Query(alias="from")] = None,
    end: Annotated[date | None, Query(alias="to")] = None,
):
    """Return prices as stored, oldest first. `from` and `to` are included."""
    if start and end and start > end:
        raise HTTPException(status_code=422, detail="'from' must not be after 'to'")
    return load_or_404(db, ticker, start, end).to_dict("records")


@app.get("/indicators/{ticker}", response_model=list[Indicator])
def read_indicators(db: Db, ticker: str):
    """Return indicators for every real session. Fields are null until there is enough data."""
    result = add_indicators(load_or_404(db, ticker))
    # JSON has no NaN. astype(object) is needed, or pandas turns None back into NaN.
    return result.astype(object).where(result.notna(), None).to_dict("records")
