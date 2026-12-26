"""Compute indicators from the daily prices of one ticker."""

import pandas as pd

from vn_stock_pipeline.validate import check_repeated_row, check_zero_volume


def drop_fake_sessions(prices: pd.DataFrame) -> pd.DataFrame:
    """Remove rows without real trading data: zero volume, or a copy of the day before.

    `prices` must be sorted by date.
    """
    issues = check_zero_volume(prices) + check_repeated_row(prices)
    fake_days = [issue.day for issue in issues]
    return prices[~prices["date"].isin(fake_days)]


def add_indicators(prices: pd.DataFrame) -> pd.DataFrame:
    """Return the real sessions, oldest first, with four more columns.

    The first rows are NaN because a window needs enough sessions before it has a value.
    """
    if prices["ticker"].nunique() > 1:
        raise ValueError("add_indicators needs the prices of one ticker only")

    sessions = drop_fake_sessions(prices.sort_values("date"))
    close = sessions["close"]
    daily_return = close.pct_change()
    return sessions.assign(
        daily_return=daily_return,
        ma20=close.rolling(20).mean(),
        ma50=close.rolling(50).mean(),
        volatility20=daily_return.rolling(20).std(),
    ).reset_index(drop=True)
