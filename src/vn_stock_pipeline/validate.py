"""Check the prices of one ticker. Each rule returns a list of the problems it finds."""

from dataclasses import dataclass
from datetime import date

import pandas as pd

PRICE_COLUMNS = ["open", "high", "low", "close"]
VALUE_COLUMNS = [*PRICE_COLUMNS, "volume"]
PRICE_LIMIT = 0.07  # HOSE does not allow a larger move in one day


@dataclass(frozen=True)
class Issue:
    level: str  # "error": must not be saved, "warning": saved, but someone should look
    rule: str
    day: date
    detail: str


def check_missing_value(prices: pd.DataFrame) -> list[Issue]:
    return [
        Issue("error", "missing_value", row.date, f"{column} is empty")
        for column in VALUE_COLUMNS
        for row in prices[prices[column].isna()].itertuples()
    ]


def check_non_positive_price(prices: pd.DataFrame) -> list[Issue]:
    return [
        Issue("error", "non_positive_price", row.date, f"{column} is {getattr(row, column)}")
        for column in PRICE_COLUMNS
        for row in prices[prices[column] <= 0].itertuples()
    ]


def check_high_below_low(prices: pd.DataFrame) -> list[Issue]:
    return [
        Issue("error", "high_below_low", row.date, f"high {row.high} < low {row.low}")
        for row in prices[prices["high"] < prices["low"]].itertuples()
    ]


def check_missing_day(prices: pd.DataFrame) -> list[Issue]:
    """Report weekdays without a row, between the first and the last day."""
    weekdays = pd.bdate_range(prices["date"].min(), prices["date"].max()).date
    existing = set(prices["date"])
    return [
        Issue("warning", "missing_day", day, "no row for this weekday")
        for day in weekdays
        if day not in existing
    ]


def check_zero_volume(prices: pd.DataFrame) -> list[Issue]:
    return [
        Issue("warning", "zero_volume", row.date, "holiday, or data missing at the source")
        for row in prices[prices["volume"] == 0].itertuples()
    ]


def check_repeated_row(prices: pd.DataFrame) -> list[Issue]:
    """Report days that copy the day before. Yahoo Finance does this for some real sessions."""
    values = prices[VALUE_COLUMNS]
    same_as_previous = (values == values.shift()).all(axis=1)
    traded = prices["volume"] > 0  # rows without volume belong to check_zero_volume
    return [
        Issue("warning", "repeated_row", row.date, "same prices and volume as the day before")
        for row in prices[same_as_previous & traded].itertuples()
    ]


def check_price_jump(prices: pd.DataFrame, limit: float = PRICE_LIMIT) -> list[Issue]:
    change = prices["close"].pct_change()
    # round: 100 -> 107 gives 0.07000000000000006, which is not a real jump over 7%
    jumps = prices.assign(change=change)[change.abs().round(4) > limit]
    return [
        Issue("warning", "price_jump", row.date, f"close changed {row.change:+.2%}")
        for row in jumps.itertuples()
    ]


RULES = [
    check_missing_value,
    check_non_positive_price,
    check_high_below_low,
    check_missing_day,
    check_zero_volume,
    check_repeated_row,
    check_price_jump,
]


def validate(prices: pd.DataFrame) -> list[Issue]:
    """Run every rule. An empty list means that no problem was found."""
    prices = prices.sort_values("date")  # two rules compare a row with the one before it
    issues = []
    for check in RULES:
        issues.extend(check(prices))
    return issues
