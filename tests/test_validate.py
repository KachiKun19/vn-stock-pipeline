"""Each test starts from correct data, breaks one thing, and checks which day is reported."""

from datetime import date

import pandas as pd
import pytest

from vn_stock_pipeline.validate import (
    VALUE_COLUMNS,
    check_high_below_low,
    check_missing_day,
    check_missing_value,
    check_non_positive_price,
    check_price_jump,
    check_repeated_row,
    check_zero_volume,
    validate,
)

THU, FRI = date(2026, 12, 10), date(2026, 12, 11)
MON, TUE, WED = date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16)


@pytest.fixture
def prices() -> pd.DataFrame:
    """Five correct days with a weekend in the middle. Row 0 is THU, row 4 is WED."""
    return pd.DataFrame(
        {
            "ticker": "FPT",
            "date": [THU, FRI, MON, TUE, WED],
            "open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "high": [102.0, 103.0, 104.0, 105.0, 106.0],
            "low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "close": [101.0, 102.0, 103.0, 104.0, 105.0],
            "volume": [1000, 1100, 1200, 1300, 1400],
        }
    )


def reported_days(issues) -> list[date]:
    return [issue.day for issue in issues]


def test_correct_data_has_no_issues(prices):
    assert validate(prices) == []


@pytest.mark.parametrize("column", ["open", "high", "low", "close", "volume"])
def test_missing_value(prices, column):
    prices[column] = prices[column].astype(float)
    prices.loc[2, column] = float("nan")
    assert reported_days(check_missing_value(prices)) == [MON]


@pytest.mark.parametrize("value", [-5.0, 0.0])
def test_non_positive_price(prices, value):
    prices.loc[1, "low"] = value
    assert reported_days(check_non_positive_price(prices)) == [FRI]


def test_high_below_low(prices):
    prices.loc[3, "high"] = 90.0
    assert reported_days(check_high_below_low(prices)) == [TUE]


def test_missing_weekday(prices):
    assert reported_days(check_missing_day(prices.drop(index=3))) == [TUE]


def test_weekend_is_not_a_missing_day(prices):
    assert check_missing_day(prices) == []


def test_zero_volume(prices):
    prices.loc[4, "volume"] = 0
    assert reported_days(check_zero_volume(prices)) == [WED]


def test_repeated_row(prices):
    prices.loc[2, VALUE_COLUMNS] = prices.loc[1, VALUE_COLUMNS]
    assert reported_days(check_repeated_row(prices)) == [MON]


def test_same_close_two_days_in_a_row_is_normal(prices):
    prices.loc[2, "close"] = prices.loc[1, "close"]
    assert check_repeated_row(prices) == []


def test_repeated_row_without_volume_is_left_to_zero_volume(prices):
    prices.loc[1, "volume"] = 0
    prices.loc[2, VALUE_COLUMNS] = prices.loc[1, VALUE_COLUMNS]
    assert check_repeated_row(prices) == []


@pytest.mark.parametrize("close", [92.0, 108.0])
def test_price_jump_in_both_directions(prices, close):
    prices["close"] = [100.0, 100.0, 100.0, 100.0, close]
    assert reported_days(check_price_jump(prices)) == [WED]


@pytest.mark.parametrize("close", [93.0, 107.0])
def test_move_of_exactly_seven_percent_is_allowed(prices, close):
    prices["close"] = [100.0, 100.0, 100.0, 100.0, close]
    assert check_price_jump(prices) == []


def test_validate_sorts_rows_by_date(prices):
    prices["close"] = [100.0, 106.0, 112.0, 118.0, 124.0]
    assert validate(prices.iloc[[4, 0, 3, 1, 2]]) == []


def test_validate_runs_every_rule(prices):
    prices["volume"] = prices["volume"].astype(float)
    prices.loc[0, "open"] = 0.0
    prices.loc[0, "volume"] = float("nan")
    prices.loc[1, "high"] = 90.0
    prices.loc[2, VALUE_COLUMNS] = prices.loc[1, VALUE_COLUMNS]
    prices.loc[4, "close"] = 200.0
    prices.loc[4, "volume"] = 0.0
    prices = prices.drop(index=3)

    assert {(issue.level, issue.rule) for issue in validate(prices)} == {
        ("error", "missing_value"),
        ("error", "non_positive_price"),
        ("error", "high_below_low"),
        ("warning", "missing_day"),
        ("warning", "zero_volume"),
        ("warning", "repeated_row"),
        ("warning", "price_jump"),
    }
