"""Each test uses prices that are simple enough to work out the answer by hand."""

from statistics import stdev

import pandas as pd
import pytest

from vn_stock_pipeline.transform import add_indicators


def make_prices(closes: list[float]) -> pd.DataFrame:
    """One row per weekday. Volume changes every day, so no row looks like a copy."""
    return pd.DataFrame(
        {
            "ticker": "FPT",
            "date": pd.bdate_range("2026-01-05", periods=len(closes)).date,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": range(1000, 1000 + len(closes)),
        }
    )


def test_daily_return():
    result = add_indicators(make_prices([100.0, 110.0, 99.0]))
    assert pd.isna(result["daily_return"][0])
    assert result["daily_return"][1:].tolist() == pytest.approx([0.10, -0.10])


@pytest.mark.parametrize(
    ("column", "window", "first_values"),
    [("ma20", 20, [10.5, 11.5]), ("ma50", 50, [25.5, 26.5])],
)
def test_moving_average(column, window, first_values):
    closes = [float(number) for number in range(1, window + 2)]  # 1, 2, 3, ...
    average = add_indicators(make_prices(closes))[column]
    assert average[: window - 1].isna().all()
    assert average[window - 1 :].tolist() == pytest.approx(first_values)


def test_volatility_is_the_deviation_of_returns():
    returns = [0.01, -0.02] * 10
    closes = [100.0]
    for change in returns:
        closes.append(closes[-1] * (1 + change))

    volatility = add_indicators(make_prices(closes))["volatility20"]
    assert volatility[:20].isna().all()  # 20 returns need 21 prices
    assert volatility[20] == pytest.approx(stdev(returns))


def test_constant_price_has_no_volatility():
    result = add_indicators(make_prices([100.0] * 30))
    assert result["volatility20"].iloc[-1] == 0


def test_zero_volume_day_is_dropped():
    prices = make_prices([100.0, 100.0, 110.0])
    prices.loc[1, "volume"] = 0
    result = add_indicators(prices)
    assert result["close"].tolist() == [100.0, 110.0]
    assert result["daily_return"][1] == pytest.approx(0.10)


def test_copied_day_is_dropped():
    prices = make_prices([100.0, 100.0, 110.0])
    prices.loc[1, "volume"] = prices.loc[0, "volume"]
    assert add_indicators(prices)["close"].tolist() == [100.0, 110.0]


def test_rows_are_sorted_by_date():
    prices = make_prices([100.0, 110.0, 99.0])
    result = add_indicators(prices.iloc[[2, 0, 1]])
    assert result["close"].tolist() == [100.0, 110.0, 99.0]
    assert result["daily_return"][1:].tolist() == pytest.approx([0.10, -0.10])


def test_two_tickers_are_rejected():
    prices = make_prices([100.0, 110.0])
    prices.loc[1, "ticker"] = "VNM"
    with pytest.raises(ValueError, match="one ticker"):
        add_indicators(prices)
