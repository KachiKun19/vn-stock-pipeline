"""Call the API like a client would. Every test gets its own temporary database."""

from datetime import date

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from vn_stock_pipeline import api, storage

MON, TUE, WED = "2026-12-14", "2026-12-15", "2026-12-16"


def make_prices(ticker: str, closes: list[float]) -> pd.DataFrame:
    """One row per day from MON. Volume changes every day, so no row looks like a copy."""
    return pd.DataFrame(
        {
            "ticker": ticker,
            "date": [date(2026, 12, 14 + number) for number in range(len(closes))],
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": range(1000, 1000 + len(closes)),
        }
    )


@pytest.fixture
def client(tmp_path):
    """A client whose database holds three days of FPT and one day of VNM."""
    engine = storage.get_engine(f"sqlite:///{tmp_path / 'test.db'}")
    storage.create_tables(engine)
    storage.save_prices(engine, make_prices("VNM", [60.0]))
    storage.save_prices(engine, make_prices("FPT", [100.0, 110.0, 99.0]))

    api.app.dependency_overrides[api.get_db] = lambda: engine
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()
    engine.dispose()


def days(response) -> list[str]:
    return [row["date"] for row in response.json()]


def test_tickers_are_in_alphabetical_order(client):
    response = client.get("/tickers")
    assert response.status_code == 200
    assert response.json() == ["FPT", "VNM"]


def test_prices_have_every_field(client):
    response = client.get("/prices/VNM")
    assert response.status_code == 200
    assert response.json() == [
        {
            "ticker": "VNM",
            "date": MON,
            "open": 60.0,
            "high": 60.0,
            "low": 60.0,
            "close": 60.0,
            "volume": 1000,
        }
    ]


def test_ticker_can_be_lowercase(client):
    assert client.get("/prices/fpt").json() == client.get("/prices/FPT").json()
    assert client.get("/indicators/fpt").status_code == 200


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("", [MON, TUE, WED]),
        (f"?from={TUE}", [TUE, WED]),
        (f"?to={TUE}", [MON, TUE]),
        (f"?from={TUE}&to={TUE}", [TUE]),
    ],
)
def test_date_range_includes_both_ends(client, query, expected):
    assert days(client.get(f"/prices/FPT{query}")) == expected


@pytest.mark.parametrize(
    "path", ["/prices/KHONGCO", "/indicators/KHONGCO", "/prices/FPT?from=2030-01-01"]
)
def test_no_data_returns_404(client, path):
    assert client.get(path).status_code == 404


@pytest.mark.parametrize("query", ["from=abc", "to=2026-13-01", f"from={WED}&to={MON}"])
def test_wrong_dates_return_422(client, query):
    assert client.get(f"/prices/FPT?{query}").status_code == 422


def test_indicators_are_null_until_there_is_enough_data(client):
    response = client.get("/indicators/FPT")
    assert response.status_code == 200
    first, second, third = response.json()
    assert first == {
        "ticker": "FPT",
        "date": MON,
        "close": 100.0,
        "daily_return": None,
        "ma20": None,
        "ma50": None,
        "volatility20": None,
    }
    assert second["daily_return"] == pytest.approx(0.10)
    assert third["daily_return"] == pytest.approx(-0.10)
