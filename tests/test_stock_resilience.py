from backend.cache import CacheClient
from backend import stock_service


def test_stock_service_retries_on_transient_timeout_and_caches(monkeypatch):
    cache = CacheClient(redis_url="")
    monkeypatch.setattr(stock_service, "get_cache", lambda: cache)

    attempts = {"count": 0}

    class DummyTicker:
        def __init__(self, sym):
            self.symbol = sym
            self.news = [{"title": "TCS wins deal", "publisher": "Mint", "link": "https://example.com"}]

        @property
        def info(self):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise TimeoutError("transient timeout")
            return {
                "longName": "Tata Consultancy Services",
                "currentPrice": 4000.0,
                "trailingPE": 28.5,
            }

    monkeypatch.setattr(stock_service.yf, "Ticker", DummyTicker)

    data1 = stock_service.fetch_detailed_stock_data("TCS.NS")
    assert attempts["count"] == 2
    assert data1["quote"]["currentPrice"] == 4000.0

    # Second call must hit cache without calling yf.Ticker again
    data2 = stock_service.fetch_detailed_stock_data("TCS.NS")
    assert attempts["count"] == 2
    assert data2["profile"]["companyName"] == "Tata Consultancy Services"


def test_stock_history_converts_timestamp_to_json_safe_strings(monkeypatch):
    import json
    import pandas as pd

    cache = CacheClient(redis_url="")
    monkeypatch.setattr(stock_service, "get_cache", lambda: cache)

    class DummyHistTicker:
        def history(self, period="6mo"):
            idx = pd.to_datetime(["2026-01-01", "2026-01-02"])
            return pd.DataFrame(
                {"Open": [100.0, 102.0], "High": [105.0, 106.0], "Low": [99.0, 101.0], "Close": [104.0, 105.0], "Volume": [1000, 1200]},
                index=pd.Index(idx, name="Date"),
            )

    monkeypatch.setattr(stock_service.yf, "Ticker", lambda sym: DummyHistTicker())
    records = stock_service.fetch_stock_history_records("TCS.NS", period="1mo")
    assert records is not None
    serialized = json.dumps(records)
    assert "2026-01-01" in serialized
