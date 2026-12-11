"""Hardened NSE/BSE stock data acquisition with timeouts, tenacity retries, and Redis caching."""

import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime
from typing import Any, Optional

import yfinance as yf
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from backend.cache import get_cache
from backend.config import get_settings

logger = logging.getLogger("finsight.stock")

_INDIAN_SYMBOL_MAP = {
    # IT
    "TCS": "TCS.NS",
    "INFOSYS": "INFY.NS",
    "INFY": "INFY.NS",
    "WIPRO": "WIPRO.NS",
    "HCL": "HCLTECH.NS",
    "HCLTECH": "HCLTECH.NS",
    "TECHM": "TECHM.NS",
    "TECH MAHINDRA": "TECHM.NS",
    "MPHASIS": "MPHASIS.NS",
    "LTI": "LTI.NS",
    "LTIMINDTREE": "LTIM.NS",
    # Banking & Finance
    "HDFC BANK": "HDFCBANK.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "ICICI BANK": "ICICIBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBI": "SBIN.NS",
    "SBIN": "SBIN.NS",
    "AXIS BANK": "AXISBANK.NS",
    "AXISBANK": "AXISBANK.NS",
    "KOTAK": "KOTAKBANK.NS",
    "KOTAKBANK": "KOTAKBANK.NS",
    "BAJAJ FINANCE": "BAJFINANCE.NS",
    "BAJFINANCE": "BAJFINANCE.NS",
    "HDFC": "HDFC.NS",
    # FMCG & Consumer
    "HUL": "HINDUNILVR.NS",
    "HINDUNILVR": "HINDUNILVR.NS",
    "ITC": "ITC.NS",
    "NESTLE": "NESTLEIND.NS",
    "NESTLEIND": "NESTLEIND.NS",
    "DABUR": "DABUR.NS",
    "BRITANNIA": "BRITANNIA.NS",
    # Auto
    "TATA MOTORS": "TATAMOTORS.NS",
    "TATAMOTORS": "TATAMOTORS.NS",
    "MARUTI": "MARUTI.NS",
    "M&M": "M&M.NS",
    "MAHINDRA": "M&M.NS",
    "HERO": "HEROMOTOCO.NS",
    "BAJAJ AUTO": "BAJAJ-AUTO.NS",
    # Energy & Infra
    "RELIANCE": "RELIANCE.NS",
    "RIL": "RELIANCE.NS",
    "ONGC": "ONGC.NS",
    "NTPC": "NTPC.NS",
    "POWERGRID": "POWERGRID.NS",
    "ADANI": "ADANIENT.NS",
    "ADANI ENTERPRISES": "ADANIENT.NS",
    "ADANIENT": "ADANIENT.NS",
    "L&T": "LT.NS",
    "LT": "LT.NS",
    # Pharma
    "SUNPHARMA": "SUNPHARMA.NS",
    "SUN PHARMA": "SUNPHARMA.NS",
    "DR REDDY": "DRREDDY.NS",
    "DRREDDYS": "DRREDDY.NS",
    "CIPLA": "CIPLA.NS",
    "DIVIS": "DIVISLAB.NS",
    # Telecom
    "AIRTEL": "BHARTIARTL.NS",
    "BHARTI": "BHARTIARTL.NS",
    "BHARTI AIRTEL": "BHARTIARTL.NS",
    "BHARTIARTL": "BHARTIARTL.NS",
    "JIO": "RELIANCE.NS",
    # Metals
    "TATA STEEL": "TATASTEEL.NS",
    "TATASTEEL": "TATASTEEL.NS",
    "HINDALCO": "HINDALCO.NS",
    "JSW STEEL": "JSWSTEEL.NS",
    "JSWSTEEL": "JSWSTEEL.NS",
    # Index ETFs
    "NIFTY 50": "^NSEI",
    "NIFTY": "^NSEI",
    "SENSEX": "^BSESN",
}


def resolve_symbol(user_input: str) -> str:
    """Resolve free-form company names or tickers into NSE/BSE yfinance symbols."""
    cleaned = user_input.strip().upper()
    if cleaned.endswith(".NS") or cleaned.endswith(".BSE") or cleaned.endswith(".BO"):
        return cleaned

    words = [w.strip(".,?!()\"'") for w in cleaned.split()]
    words = [w for w in words if w]

    for i in range(len(words) - 1):
        combo = f"{words[i]} {words[i + 1]}"
        if combo in _INDIAN_SYMBOL_MAP:
            return _INDIAN_SYMBOL_MAP[combo]

    for w in words:
        if w in _INDIAN_SYMBOL_MAP:
            return _INDIAN_SYMBOL_MAP[w]

    noise = [
        "TELL ME ABOUT", "WHAT IS THE", "WHAT IS", "TELL ME",
        "STOCK PRICE", "SHARE PRICE", "STOCK", "SHARE", "SHARES",
        "PRICE", "ABOUT", "ANALYZE", "ANALYSIS", "REPORT", "ON",
    ]
    for word in noise:
        cleaned = cleaned.replace(word, "").strip()

    if cleaned in _INDIAN_SYMBOL_MAP:
        return _INDIAN_SYMBOL_MAP[cleaned]

    no_space = cleaned.replace(" ", "")
    if no_space in _INDIAN_SYMBOL_MAP:
        return _INDIAN_SYMBOL_MAP[no_space]

    if " " not in cleaned and len(cleaned) <= 12 and cleaned:
        return f"{cleaned}.NS"

    return cleaned


def _fetch_yfinance_news(ticker_obj: yf.Ticker, max_items: int = 5) -> list[dict[str, str]]:
    try:
        raw_news = ticker_obj.news or []
        news_items = []
        for item in raw_news[:max_items]:
            content = item.get("content", {})
            title = content.get("title") or item.get("title") or "No headline"
            publisher = content.get("provider", {}).get("displayName") or item.get("publisher") or "Unknown"
            url = content.get("canonicalUrl", {}).get("url") or item.get("link") or ""
            news_items.append({"headline": title, "source": publisher, "url": url})
        return news_items or [{"headline": "No recent news found via yfinance.", "source": "", "url": ""}]
    except Exception as exc:
        logger.warning("yfinance news fetch error: %s", exc)
        return [{"headline": "News temporarily unavailable.", "source": "", "url": ""}]


def _run_with_timeout(fn, timeout_seconds: float):
    """Run blocking yfinance I/O with a strict timeout."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fn)
        try:
            return future.result(timeout=timeout_seconds)
        except FuturesTimeoutError as exc:
            raise TimeoutError(f"yfinance request timed out after {timeout_seconds}s") from exc


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    retry=retry_if_exception_type((TimeoutError, ConnectionError, OSError, RuntimeError)),
)
def _fetch_stock_uncached(symbol: str, timeout_seconds: float) -> dict[str, Any]:
    """Fetch ticker telemetry with timeout and tenacity exponential retry."""
    def _do_fetch():
        ticker = yf.Ticker(symbol)
        info = ticker.info or {}
        if not info or (info.get("currentPrice") is None and info.get("regularMarketPrice") is None and not info.get("longName")):
            raise ValueError(f"Empty or invalid ticker payload returned for '{symbol}'")

        profile_data = {
            "companyName": info.get("longName"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "country": info.get("country"),
            "website": info.get("website"),
            "longBusinessSummary": info.get("longBusinessSummary"),
            "marketCap": info.get("marketCap"),
            "sharesOutstanding": info.get("sharesOutstanding"),
        }
        quote_data = {
            "currentPrice": info.get("currentPrice") or info.get("regularMarketPrice"),
            "previousClose": info.get("previousClose"),
            "open": info.get("open"),
            "dayHigh": info.get("dayHigh"),
            "dayLow": info.get("dayLow"),
            "fiftyTwoWeekHigh": info.get("fiftyTwoWeekHigh"),
            "fiftyTwoWeekLow": info.get("fiftyTwoWeekLow"),
            "volume": info.get("volume"),
            "averageVolume": info.get("averageVolume"),
        }
        financial_ratios = {
            "peRatio": info.get("trailingPE"),
            "forwardPeRatio": info.get("forwardPE"),
            "priceToBook": info.get("priceToBook"),
            "priceToSales": info.get("priceToSalesTrailing12Months"),
            "dividendYield": info.get("dividendYield"),
            "earningsGrowth": info.get("earningsQuarterlyGrowth"),
            "revenueGrowth": info.get("revenueQuarterlyGrowth"),
            "returnOnEquity": info.get("returnOnEquity"),
            "debtToEquity": info.get("debtToEquity"),
            "profitMargins": info.get("profitMargins"),
        }
        analyst_ratings = {
            "recommendation": (info.get("recommendationKey") or "N/A").upper(),
            "numberOfAnalystOpinions": info.get("numberOfAnalystOpinions"),
            "targetMeanPrice": info.get("targetMeanPrice"),
            "targetHighPrice": info.get("targetHighPrice"),
            "targetLowPrice": info.get("targetLowPrice"),
        }
        news = _fetch_yfinance_news(ticker)
        return {
            "symbol": symbol,
            "fetchTimestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "profile": profile_data,
            "quote": quote_data,
            "financialRatios": financial_ratios,
            "analystRatings": analyst_ratings,
            "news": news,
        }

    return _run_with_timeout(_do_fetch, timeout_seconds=timeout_seconds)


def fetch_detailed_stock_data(symbol: str) -> dict[str, Any]:
    """Fetch detailed stock telemetry using Redis cache + timeout + retries."""
    settings = get_settings()
    cache = get_cache()
    cache_key = f"stock:detail:{symbol.upper()}"

    cached = cache.get_json(cache_key)
    if cached is not None:
        logger.info("Stock cache hit for %s", symbol)
        return cached

    logger.info("Fetching live stock data for %s", symbol)
    try:
        data = _fetch_stock_uncached(symbol, timeout_seconds=settings.http_timeout_seconds)
    except ValueError:
        raise
    except Exception as exc:
        logger.error("Failed to fetch stock data for %s: %s", symbol, exc)
        raise ValueError(f"Could not retrieve data for symbol '{symbol}'.") from exc

    cache.set_json(cache_key, data, ttl_seconds=settings.stock_cache_ttl_seconds)
    return data


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    retry=retry_if_exception_type((TimeoutError, ConnectionError, OSError, RuntimeError)),
)
def _fetch_history_uncached(symbol: str, period: str, timeout_seconds: float) -> Optional[list[dict[str, Any]]]:
    def _do_hist():
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period=period)
        if hist.empty:
            return None
        hist.reset_index(inplace=True)
        for col in ("Date", "Datetime"):
            if col in hist.columns:
                hist[col] = hist[col].astype(str)
        return hist.to_dict(orient="records")

    return _run_with_timeout(_do_hist, timeout_seconds=timeout_seconds)


def fetch_stock_history_records(symbol: str, period: str = "6mo") -> Optional[list[dict[str, Any]]]:
    """Fetch OHLCV history records with Redis caching, timeout, and retries."""
    settings = get_settings()
    cache = get_cache()
    cache_key = f"stock:history:{symbol.upper()}:{period}"

    cached = cache.get_json(cache_key)
    if cached is not None:
        return cached

    try:
        records = _fetch_history_uncached(symbol, period, timeout_seconds=settings.http_timeout_seconds)
    except Exception as exc:
        logger.warning("Failed fetching history for %s: %s", symbol, exc)
        return None

    if records:
        cache.set_json(cache_key, records, ttl_seconds=settings.stock_cache_ttl_seconds)
    return records
