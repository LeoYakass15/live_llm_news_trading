"""
Step 1: get the headlines published on each stock overnight.

Source: the Yahoo Finance news search (free, no key). For each ticker it returns the latest
~20 articles with their title, publisher, publication time and the tickers they mention.

I keep a headline for a stock only if:
  - it was published inside the window (yesterday's close -> this morning), and
  - it mentions at most 3 stocks. Articles like "10 dividend stocks to buy" mention 30 tickers
    and say nothing specific about any of them.
"""
import requests
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

URL = "https://query1.finance.yahoo.com/v1/finance/search"
HEADERS = {"User-Agent": "Mozilla/5.0"}
MAX_TICKERS = 3


def yahoo_ticker(ticker):
    return ticker.replace(".", "-")          # BRK.B is BRK-B on Yahoo


def headlines_for(ticker, start, end):
    """Headlines about one ticker published between start and end (UTC timestamps)."""
    t = yahoo_ticker(ticker)
    try:
        r = requests.get(URL, params={"q": t, "newsCount": 20, "quotesCount": 0},
                         headers=HEADERS, timeout=20)
        news = r.json().get("news", [])
    except Exception:
        return []
    rows = []
    for a in news:
        stocks = [x for x in a.get("relatedTickers", []) if not x.startswith("^") and "-USD" not in x]
        when = pd.Timestamp(a["providerPublishTime"], unit="s", tz="UTC")
        if t in stocks and len(stocks) <= MAX_TICKERS and start <= when < end:
            rows.append({"ticker": ticker, "time_utc": when, "publisher": a.get("publisher", ""),
                         "headline": a["title"].strip()})
    return rows


def get_headlines(universe, start, end):
    """All the headlines of the night for the whole universe (one request per ticker,
    4 at a time: about 2 minutes for the S&P 500)."""
    with ThreadPoolExecutor(4) as pool:
        results = pool.map(lambda t: headlines_for(t, start, end), universe["ticker"])
    rows = [row for r in results for row in r]
    news = pd.DataFrame(rows, columns=["ticker", "time_utc", "publisher", "headline"])
    return news.drop_duplicates(["ticker", "headline"]).reset_index(drop=True)
