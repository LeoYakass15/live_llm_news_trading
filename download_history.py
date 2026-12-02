"""
Builds data/history/ for backtest.py (run once, ~2 hours, mostly FinBERT on a CPU;
~10 minutes on a free Google Colab GPU). The files are too big for GitHub, so they are not published.

  1. benzinga.parquet          1.4 M headlines 2009-2020 (Kaggle dataset, Hugging Face copy)
  2. prices_2009_2020.csv.gz   Yahoo daily open/close of the stocks with >= 50 headlines + SPY
  3. finbert_scores.csv        FinBERT probabilities for each different headline
"""
import os
import time
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

HIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "history")
SOURCE = ("https://huggingface.co/datasets/khaihernlow/massive-stock-news-analysis-db-for-nlpbacktests"
          "/resolve/main/data/raw_analyst_ratings.jsonl")


def headlines():
    d = pd.read_json(SOURCE, lines=True)[["headline", "publisher", "date", "stock"]]
    d["date"] = d["date"].astype(str)
    d.to_parquet(os.path.join(HIST, "benzinga.parquet"))
    return d


def prices(d):
    counts = d["stock"].value_counts()
    tickers = sorted(counts[counts >= 50].index) + ["SPY"]

    def one(t):
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{t.replace('.', '-')}"
        for _ in range(3):
            try:
                r = requests.get(url, params={"period1": 1230768000, "period2": 1593561600, "interval": "1d"},
                                 headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
                if r.status_code == 404:
                    return None                      # delisted and unknown to Yahoo
                j = r.json()["chart"]["result"][0]
                q = j["indicators"]["quote"][0]
                return pd.DataFrame({"date": pd.to_datetime(j["timestamp"], unit="s").date, "ticker": t,
                                     "open": q["open"], "close": q["close"]}).dropna()
            except Exception:
                time.sleep(2)
        return None

    with ThreadPoolExecutor(6) as ex:
        res = [r for r in ex.map(one, tickers) if r is not None]
    pd.concat(res).to_csv(os.path.join(HIST, "prices_2009_2020.csv.gz"), index=False)


def finbert(d):
    from transformers import pipeline
    fb = pipeline("text-classification", model="ProsusAI/finbert", top_k=None)
    heads = d["headline"].astype(str).drop_duplicates().tolist()
    out = os.path.join(HIST, "finbert_scores.csv")
    for i in range(0, len(heads), 20000):                    # saved by chunks: can be stopped and restarted
        chunk = heads[i:i + 20000]
        s = [{x["label"]: x["score"] for x in row} for row in fb(chunk, batch_size=64, truncation=True, max_length=64)]
        pd.DataFrame({"headline": chunk, "pos": [round(x["positive"], 4) for x in s],
                      "neu": [round(x["neutral"], 4) for x in s], "neg": [round(x["negative"], 4) for x in s]}
                     ).to_csv(out, mode="a", header=(i == 0), index=False)
        print(f"FinBERT {i + len(chunk):,} / {len(heads):,}")


if __name__ == "__main__":
    os.makedirs(HIST, exist_ok=True)
    d = headlines()
    prices(d)
    finbert(d)
