"""
Control backtest, 2009-2020: the same trading rule, but the headlines are read by the two
"old" NLP methods (Loughran-McDonald dictionary and FinBERT), never by the LLM.

Why not the LLM? Claude was trained on the internet up to its training date. Shown "Apple beats estimates"
from 2019, it may remember what the stock did next. A backtest would measure its memory, not its
reading. The dictionary (2011) and FinBERT (2019) do not know prices at all: they only read the
tone of the sentence. So this backtest gives an honest, conservative benchmark, and the live
test (live.py) shows if the LLM does better on news it has never seen.

Data (free):
  - 1.4 million Benzinga headlines on 6,000 US stocks, 2009-2020 ("Massive Stock News Analysis
    DB for NLP Backtests", Kaggle; copy on Hugging Face). Most of them only have the DATE, not
    the time. So a headline of day D is traded at the open of D+1 and closed at the close of
    D+1. This is one day later than in the live rule: the backtest is a LOWER bound.
  - Yahoo daily open and close prices.

    python backtest.py            (the scores are cached in data/history/, see download_history)
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from live import build_book, CAPITAL, COST_BP
import nlp_baselines

HERE = os.path.dirname(os.path.abspath(__file__))
HIST = os.path.join(HERE, "data", "history")
RES = os.path.join(HERE, "results")
MIN_PRICE = 5            # no penny stocks
MAX_TICKERS = 3          # same filter as live: "10 stocks to buy" articles are dropped
NAMES = {"lm": "LM dictionary", "finbert": "FinBERT"}


# ---------------------------------------------------------------- 1. headlines and scores
def load_headlines():
    d = pd.read_parquet(os.path.join(HIST, "benzinga.parquet"))
    d["day"] = pd.to_datetime(d["date"].astype(str).str[:10])
    d = d.drop_duplicates(["stock", "day", "headline"])
    n_stocks = d.groupby(["day", "headline"])["stock"].transform("size")
    d = d[n_stocks <= MAX_TICKERS].rename(columns={"stock": "ticker"})
    # Loughran-McDonald: fast, computed here
    d["lm"] = [nlp_baselines.lm_score(h) for h in d["headline"].astype(str)]
    # FinBERT: 846,000 different headlines, ~1h30 on a CPU, so computed once and cached
    fb = pd.read_csv(os.path.join(HIST, "finbert_scores.csv")).drop_duplicates("headline")
    fb["finbert"] = np.select([(fb["pos"] > fb["neg"]) & (fb["pos"] > fb["neu"]),
                               (fb["neg"] > fb["pos"]) & (fb["neg"] > fb["neu"])], [1, -1], 0)
    return d.merge(fb[["headline", "finbert"]], on="headline", how="left")


def live_rule_days(heads, days):
    """For the ~56,000 headlines that have an exact time: the live rule (published between
    4:00 pm the day before and 9:00 am -> traded open to close that same day). Headlines
    published during the session (9:00 am - 4:00 pm) are dropped, as in live."""
    t = pd.to_datetime(heads["date"].astype(str), utc=True).dt.tz_convert("America/New_York")
    hour = t.dt.hour
    day = t.dt.tz_localize(None).dt.normalize()
    keep = (hour < 9) | (hour >= 16)
    # after the close: the next trading day; before 9 am: the same day (or the next one if closed)
    ref = day.where(hour < 9, day + pd.Timedelta(days=1))
    idx = np.searchsorted(days, ref.values, side="left").clip(max=len(days) - 1)
    out = heads.copy()
    out["trade_day"] = days[idx]
    return out[keep.values]


def load_prices():
    p = pd.read_csv(os.path.join(HIST, "prices_2009_2020.csv.gz"), parse_dates=["date"])
    p = p[p["open"] > 0]
    p["ret"] = p["close"] / p["open"] - 1
    return p


# ---------------------------------------------------------------- 2. daily portfolios
def trading_days(prices):
    return np.sort(prices.loc[prices["ticker"] == "SPY", "date"].unique())


def run(heads, prices, method, filter_fn=None, exact=False):
    """Daily P&L of the rule: long good news, short bad news, open to close.
    exact=False: headline of day D (no time) -> traded on D+1.  exact=True: the live rule."""
    days = trading_days(prices)
    if exact:
        heads = live_rule_days(heads[heads["date"].astype(str).str.len() > 19], days)
    else:
        heads = heads.copy()
        heads["trade_day"] = days[np.searchsorted(days, heads["day"].values, side="right").clip(max=len(days) - 1)]
        heads = heads[heads["trade_day"] > heads["day"]]
    signal = heads.groupby(["trade_day", "ticker"])[method].mean()
    px = prices.set_index(["date", "ticker"])
    signal = signal[signal.index.isin(px.index)]
    rows, by_stock = [], []
    for day, s in signal.groupby(level=0):
        s = s.droplevel(0)
        today = px.loc[day].loc[s.index]
        s = s[today["open"] >= MIN_PRICE]
        if filter_fn is not None:
            s = s[filter_fn(s.index)]
        book = build_book(s)
        if book.empty:
            continue
        r = today.loc[book.index, "ret"].clip(-0.5, 0.5)       # a few bad prints in old Yahoo data
        pnl = book * r
        costs = COST_BP / 1e4 * book.abs().sum() * 2
        rows.append({"date": day, "gross": pnl.sum(), "costs": costs, "net": pnl.sum() - costs,
                     "long": pnl[book > 0].sum(), "short": pnl[book < 0].sum(),
                     "n_long": (book > 0).sum(), "n_short": (book < 0).sum()})
    return pd.DataFrame(rows).set_index("date")


# ---------------------------------------------------------------- 3. statistics
def summary(pnl, spy):
    r = pnl["net"] / CAPITAL
    g = pnl["gross"] / CAPITAL
    cum = pnl["net"].cumsum()
    x = sm.add_constant(spy.reindex(r.index).fillna(0))
    beta = sm.OLS(r, x).fit().params.iloc[1]
    return {"days": len(r),
            "gross return %/yr": 100 * g.mean() * 252,
            "net return %/yr": 100 * r.mean() * 252,
            "vol %/yr": 100 * r.std() * np.sqrt(252),
            "Sharpe gross": g.mean() / g.std() * np.sqrt(252),
            "Sharpe net": r.mean() / r.std() * np.sqrt(252),
            "t-stat net": r.mean() / r.std() * np.sqrt(len(r)),
            "max drawdown $": (cum - cum.cummax()).min(),
            "hit rate %": 100 * (r > 0).mean(),
            "names long/day": pnl["n_long"].mean(), "names short/day": pnl["n_short"].mean(),
            "beta to SPY": beta,
            "long leg $/yr": pnl["long"].mean() * 252, "short leg $/yr": pnl["short"].mean() * 252}


def reaction_profile(heads, prices):
    """Average return of stocks with good news minus stocks with bad news, step by step.
    Only the last two steps can be traded with date-only headlines."""
    days = trading_days(prices)
    p = prices.sort_values(["ticker", "date"]).copy()
    p["prev_close"] = p.groupby("ticker")["close"].shift(1)
    p["next_open"] = p.groupby("ticker")["open"].shift(-1)
    p["next_close"] = p.groupby("ticker")["close"].shift(-1)
    p = p[p["open"] >= MIN_PRICE].set_index(["date", "ticker"])
    steps = {"day D (close D-1 to close D)": p["close"] / p["prev_close"] - 1,
             "night (close D to open D+1)": p["next_open"] / p["close"] - 1,
             "D+1 open to close (my trade)": p["next_close"] / p["next_open"] - 1}
    h = heads.copy()
    h["d"] = days[np.searchsorted(days, h["day"].values, side="left").clip(max=len(days) - 1)]
    out = {}
    for m in NAMES:
        sig = h.groupby(["d", "ticker"])[m].mean()
        sig.index.names = ["date", "ticker"]
        row = {}
        for k, r in steps.items():
            x = pd.concat([sig.rename("s"), r.clip(-0.5, 0.5).rename("r")], axis=1, join="inner").dropna()
            row[k] = 1e4 * (x.loc[x["s"] > 0, "r"].mean() - x.loc[x["s"] < 0, "r"].mean())
        out[NAMES[m]] = row
    return pd.DataFrame(out)


def main():
    os.makedirs(RES, exist_ok=True)
    heads, prices = load_headlines(), load_prices()
    spy = prices[prices["ticker"] == "SPY"].set_index("date")["ret"]
    sp500 = set(pd.read_csv(os.path.join(HERE, "data", "universe.csv"))["ticker"])
    print(f"{len(heads):,} headlines on {heads['ticker'].nunique():,} stocks, "
          f"{heads['day'].min():%Y-%m-%d} to {heads['day'].max():%Y-%m-%d}")
    print("Share of good / neutral / bad headlines:")
    for m in NAMES:
        v = heads[m].value_counts(normalize=True)
        print(f"  {NAMES[m]:14s} good {v.get(1, 0):.0%}  neutral {v.get(0, 0):.0%}  bad {v.get(-1, 0):.0%}")
    agree = (heads["lm"] == heads["finbert"]).mean()
    print(f"  The two readers give the same answer on {agree:.0%} of the headlines\n")

    tests = {}
    for m in NAMES:
        tests[NAMES[m]] = run(heads, prices, m)
        tests[NAMES[m] + ", S&P 500 stocks"] = run(heads, prices, m, lambda ix: ix.isin(sp500))
        tests[NAMES[m] + ", other stocks"] = run(heads, prices, m, lambda ix: ~ix.isin(sp500))
        tests[NAMES[m] + ", live rule (timed headlines)"] = run(heads, prices, m, exact=True)
    table = pd.DataFrame({k: summary(v, spy) for k, v in tests.items()}).T
    pd.set_option("display.width", 200)
    print(table.round(2).to_string())
    table.round(3).to_csv(os.path.join(RES, "summary.csv"))

    # Sharpe by year (net)
    years = pd.DataFrame({k: v["net"].groupby(v.index.year).apply(
        lambda x: x.mean() / x.std() * np.sqrt(252)) for k, v in tests.items() if "," not in k})
    print("\nNet Sharpe by year:\n" + years.round(2).to_string())
    years.round(3).to_csv(os.path.join(RES, "sharpe_by_year.csv"))

    # when does the price move? good-minus-bad average return around the headline date
    prof = reaction_profile(heads, prices)
    print("\nGood news minus bad news, average return in bp (date-only headlines, day D):\n" + prof.round(1).to_string())
    prof.round(2).to_csv(os.path.join(RES, "reaction_profile.csv"))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    prof.plot.bar(ax=ax, rot=0); ax.axhline(0, color="grey", lw=0.5)
    ax.set_ylabel("good minus bad, average return (bp)")
    ax.set_title("The news is in the price before I can trade it (2009-2020)")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "3_reaction_profile.png"), dpi=130)

    # figure 1: cumulative P&L
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for k in NAMES.values():
        ax[0].plot(tests[k]["gross"].cumsum() / 1e3, label=k)
        ax[1].plot(tests[k]["net"].cumsum() / 1e3, label=k)
    for a, t in zip(ax, ["Before costs", "After costs (5 bp per side)"]):
        a.set_title(t); a.set_ylabel("cumulative P&L, k\\$ (1 M\\$ book)"); a.axhline(0, color="grey", lw=0.5); a.legend()
    fig.suptitle("News sentiment long/short, open to close the day after the headline, 2009-2020")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "1_cumulative_pnl.png"), dpi=130)

    # figure 2: long leg vs short leg (gross)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    legs = pd.DataFrame({k: [tests[k]["long"].sum() / 1e3, tests[k]["short"].sum() / 1e3] for k in NAMES.values()},
                        index=["long good news", "short bad news"])
    legs.plot.bar(ax=ax, rot=0); ax.set_ylabel("total gross P&L 2009-2020, k\\$"); ax.axhline(0, color="grey", lw=0.5)
    ax.set_title("Where the money comes from"); fig.tight_layout(); fig.savefig(os.path.join(RES, "2_legs.png"), dpi=130)
    return tests, table


if __name__ == "__main__":
    main()
