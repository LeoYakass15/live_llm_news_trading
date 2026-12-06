"""
Live track record. GitHub Actions runs this file every morning before the 9:30 New York open,
with 4 tries between 6:47 and 8:47 New York time (GitHub often starts scheduled runs late).
The first run writes the book; the later runs see it and only update the P&L. See RULES.md.

    python live.py           -> 1) P&L of the past days, 2) today's positions (if the market opens)
    python live.py week      -> summary of the current week, to paste in LIVE.md (Saturday)
    python live.py week 2026-12-11   -> summary of the week that ends on that Friday

Every morning:
  1. headlines about each S&P 500 stock since yesterday's 4:00 pm close    (news.py)
  2. three readers score each headline +1 / 0 / -1:
        Claude Haiku 5.5 (the strategy), FinBERT and the Loughran-McDonald dictionary (controls)
  3. three portfolios with the same rule: long the stocks with good news, short the bad news
  4. the files are committed to GitHub before the open: the time of the commit is the proof
     that the positions were known before the market moved
The next morning, the P&L of yesterday is computed from Yahoo open and close prices.
"""
import os
import sys
import numpy as np
import pandas as pd
import holidays
import yfinance as yf

import news as news_mod
import nlp_baselines

CAPITAL = 1_000_000          # fictitious book: 500 k$ long + 500 k$ short every day
LEG = CAPITAL / 2
MAX_NAME = 0.05 * CAPITAL    # at most 50 k$ on one stock
COST_BP = 5                  # per side: I pay it when I buy at the open and again at the close
LAST_MINUTE = "09:25"        # positions written later than this are not traded
START = "2026-12-03"         # first trading day of the live track record
NY = "America/New_York"
METHODS = ["llm", "finbert", "lm"]
NAMES = {"llm": "Claude Haiku 5.5", "finbert": "FinBERT", "lm": "LM dictionary"}

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.join(HERE, "live")
PNL_FILE = os.path.join(LIVE, "daily_pnl.csv")
STOCK_FILE = os.path.join(LIVE, "pnl_by_stock.csv")
MISSED_FILE = os.path.join(LIVE, "missed_days.csv")
NYSE = holidays.NYSE(years=range(2026, 2031))


def is_trading_day(day):
    return day.weekday() < 5 and day not in NYSE


def previous_trading_day(day):
    day = day - pd.Timedelta(days=1)
    while not is_trading_day(day.date()):
        day -= pd.Timedelta(days=1)
    return day


# ---------------------------------------------------------------- the portfolio rule (RULES.md)
def build_book(signal):
    """signal: Series ticker -> average score. Returns dollars per ticker (+ long, - short)."""
    longs, shorts = signal[signal > 0].index, signal[signal < 0].index
    book = {}
    for side, names in [(1, longs), (-1, shorts)]:
        if len(names):
            size = min(LEG / len(names), MAX_NAME)
            for t in names:
                book[t] = side * size
    return pd.Series(book, dtype=float)


def morning(now):
    today = now.normalize()
    if not is_trading_day(today.date()):
        print(f"{today:%A %d %B %Y}: market closed, no positions.")
        return
    out_pos = os.path.join(LIVE, "positions", f"{today:%Y-%m-%d}.csv")
    if os.path.exists(out_pos):
        print("Positions already written today: I only update the P&L.")
        return
    if now.strftime("%H:%M") > LAST_MINUTE:
        print(f"It is {now:%H:%M} in New York, after {LAST_MINUTE}: too late for a book today.")
        return
    universe = pd.read_csv(os.path.join(HERE, "data", "universe.csv"))
    start = (previous_trading_day(today) + pd.Timedelta(hours=16)).tz_convert("UTC")
    heads = news_mod.get_headlines(universe, start, now.tz_convert("UTC"))
    print(f"{len(heads)} headlines on {heads['ticker'].nunique()} stocks since {start.tz_convert(NY):%a %d %b %H:%M} NY")
    if heads.empty:
        return

    # the three readers
    heads["lm"] = [nlp_baselines.lm_score(h) for h in heads["headline"]]
    heads["finbert"] = nlp_baselines.finbert_scores(heads["headline"])
    if os.environ.get("ANTHROPIC_API_KEY"):
        import llm_scorer
        heads = llm_scorer.score_headlines(heads, universe)
    else:
        print("No ANTHROPIC_API_KEY: the LLM book is empty today (controls only).")
        heads["llm"], heads["llm_reason"] = None, "no API key"

    written = pd.Timestamp.now(tz=NY)
    late = written.strftime("%H:%M") > LAST_MINUTE
    rows = []
    for m in METHODS:
        signal = heads.dropna(subset=[m]).groupby("ticker")[m].apply(lambda s: s.astype(float).mean())
        n_heads = heads.dropna(subset=[m]).groupby("ticker").size()
        book = pd.Series(dtype=float) if late else build_book(signal)
        for t, dollars in book.items():
            rows.append({"date": today.date(), "method": m, "ticker": t, "signal": round(signal[t], 3),
                         "n_headlines": n_heads[t], "dollars": round(dollars, 2)})
    os.makedirs(os.path.join(LIVE, "positions"), exist_ok=True)
    os.makedirs(os.path.join(LIVE, "headlines"), exist_ok=True)
    pd.DataFrame(rows, columns=["date", "method", "ticker", "signal", "n_headlines", "dollars"]).to_csv(out_pos, index=False)
    heads.to_csv(os.path.join(LIVE, "headlines", f"{today:%Y-%m-%d}.csv"), index=False)
    print(f"Positions written at {written:%H:%M} NY" + (" -> TOO LATE, no trade today" if late else ""))
    for m in METHODS:
        b = [r for r in rows if r["method"] == m]
        print(f"  {NAMES[m]:17s} long {sum(r['dollars'] > 0 for r in b):3d}  short {sum(r['dollars'] < 0 for r in b):3d}")


# ---------------------------------------------------------------- P&L of the past days
def open_close(tickers, day):
    yahoo = [news_mod.yahoo_ticker(t) for t in tickers]
    p = yf.download(yahoo, start=day, end=day + pd.Timedelta(days=1), auto_adjust=False,
                    progress=False, group_by="column")
    if p.empty:
        return pd.Series(dtype=float)
    ret = (p["Close"].iloc[0] / p["Open"].iloc[0] - 1)
    ret.index = [t.replace("-", ".") if t.replace("-", ".") in tickers else t for t in ret.index]
    return ret


def update_pnl(now):
    done = pd.read_csv(PNL_FILE)["date"].astype(str).tolist() if os.path.exists(PNL_FILE) else []
    folder = os.path.join(LIVE, "positions")
    files = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    for f in files:
        day = pd.Timestamp(f[:10])
        if f[:10] in done or day.tz_localize(NY) + pd.Timedelta(hours=16, minutes=30) > now:
            continue                                     # already done, or today not closed yet
        pos = pd.read_csv(os.path.join(folder, f))
        tickers = sorted(set(pos["ticker"]) | {"SPY"})
        ret = open_close(tickers, day)
        if ret.empty:
            print(f"{f[:10]}: no prices yet")
            continue
        pos["ret"] = pos["ticker"].map(ret).fillna(0.0)          # no price (halt): counted as 0
        pos["pnl"] = pos["dollars"] * pos["ret"]
        pos[["date", "method", "ticker", "dollars", "ret", "pnl"]].to_csv(
            STOCK_FILE, mode="a", header=not os.path.exists(STOCK_FILE), index=False)
        rows = []
        for m in METHODS:
            p = pos[pos["method"] == m]
            costs = COST_BP / 1e4 * p["dollars"].abs().sum() * 2
            rows.append({"date": f[:10], "method": m, "n_long": int((p["dollars"] > 0).sum()),
                         "n_short": int((p["dollars"] < 0).sum()), "gross": round(p["pnl"].sum(), 2),
                         "costs": round(costs, 2), "net": round(p["pnl"].sum() - costs, 2),
                         "spy_open_close": round(ret.get("SPY", np.nan), 5)})
        pd.DataFrame(rows).to_csv(PNL_FILE, mode="a", header=not os.path.exists(PNL_FILE), index=False)
        print(f"{f[:10]}: " + "  ".join(f"{NAMES[r['method']]} {r['net']:+,.0f} $" for r in rows))


# ---------------------------------------------------------------- days with no book
def log_missed_days(now):
    """A trading day with no positions file (GitHub ran too late, or not at all) is written in
    live/missed_days.csv. It is not a trade and not a P&L of 0: the day is simply missing."""
    done = pd.read_csv(MISSED_FILE)["date"].astype(str).tolist() if os.path.exists(MISSED_FILE) else []
    last = now.normalize().tz_localize(None)
    if now.strftime("%H:%M") <= LAST_MINUTE:
        last -= pd.Timedelta(days=1)                     # today can still get its book
    rows = []
    for day in pd.bdate_range(START, last):
        d = f"{day:%Y-%m-%d}"
        if is_trading_day(day.date()) and d not in done \
                and not os.path.exists(os.path.join(LIVE, "positions", d + ".csv")):
            rows.append({"date": d, "reason": "no book before 9:25 NY (GitHub Actions late or skipped)"})
            print(f"{d}: no book, written in missed_days.csv")
    if rows:
        pd.DataFrame(rows).to_csv(MISSED_FILE, mode="a", header=not os.path.exists(MISSED_FILE), index=False)


# ---------------------------------------------------------------- weekly summary for LIVE.md
def stats(net):
    """Sharpe and t-stat of the daily P&L (on the 1 M$ book)."""
    r = net / CAPITAL
    if len(r) < 2 or r.std() == 0:
        return np.nan, np.nan
    sharpe = r.mean() / r.std() * np.sqrt(252)
    return sharpe, r.mean() / r.std() * np.sqrt(len(r))


def week(friday):
    pnl = pd.read_csv(PNL_FILE, parse_dates=["date"])
    monday = friday - pd.Timedelta(days=4)
    wk = pnl[(pnl["date"] >= monday) & (pnl["date"] <= friday)]
    print(f"## Week of {monday:%d %B} to {friday:%d %B %Y}\n")
    print("| Reader | Days | Net P&L week | Net P&L since start | NAV | Sharpe since start | t-stat |")
    print("|---|---|---|---|---|---|---|")
    for m in METHODS:
        all_m = pnl[(pnl["method"] == m) & (pnl["date"] <= friday)]
        w = wk[wk["method"] == m]
        s, t = stats(all_m["net"])
        print(f"| {NAMES[m]} | {len(w)} | {w['net'].sum():+,.0f} $ | {all_m['net'].sum():+,.0f} $ | "
              f"{CAPITAL + all_m['net'].sum():,.0f} $ | {s:.2f} | {t:.2f} |")
    if os.path.exists(MISSED_FILE):
        missed = pd.read_csv(MISSED_FILE, parse_dates=["date"])
        missed = missed[(missed["date"] >= monday) & (missed["date"] <= friday)]
        if len(missed):
            print("\nDays with no book (GitHub Actions ran too late): "
                  + ", ".join(f"{d:%A %d}" for d in missed["date"]))
    if os.path.exists(STOCK_FILE):
        st = pd.read_csv(STOCK_FILE, parse_dates=["date"])
        st = st[(st["method"] == "llm") & (st["date"] >= monday) & (st["date"] <= friday)]
        if len(st):
            print("\nBest and worst Claude trades of the week:\n")
            for _, r in pd.concat([st.nlargest(3, "pnl"), st.nsmallest(3, "pnl")]).iterrows():
                h = pd.read_csv(os.path.join(LIVE, "headlines", f"{r['date']:%Y-%m-%d}.csv"))
                h = h[h["ticker"] == r["ticker"]].iloc[0]
                side = "long" if r["dollars"] > 0 else "short"
                print(f"- {r['date']:%a %d} {side} {r['ticker']} ({r['ret']:+.1%}, {r['pnl']:+,.0f} $): "
                      f"\"{h['headline']}\" -> Claude: {h.get('llm_reason', '')}")


def update_readme(pnl, missed, friday):
    """Rewrite the summary table of section 3 in README.md (since the start, up to that Friday)."""
    pnl = pnl[(pnl["date"] >= pd.Timestamp(START)) & (pnl["date"] <= friday)]
    last_week = pnl[pnl["date"] >= friday - pd.Timedelta(days=4)]
    n_missed = sum(pd.Timestamp(d) <= friday for d in missed)
    rows = {"Days traded": [], "Days with no book (GitHub late)": [], "Net P&L since start": [],
            "NAV (start 1,000,000 USD)": [], "Net Sharpe (annualised)": [], f"Last week ({friday.day} {friday:%b})": []}
    for m in METHODS:
        p = pnl[pnl["method"] == m]
        s, _ = stats(p["net"])
        rows["Days traded"].append(str(int((p["n_long"] + p["n_short"] > 0).sum())))
        rows["Days with no book (GitHub late)"].append(str(n_missed))
        rows["Net P&L since start"].append(f"{p['net'].sum() / CAPITAL:+.2%} ({p['net'].sum():+,.0f} $)")
        rows["NAV (start 1,000,000 USD)"].append(f"{CAPITAL + p['net'].sum():,.0f}")
        rows["Net Sharpe (annualised)"].append("-" if np.isnan(s) else f"{s:.2f}")
        rows[f"Last week ({friday.day} {friday:%b})"].append(f"{last_week[last_week['method'] == m]['net'].sum() / CAPITAL:+.2%}")
    table = [f"| Since {pd.Timestamp(START).day} {pd.Timestamp(START):%b %Y}, updated {friday.day} {friday:%b %Y} "
             f"| Claude Haiku 5.5 | FinBERT | LM dictionary |", "|---|---|---|---|"]
    table += [f"| {name} | " + " | ".join(cells) + " |" for name, cells in rows.items()]

    readme_file = os.path.join(HERE, "README.md")
    lines = open(readme_file, encoding="utf-8").read().split("\n")
    top = [i for i, l in enumerate(lines) if l.endswith("| Claude Haiku 5.5 | FinBERT | LM dictionary |")]
    if not top:
        return
    end = top[0]
    while end < len(lines) and lines[end].startswith("|"):
        end += 1                                         # the old table ends at the first line without "|"
    lines[top[0]:end] = table
    open(readme_file, "w", encoding="utf-8").write("\n".join(lines))


def add_week_to_live_md(now):
    """Saturday: update the summary table of README.md and, once the P&L of every trading day of last week is known (or the day is in missed_days.csv),
    write the line of that week at the top of the table in LIVE.md. Never twice for the same week."""
    today = now.normalize().tz_localize(None)
    friday = today - pd.Timedelta(days=(today.weekday() - 4) % 7)
    if friday == today:
        friday -= pd.Timedelta(days=7)                   # this Friday is not finished yet
    monday = friday - pd.Timedelta(days=4)
    if friday < pd.Timestamp(START) or not os.path.exists(PNL_FILE):
        return
    pnl = pd.read_csv(PNL_FILE, parse_dates=["date"])
    missed = pd.read_csv(MISSED_FILE)["date"].astype(str).tolist() if os.path.exists(MISSED_FILE) else []
    days = [d for d in pd.bdate_range(max(monday, pd.Timestamp(START)), friday) if is_trading_day(d.date())]
    done = set(pnl["date"].dt.strftime("%Y-%m-%d")) | set(missed)
    if any(f"{d:%Y-%m-%d}" not in done for d in days):
        return                                           # a day of the week has no P&L yet

    update_readme(pnl, missed, friday)
    md_file = os.path.join(HERE, "LIVE.md")
    md = open(md_file, encoding="utf-8").read()
    if f"| {friday.day} {friday:%b %Y} |" in md:
        return                                           # this week is already in the table

    wk = pnl[(pnl["date"] >= monday) & (pnl["date"] <= friday)]
    cells = []
    for m in METHODS:
        cells.append(f"{wk[wk['method'] == m]['net'].sum() / CAPITAL:+.2%}")
    nav = CAPITAL + pnl[(pnl["method"] == "llm") & (pnl["date"] <= friday)]["net"].sum()
    claude = wk[wk["method"] == "llm"]
    traded = claude[claude["n_long"] + claude["n_short"] > 0]
    spy = traded["spy_open_close"]                         # S&P 500 on the same days
    comment = f"{len(traded)} day{'s' if len(traded) != 1 else ''} traded"
    missed_wk = [pd.Timestamp(d) for d in missed if monday <= pd.Timestamp(d) <= friday]
    if missed_wk:
        comment += ", no book on " + ", ".join(f"{d:%a} {d.day}" for d in missed_wk)
    comment += f"; S&P 500 open-to-close {(1 + spy).prod() - 1:+.2%}"
    line = f"| {friday.day} {friday:%b %Y} | {cells[0]} | {cells[1]} | {cells[2]} | {nav:,.0f} | {comment} |"

    header = "|---|---|---|---|---|---|\n"
    md = md.replace(header + "| | | | | | |\n", header)      # remove the empty first line
    md = md.replace(header, header + line + "\n", 1)            # newest week on top
    open(md_file, "w", encoding="utf-8").write(md)
    print("LIVE.md: " + line)


if __name__ == "__main__":
    now = pd.Timestamp.now(tz=NY)
    if len(sys.argv) > 1 and sys.argv[1] == "week":
        today = now.normalize().tz_localize(None)
        last_friday = today - pd.Timedelta(days=(today.weekday() - 4) % 7)
        week(pd.Timestamp(sys.argv[2]) if len(sys.argv) > 2 else last_friday)
    else:
        morning(now)        # first, because it must be committed before the open
        update_pnl(now)
        log_missed_days(now)
        add_week_to_live_md(now)    # Saturday: the line of the week in LIVE.md and the README table
