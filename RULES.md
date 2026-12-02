# Rules (v1, frozen on 2 December 2026)

These rules are written and committed **before the first live trade**. I do not change them
after seeing results. Any change (model, prompt, universe, sizing, costs) becomes a new
version, `RULES_v2.md`, with its own start date, and the v1 track record stays as it is.

## Universe
- The S&P 500 stocks listed in `data/universe.csv` (list of 30 November 2026, 503 tickers).

## Headlines
- Source: Yahoo Finance news search, one request per ticker (`news.py`).
- Window: from 4:00 pm New York on the previous trading day to the moment `live.py` runs.
- A headline counts for a stock only if Yahoo tags the stock and the article tags at most
  3 stocks (lists like "10 dividend stocks to buy" are dropped).

## The three readers
| | Reader | Frozen setting |
|---|---|---|
| Strategy | Claude Haiku 5.5 (`claude-haiku-5-5`), Anthropic API | prompt in `llm_scorer.py`, its hash is saved in every headlines file; effort `low`; one call per stock |
| Control 1 | FinBERT (`ProsusAI/finbert`) | label with the highest probability |
| Control 2 | Loughran-McDonald dictionary | more positive than negative words = good, and the opposite |

Each headline gets **+1 (good), 0 (neutral) or -1 (bad)**. The signal of a stock is the
average over its headlines of the night.

## Portfolio (the same for the three readers)
- Fictitious capital: **1,000,000 $**.
- Long the stocks with a signal above 0, short the stocks with a signal below 0.
- 500,000 $ long and 500,000 $ short, equal weights inside each leg, with at most
  50,000 $ on one stock (so with fewer than 10 names a leg is smaller than 500 k$).
- Buy (or sell short) at the **open**, close everything at the **close** of the same day.
- No position on a day with no headline, or if the positions are written after 9:25 am New York.
- If the API fails for a stock, that stock has no LLM signal that day (no retry with another model).

## Timing and proof
- GitHub Actions runs `live.py` at 12:30 UTC (7:30 am New York in winter, 8:30 am in summer),
  Monday to Saturday. The positions are committed to this repository before the open: the commit
  time is the proof that they were known before the market moved.
- Saturday: only the P&L of Friday.

## P&L
- Return of a stock = close / open - 1 (Yahoo daily prices). No price (trading halt) = 0.
- Costs: **5 bp per side** on each dollar traded (in at the open, out at the close), so 10 bp a day
  on the gross book. I report P&L before and after costs.
- Weekly summary in `LIVE.md` (`python live.py week`): P&L, Sharpe, t-stat of the three readers.

## What I will look at (decided now)
1. Net Sharpe and t-stat of the Claude book since the start.
2. Is Claude better than FinBERT and the dictionary on the same headlines and the same days?
3. Does the money come from the long leg or the short leg (the paper finds: bad news, short leg)?
4. Correlation with the S&P 500 open-to-close return (the book should be close to market neutral).

No conclusion before 6 months. With a Sharpe of 2, about 1 year of daily data is needed for a
t-stat of 2.
