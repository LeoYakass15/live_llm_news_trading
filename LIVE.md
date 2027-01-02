# Live track record, week by week

Paper book of 1,000,000 USD, rules frozen in [RULES.md](RULES.md). Every trading morning,
GitHub Actions collects the headlines of the night on the S&P 500 stocks, three readers score
them (Claude Haiku 5.5, FinBERT, Loughran-McDonald dictionary), and the three long/short books
are committed before the open ([positions](live/positions/), [headlines and Claude's reasons](live/headlines/),
[daily P&L](live/daily_pnl.csv)). The newest week is on top.

| Week ending | Claude, net | FinBERT, net | Dictionary, net | Claude NAV (USD) | Comment |
|---|---|---|---|---|---|
| 1 Jan 2027 | -0.27% | -0.21% | +0.11% | 985,203 | 4 days traded; S&P 500 open-to-close -1.51% |
| 25 Dec 2026 | -0.97% | -0.80% | -0.67% | 987,913 | 4 days traded; S&P 500 open-to-close +1.30% |
| 18 Dec 2026 | -0.18% | -0.85% | -0.04% | 997,609 | 5 days traded; S&P 500 open-to-close +0.81% |
| 11 Dec 2026 | -0.15% | +0.25% | +0.72% | 999,404 | 4 days traded, no book on Mon 7; S&P 500 open-to-close -1.11% |
| 4 Dec 2026 | +0.09% | -0.06% | +0.19% | 1,000,902 | 1 day traded, no book on Thu 3; S&P 500 open-to-close -0.82% |

---

## Note: Thursday 3 December 2026, no book

GitHub Actions did not start the run before the open on Thursday (scheduled runs can be hours late),
so there is no book for that day. It is a missing day, not a day at 0. The book of Friday 4 December
was written at 3:05 am New York, before the open, so it counts. From Monday 7 December the
workflow tries 4 times every morning (see the note at the end of [RULES.md](RULES.md)).

---

## Before launch: Wednesday 2 December 2026

The rules, the prompt and the control backtest are published. The first live book is the one
committed by GitHub Actions on the first trading morning after this commit.
