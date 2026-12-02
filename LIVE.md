# Live track record, week by week

Paper book of 1,000,000 USD, rules frozen in [RULES.md](RULES.md). Every trading morning,
GitHub Actions collects the headlines of the night on the S&P 500 stocks, three readers score
them (Claude Haiku 5.5, FinBERT, Loughran-McDonald dictionary), and the three long/short books
are committed before the open ([positions](live/positions/), [headlines and Claude's reasons](live/headlines/),
[daily P&L](live/daily_pnl.csv)). The newest week is on top.

| Week ending | Claude, net | FinBERT, net | Dictionary, net | Claude NAV (USD) | Comment |
|---|---|---|---|---|---|
| | | | | | |

---

## Before launch: Wednesday 2 December 2026

The rules, the prompt and the control backtest are published. The first live book is the one
committed by GitHub Actions on the first trading morning after this commit.
