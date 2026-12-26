# Trading the news with an LLM (live)

**Live:** every morning before the New York open, Claude Haiku 5.5 reads the overnight headlines
on the S&P 500 stocks and decides if each one is good or bad news. I buy the good news, sell short
the bad news, and close everything at the close. The positions are committed here before the open,
next to two older NLP readers (FinBERT and a finance dictionary) that trade the same headlines.

I am a student in market finance and I am very interested in AI. With this project I want to
show how an LLM can be used in a real trading process, with the same discipline as any other
signal: frozen rules, a control group, costs, and a live test that cannot be faked.

Inspired by Lopez-Lira & Tang (2023), *Can ChatGPT Forecast Stock Price Movements? Return
Predictability and Large Language Models*. They ask ChatGPT if a headline is good or bad for a
stock and find that a long/short portfolio built on the answers earns high returns over the next
day, while older NLP methods do much less well.

---

## 1. How I use AI in this project

### The pipeline, every morning (`live.py`)

```
Yahoo Finance news        Three readers score each headline         Three books, same rule
(4 pm yesterday ->   ->   +1 good / 0 neutral / -1 bad          ->   long good news, short bad
 7:30 am today)           1. Claude Haiku 5.5  (the strategy)        news, 1 M$, open to close
                          2. FinBERT           (control)
                          3. LM dictionary     (control)
```

### Reader 1: the LLM (`llm_scorer.py`)

- **Model:** Claude Haiku 5.5 (`claude-haiku-5-5`) through the Anthropic API. It is the smallest
  and cheapest Claude model, and the task (read a sentence, give a label) does not need a bigger one.
- **One call per company**, with all of its headlines of the night, numbered. The prompt follows
  the paper: *"You are a financial expert with stock recommendation experience. For each headline,
  answer whether it is good, bad or neutral news for the stock price of {company} in the short term."*
- **Structured output.** I do not read free text. The API is given a JSON schema
  (`{"answers": [{"number": 1, "news": "good" | "bad" | "neutral", "reason": "..."}]}`)
  and checks that the answer follows it. So every headline gets exactly one label and one
  sentence, and the code never has to guess what the model meant.
- **The reason is saved.** Every morning, `live/headlines/` keeps each headline with Claude's label
  and its one-sentence explanation. This makes the model auditable: after a bad trade I can read
  why it said "good".
- **Cost:** about 400 input tokens and 100 output tokens per company, around 250 companies with
  news per morning: a few cents a day, about 2 $ a month.
- **Frozen.** The model, the prompt and the settings are in [RULES.md](RULES.md). A hash of the
  prompt is written in every output file, so anyone can check it never changed. A new model or a
  new prompt is a new version of the strategy (v2), never a silent edit.

### Why an LLM should do better than older NLP

The two controls read the *tone* of the sentence. The LLM is asked a different question: what does
this news *mean for this company's stock*. Two headlines from the morning of 30 November 2026
show the difference:

| Headline (ticker) | Dictionary | FinBERT | What the question really is |
|---|---|---|---|
| "3 Australian Dividend Stocks With Yield Up To 3%" (KO) | neutral | **good** | the article is not about Coca-Cola at all |
| "How Strong Buy Upgrade Will Impact APA Stock Investors" (APA) | **good** | neutral | an analyst upgrade is good news for APA |

FinBERT sees "dividend" and "yield" and says positive; the dictionary misses the word "upgrade".
The prompt asks Claude to say "neutral" when a headline is not really about the company, and to
reason about the impact on the price. On this morning, the dictionary and FinBERT agreed on only
57% of the 664 headlines, so the reader really matters.

### Reader 2 and 3: the controls (`nlp_baselines.py`)

- **Loughran-McDonald dictionary (2011):** 354 positive and 2,355 negative words written for
  finance. More positive words than negative words = good. No AI at all.
- **FinBERT (2019):** a small BERT model (110 M parameters) fine-tuned to classify financial
  sentences as positive, negative or neutral. Free, runs on a CPU.

Both give +1 / 0 / -1, exactly like Claude, and go through the same portfolio rule. The only thing
that changes between the three books is the reader. This is the cleanest way to measure what the
LLM adds.

### Why the LLM is tested live and not in a backtest

Claude was trained on text from the internet up to its training date. If I show it "Apple beats estimates" from
2019, it may remember what Apple's stock did next. A backtest would then measure the model's
memory, not its reading, and would look much better than reality (look-ahead bias). The only clean
test is on headlines published **after** the model was trained, in real time. That is why the
LLM strategy starts with a live track record, and the backtest uses only the two older readers.

---

## 2. Control backtest, 2009-2020 (`backtest.py`)

**Data.** 1.4 million Benzinga headlines on 6,000 US stocks (Kaggle "Massive Stock News Analysis
DB for NLP Backtests"), Yahoo open and close prices for the 2,065 stocks Yahoo still has. After
removing list articles ("71 biggest movers") and stocks under 5 $: 930,000 headlines.

**One problem with the data.** 96% of the headlines only have a date, not a time. A headline of
day D may have been published at 3 pm, after the move. So the backtest trades it at the open of
D+1 and closes at the close of D+1, one day later than the live rule.

**Result: before costs nothing significant, after costs a disaster.**

| Reader | Gross return / yr | Gross Sharpe | Net return / yr (5 bp per side) | Net Sharpe | Hit rate |
|---|---|---|---|---|---|
| LM dictionary | +1.6% | 0.24 | -21.9% | -3.2 | 41% |
| FinBERT | +0.7% | 0.11 | -23.8% | -4.0 | 39% |
| FinBERT, S&P 500 stocks only | +1.6% | 0.31 | -19.1% | -3.7 | 40% |
| FinBERT, exact live rule (the 4% of headlines with a time, mostly 2020) | +3.1% | 0.34 | -3.3% | -0.4 | 51% |

The book trades 1 M$ in and 1 M$ out every day, so costs are 10 bp of capital a day, or 25% a
year. The signal earns about 1 bp a day. A news strategy has to earn more than 10 bp a day just to
break even: this is the first number a fund would ask for.

![cumulative P&L](results/1_cumulative_pnl.png)

**Why it does not work: the news is already in the price.** For each step around the headline
date, I compute the average return of stocks with good news minus stocks with bad news:

| Step | LM dictionary | FinBERT |
|---|---|---|
| Day D (close D-1 to close D) | +183 bp | +212 bp |
| Night (close D to open D+1) | +30 bp | +32 bp |
| **Day D+1, open to close (my trade)** | **+1 bp** | **+3 bp** |

![reaction profile](results/3_reaction_profile.png)

The two readers do understand the news: stocks with good headlines beat stocks with bad headlines
by about 2% on the day of the news. But almost all of it happens on day D (part of it is even
*before* the headline, since many headlines describe the move: "shares jump after earnings").
What is left by the next open is close to zero.

**What this means for the live test.** It tells me exactly what the LLM must do to be useful:
1. **be fast:** read the news of the night before the open, not one day later (the live rule);
2. **be better than tone:** the controls catch the obvious news that is priced at once; the LLM has
   to find the news whose meaning is less obvious, which the market digests more slowly (the paper
   finds this mostly in small stocks and in bad news);
3. **beat 10 bp a day of costs**, which no reader did here.

---

## 3. Live track record

The three books start on the first trading morning after the rules were published
(2 December 2026). Fictitious capital 1,000,000 $, rules frozen in [RULES.md](RULES.md).
Week by week results: [LIVE.md](LIVE.md). Raw files: [positions](live/positions/),
[headlines with Claude's reasons](live/headlines/), [daily P&L](live/daily_pnl.csv).

| Since 3 Dec 2026, updated 25 Dec 2026 | Claude Haiku 5.5 | FinBERT | LM dictionary |
|---|---|---|---|
| Days traded | 14 | 14 | 14 |
| Days with no book (GitHub late) | 2 | 2 | 2 |
| Net P&L since start | -1.21% (-12,087 $) | -1.46% (-14,632 $) | +0.19% (+1,885 $) |
| NAV (start 1,000,000 USD) | 987,913 | 985,368 | 1,001,885 |
| Net Sharpe (annualised) | -5.43 | -8.35 | 0.88 |
| Last week (25 Dec) | -0.97% | -0.80% | -0.67% |

How it runs: GitHub Actions starts `live.py` every trading morning at 7:15 am New York (an outside alarm, cron-job.org, presses "Run workflow",
because GitHub's own schedule started the runs hours late), and commits the files. Days with no book are listed in `live/missed_days.csv`. The commit time proves the positions were known before
the open. With a Sharpe of 2, about one year of daily data is needed for a t-stat of 2, so no
conclusion before 6 months.

---

## 4. How to run

```bash
pip install -r requirements.txt

# live (needs an Anthropic API key; without one, only FinBERT and the dictionary run)
export ANTHROPIC_API_KEY=...
python live.py              # P&L of the past days + today's positions
python live.py week         # weekly summary to paste in LIVE.md

# control backtest
python download_history.py  # once: headlines, prices and FinBERT scores (~2 h on a CPU, 10 min on Colab GPU)
python backtest.py

python -m pytest tests/
```

To run the live book on GitHub: add the key in *Settings > Secrets and variables > Actions*
under the name `ANTHROPIC_API_KEY`. The workflow is in `.github/workflows/daily.yml`.

| File | What it does |
|---|---|
| `news.py` | gets the headlines of the night from Yahoo Finance |
| `llm_scorer.py` | the prompt, the JSON schema and the call to Claude |
| `nlp_baselines.py` | the dictionary and FinBERT |
| `live.py` | builds the three books, computes the P&L, writes the weekly summary |
| `backtest.py` | control backtest 2009-2020 |
| `RULES.md` / `LIVE.md` | frozen rules / weekly track record |
