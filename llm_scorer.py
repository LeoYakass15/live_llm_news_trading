"""
Step 2: an LLM reads the headlines and says if each one is good or bad news for the stock.

This is the idea of Lopez-Lira & Tang (2023), "Can ChatGPT Forecast Stock Price Movements?".
They ask the model one simple question per headline and trade on the answer. I do the same with
Claude Haiku 5.5 (Anthropic API), the smallest and cheapest Claude model:

  - one API call per company, with all of its headlines of the night, numbered;
  - the answer must follow a fixed JSON schema (checked by the API), so I never parse free text:
        for each headline -> "good", "bad" or "neutral" + one short sentence;
  - good = +1, bad = -1, neutral = 0. The stock signal is the average over its headlines.

Cost: about 400 input tokens and 100 output tokens per company, ~200 companies with news per
morning -> a few cents a day, around 2 $ a month.

The prompt and the model are frozen (RULES.md). Changing either one is a new version (v2).
"""
import hashlib
from typing import Literal
from pydantic import BaseModel

MODEL = "claude-haiku-5-5"
EFFORT = "low"          # a short classification: no need for the model to think long

PROMPT = """You are a financial expert with stock recommendation experience.

Below are news headlines about {company} (ticker {ticker}), published since the last market close.
For each headline, answer whether it is good, bad or neutral news for the stock price of
{company} in the short term (today's trading session). Use "neutral" if the headline is
uncertain or not really about {company}.
Judge only from the headline itself. Do not use any memory of what happened after it.

For each headline give its number, your answer and one short sentence that explains it.

Headlines:
{headlines}"""

PROMPT_ID = hashlib.sha256(PROMPT.encode()).hexdigest()[:12]   # printed in every output file
TO_SCORE = {"good": 1, "neutral": 0, "bad": -1}


class Answer(BaseModel):
    number: int
    news: Literal["good", "bad", "neutral"]
    reason: str


class Answers(BaseModel):
    """The JSON Claude must return (the API checks it against this schema)."""
    answers: list[Answer]


def score_company(client, ticker, company, headlines):
    """One API call. Returns a list of (score, reason) in the same order as the headlines."""
    numbered = "\n".join(f"{i + 1}. {h}" for i, h in enumerate(headlines))
    response = client.messages.parse(
        model=MODEL,
        max_tokens=4000,
        output_config={"effort": EFFORT},
        messages=[{"role": "user", "content": PROMPT.format(company=company, ticker=ticker,
                                                           headlines=numbered)}],
        output_format=Answers,
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        return [(None, "no answer")] * len(headlines)
    by_number = {a.number: a for a in response.parsed_output.answers}
    out = []
    for i in range(len(headlines)):
        a = by_number.get(i + 1)
        out.append((TO_SCORE[a.news], a.reason) if a else (None, "missing"))
    return out


def score_headlines(news, universe):
    """Adds the columns llm (+1 / 0 / -1) and llm_reason to the table of headlines."""
    import anthropic
    client = anthropic.Anthropic()                       # reads ANTHROPIC_API_KEY
    names = dict(zip(universe["ticker"], universe["company"]))
    news = news.copy()
    news["llm"], news["llm_reason"] = None, ""
    for ticker, rows in news.groupby("ticker"):
        try:
            result = score_company(client, ticker, names.get(ticker, ticker), list(rows["headline"]))
        except Exception as e:                           # API down: the stock simply has no LLM score
            result = [(None, f"error: {type(e).__name__}")] * len(rows)
        news.loc[rows.index, "llm"] = [s for s, _ in result]
        news.loc[rows.index, "llm_reason"] = [r for _, r in result]
    news["llm_model"], news["prompt_id"] = MODEL, PROMPT_ID
    return news
