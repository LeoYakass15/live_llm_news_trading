"""
The two "old" NLP methods I compare the LLM with. They read the same headlines.

1. Loughran-McDonald dictionary (2011): a list of 354 positive and 2,355 negative words built
   for finance (in finance "liability" or "tax" are not negative words). A headline is +1 if it
   has more positive than negative words, -1 if the opposite, 0 otherwise. No AI at all.

2. FinBERT (Araci 2019, model ProsusAI/finbert): a small BERT language model (110 M parameters,
   ~1,000 times smaller than today's LLMs) fine-tuned to classify financial sentences as
   positive, negative or neutral. Free, runs on a laptop CPU. It reads the tone of the
   sentence, but it was not trained to think about what the news means for the stock price.

Both give +1 / 0 / -1 per headline, exactly like the LLM, so the three portfolios are built
with the same rule and only the "reader" changes.
"""
import re
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _words(name):
    with open(os.path.join(HERE, "data", name)) as f:
        return set(w.strip() for w in f if w.strip())


POSITIVE = _words("lm_positive.txt")
NEGATIVE = _words("lm_negative.txt")


def lm_score(headline):
    words = re.findall(r"[a-z]+", headline.lower())
    pos = sum(w in POSITIVE for w in words)
    neg = sum(w in NEGATIVE for w in words)
    return 1 if pos > neg else -1 if neg > pos else 0


_finbert = None


def finbert_scores(headlines):
    """+1 / 0 / -1 for each headline (the label with the highest probability)."""
    global _finbert
    if _finbert is None:
        from transformers import pipeline
        _finbert = pipeline("text-classification", model="ProsusAI/finbert")
    labels = _finbert(list(headlines), batch_size=32, truncation=True, max_length=64)
    return [{"positive": 1, "neutral": 0, "negative": -1}[x["label"]] for x in labels]
