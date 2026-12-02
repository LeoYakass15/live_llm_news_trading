"""Small checks of the rules: python -m pytest tests/"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live import build_book, CAPITAL
import nlp_baselines
import llm_scorer


def test_book_is_dollar_neutral_and_capped():
    signal = pd.Series({f"L{i}": 1.0 for i in range(20)} | {"S1": -0.5, "S2": -1.0, "Z": 0.0})
    book = build_book(signal)
    assert abs(book[book > 0].sum() - CAPITAL / 2) < 1e-6        # 20 longs share 500 k$
    assert book[book < 0].sum() == -0.05 * CAPITAL * 2           # 2 shorts, 50 k$ each (cap)
    assert "Z" not in book                                       # neutral: no position


def test_dictionary():
    assert nlp_baselines.lm_score("Company beats estimates and reports strong growth") == 1
    assert nlp_baselines.lm_score("SEC opens fraud investigation, shares plunge") == -1
    assert nlp_baselines.lm_score("Company to present at conference") == 0


class FakeResponse:
    stop_reason = "end_turn"
    parsed_output = llm_scorer.Answers(answers=[
        llm_scorer.Answer(number=1, news="good", reason="beat"),
        llm_scorer.Answer(number=2, news="bad", reason="probe")])


class FakeClient:
    class messages:
        @staticmethod
        def parse(**kwargs):
            assert kwargs["model"] == "claude-haiku-5-5"
            return FakeResponse()


def test_llm_answers_are_mapped_in_order():
    out = llm_scorer.score_company(FakeClient, "XYZ", "XYZ Corp", ["beats", "probe", "conference"])
    assert [s for s, _ in out] == [1, -1, None]                  # missing answer -> no score
