"""LLM-as-judge for answer correctness, following FinanceBench's three labels:
  correct   - matches the gold answer (small rounding / unit-format differences allowed)
  incorrect - gives an answer that is wrong  -> counted as a HALLUCINATION
  refusal   - declines / says not found       -> not a hallucination, but not correct
Judges are imperfect, so the eval also writes a CSV for manual spot checks.
"""
from typing import Literal

from pydantic import BaseModel

from .config import settings
from .llm import generate

JUDGE_PROMPT = """You are grading an AI system's answer to a financial question about an SEC filing.

Question: {question}
Gold answer: {gold}
System answer: {pred}

Grade the system answer:
- "correct": it states the same final value/conclusion as the gold answer. Allow rounding
  differences (e.g. 1577 vs 1,577.0 vs $1.58 billion), different but equivalent units, and
  extra explanation, as long as nothing in it contradicts the gold answer.
- "refusal": it declines, says the information is not available, or gives no answer.
- "incorrect": anything else (wrong number, wrong conclusion, or contradicts the gold answer).
Respond with the label and a one-sentence reason."""


class Verdict(BaseModel):
    label: Literal["correct", "incorrect", "refusal"]
    reason: str


def judge(question: str, gold: str, pred: str) -> Verdict:
    r = generate(JUDGE_PROMPT.format(question=question, gold=gold, pred=pred), Verdict, model=settings.judge_model)
    return r.parsed  # type: ignore[return-value]
