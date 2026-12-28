"""Claude backend routing and stop-reason handling, with a fake client (no network)."""
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from finsight import llm


class Out(BaseModel):
    answer: str


def fake_client(stops):
    calls = []

    def parse(**kw):
        calls.append(kw)
        stop = stops[len(calls) - 1]
        return SimpleNamespace(
            stop_reason=stop,
            parsed_output=Out(answer="42") if stop == "end_turn" else None,
            content=[SimpleNamespace(type="text", text='{"answer": "42"}')],
            usage=SimpleNamespace(input_tokens=10, output_tokens=3),
        )

    return SimpleNamespace(messages=SimpleNamespace(parse=parse)), calls


def test_claude_model_routes_to_anthropic(monkeypatch):
    c, calls = fake_client(["end_turn"])
    monkeypatch.setattr(llm, "anthropic_client", lambda: c)
    r = llm.generate("q", Out, model="claude-haiku-5-5")
    assert r.parsed.answer == "42" and r.input_tokens == 10
    assert "temperature" not in calls[0] and calls[0]["output_format"] is Out


def test_schema_failure_retried_once_then_refusal_raises(monkeypatch):
    c, calls = fake_client(["schema_enforcement_failed", "end_turn"])
    monkeypatch.setattr(llm, "anthropic_client", lambda: c)
    assert llm.generate("q", Out, model="claude-haiku-5-5").parsed.answer == "42" and len(calls) == 2
    c, _ = fake_client(["refusal"])
    monkeypatch.setattr(llm, "anthropic_client", lambda: c)
    with pytest.raises(RuntimeError, match="refusal"):
        llm.generate("q", Out, model="claude-haiku-5-5")
