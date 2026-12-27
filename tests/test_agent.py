"""Agent control-flow tests with a scripted fake LLM + fake retriever (no network)."""
from types import SimpleNamespace

from finsight.agent import NOT_FOUND, Analysis, CalcPlan, Check, Draft, FinSightAgent, Operand

CHUNKS = [
    {"id": 1, "doc_name": "3M_2018_10K", "page_idx": 59, "kind": "table", "content": "|Net income|5,363|4,869|"},
    {"id": 2, "doc_name": "3M_2018_10K", "page_idx": 60, "kind": "text", "content": "Total assets 36,500"},
]


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def search(self, q, k):
        self.calls.append(q)
        return CHUNKS[:k]


class ScriptedLLM:
    """Returns the next scripted object for each schema, records prompts."""

    def __init__(self, script):
        self.script, self.prompts = {k: list(v) for k, v in script.items()}, []

    def __call__(self, prompt, schema):
        self.prompts.append((schema.__name__, prompt))
        return SimpleNamespace(parsed=self.script[schema].pop(0), input_tokens=10, output_tokens=2)


def test_calculation_path_uses_calculator():
    llm = ScriptedLLM({
        Analysis: [Analysis(needs_calculation=True, search_queries=["3M net income 2018 2017"])],
        CalcPlan: [CalcPlan(operands=[Operand(name="ni18", value=5363, passage=1), Operand(name="ni17", value=4869, passage=1)],
                            expression="(5363 - 4869) / 4869 * 100", description="net income growth %")],
        Draft: [Draft(answer="Net income grew 10.1%.", citations=[1])],
        Check: [Check(supported=True, issue="")],
    })
    out = FinSightAgent(FakeRetriever(), llm).run("What was 3M's FY2018 net income growth?")
    assert out["answer"] == "Net income grew 10.1%."
    assert abs(out["calc"]["result"] - 10.1458) < 1e-3
    assert out["citations"] == [{"doc_name": "3M_2018_10K", "page": 60, "id": 1}]
    assert [s["step"] for s in out["steps"]] == ["analyze", "retrieve", "calculate", "draft", "verify"]
    draft_prompt = next(p for n, p in llm.prompts if n == "Draft")
    assert "10.1458" in draft_prompt  # the computed result is handed to the drafter
    assert out["input_tokens"] == 40


def test_unsupported_retries_once_then_not_found():
    retr = FakeRetriever()
    llm = ScriptedLLM({
        Analysis: [Analysis(needs_calculation=False, search_queries=["3M dividend 2018"])],
        Draft: [Draft(answer="$9.9B", citations=[2]), Draft(answer="$9.9B", citations=[2])],
        Check: [Check(supported=False, issue="dividends not in passages"), Check(supported=False, issue="still missing")],
    })
    out = FinSightAgent(retr, llm).run("How much did 3M pay in dividends in FY2018?")
    assert out["answer"] == NOT_FOUND and out["citations"] == []
    steps = [s["step"] for s in out["steps"]]
    assert steps == ["analyze", "retrieve", "draft", "verify", "retry", "retrieve", "draft", "verify", "not_found"]
    assert any("dividends not in passages" in q for q in retr.calls)  # retry query uses the verifier's issue


def test_bad_expression_does_not_crash():
    llm = ScriptedLLM({
        Analysis: [Analysis(needs_calculation=True, search_queries=[])],
        CalcPlan: [CalcPlan(operands=[], expression="import os", description="x")],
        Draft: [Draft(answer="5,363", citations=[1])],
        Check: [Check(supported=True, issue="")],
    })
    out = FinSightAgent(FakeRetriever(), llm).run("q?")
    assert "error" in out["calc"] and out["answer"] == "5,363"
