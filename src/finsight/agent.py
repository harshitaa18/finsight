"""Week 3: FinSight agent as a LangGraph state machine.

    analyze ──> retrieve ──> [needs math?] ──yes──> calculate ──┐
                   ^              └──no──────────────────────────┴──> draft ──> verify
                   │                                                              │
                   └──── retry with broader search (once) <── unsupported ────────┤
                                                                                  ├─ supported ──> answer
                                                                                  └─ still unsupported ──> "not found"

Why a graph instead of one big prompt:
- each step is small and testable, and is traced separately (Langfuse);
- arithmetic leaves the LLM: it extracts cited inputs + an expression, the calculator computes;
- the verify step gives a principled "not found" instead of a confident hallucination.
  For a finance assistant a refusal is far cheaper than a wrong number.
Why LangGraph over a plain loop: explicit typed state, conditional edges, bounded retries,
and the same graph can later get checkpoints / human-in-the-loop without rewriting.
"""
import time
from collections.abc import Callable
from typing import Literal, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from .calculator import CalcError, calculate
from .config import settings
from .query_parse import parse
from .tracing import observe

NOT_FOUND = "Not found in the provided filings."
MAX_RETRIES = 1


# ---------- structured LLM outputs ----------
class Analysis(BaseModel):
    needs_calculation: bool = Field(description="True if the answer requires arithmetic on reported figures (ratios, margins, growth, sums).")
    search_queries: list[str] = Field(description="1-3 short search queries, one per distinct figure or fact needed, each naming the company, period and line item.")


class Operand(BaseModel):
    name: str
    value: float
    passage: int = Field(description="Number of the context passage the value comes from.")


class CalcPlan(BaseModel):
    operands: list[Operand]
    expression: str = Field(description="Arithmetic expression using the operand values as numbers, e.g. '(5363 - 4869) / 4869 * 100'.")
    description: str = Field(description="What the expression computes, with units.")


class Draft(BaseModel):
    answer: str
    citations: list[int]


class Check(BaseModel):
    supported: bool = Field(description="True only if every figure and claim in the answer is stated in or computed from the cited passages.")
    issue: str = Field(description="If unsupported: what is missing or wrong, in one sentence. Else empty.")


# ---------- state ----------
class AgentState(TypedDict, total=False):
    question: str
    company: str | None
    year: int | None
    needs_calculation: bool
    queries: list[str]
    chunks: list[dict]
    calc: dict | None
    answer: str
    citations: list[dict]
    supported: bool
    issue: str
    attempts: int
    steps: list[dict]  # human-readable trace (also returned by the API)
    tokens: dict


LLMFn = Callable[[str, type[BaseModel]], object]  # (prompt, schema) -> LLMResult-like


def _ctx(chunks):
    return "\n\n".join(f"[{i}] (source: {c['doc_name']}, page {c['page_idx'] + 1})\n{c['content']}" for i, c in enumerate(chunks, 1))


class FinSightAgent:
    def __init__(self, retriever, llm: LLMFn | None = None, k_per_query: int = 5, max_chunks: int = 10):
        if llm is None:
            from .llm import generate

            llm = generate
        self.retriever, self.llm, self.k, self.max_chunks = retriever, llm, k_per_query, max_chunks
        self.graph = self._build()

    def _call(self, state, prompt, schema):
        r = self.llm(prompt, schema)
        tok = state.setdefault("tokens", {"input": 0, "output": 0})
        tok["input"] += getattr(r, "input_tokens", 0)
        tok["output"] += getattr(r, "output_tokens", 0)
        return r.parsed

    def _log(self, state, step, **info):
        state.setdefault("steps", []).append({"step": step, **info})

    # ---------- nodes ----------
    @observe(name="analyze")
    def analyze(self, state: AgentState) -> AgentState:
        meta = parse(state["question"])
        a: Analysis = self._call(state, f"""Plan how to answer this question about a company's SEC filing.
Decide whether arithmetic is needed and write 1-3 focused search queries (one per figure needed).
Question: {state['question']}""", Analysis)
        queries = [q for q in (a.search_queries or [])][:3] or [state["question"]]
        if state["question"] not in queries:
            queries = [state["question"], *queries]
        self._log(state, "analyze", company=meta.company, year=meta.year, needs_calculation=a.needs_calculation, queries=queries)
        return {**state, "company": meta.company, "year": meta.year, "needs_calculation": a.needs_calculation, "queries": queries, "attempts": state.get("attempts", 0)}

    @observe(name="retrieve", as_type="retriever")
    def retrieve(self, state: AgentState) -> AgentState:
        seen, chunks = set(), []
        for q in state["queries"]:
            for c in self.retriever.search(q, self.k):
                if c["id"] not in seen:
                    seen.add(c["id"])
                    chunks.append(c)
        chunks = chunks[: self.max_chunks]
        self._log(state, "retrieve", pages=[f"{c['doc_name']} p.{c['page_idx'] + 1}" for c in chunks])
        return {**state, "chunks": chunks}

    @observe(name="calculate", as_type="tool")
    def calculate(self, state: AgentState) -> AgentState:
        plan: CalcPlan = self._call(state, f"""Extract the figures needed to answer the question from the numbered passages
and write ONE arithmetic expression that computes the answer from them. Use plain numbers in the
expression (no variable names). Keep the units consistent (e.g. all in millions).

Passages:
{_ctx(state['chunks'])}

Question: {state['question']}""", CalcPlan)
        try:
            result = calculate(plan.expression)
            calc = {"expression": plan.expression, "result": result, "description": plan.description,
                    "operands": [o.model_dump() for o in plan.operands]}
        except CalcError as e:
            calc = {"expression": plan.expression, "error": str(e)}
        self._log(state, "calculate", **calc)
        return {**state, "calc": calc}

    @observe(name="draft")
    def draft(self, state: AgentState) -> AgentState:
        calc = state.get("calc")
        calc_txt = ""
        if calc and "result" in calc:
            calc_txt = f"\nA calculator computed: {calc['description']} = {calc['expression']} = {calc['result']:.6g}\nUse this result; do not redo the arithmetic.\n"
        d: Draft = self._call(state, f"""You are a financial analyst. Answer using ONLY the numbered passages.
If they do not contain what is needed, answer exactly "{NOT_FOUND}".
Be concise: give the final figure or conclusion first, with units, then one sentence of support.
Cite the passages you used by number.
{calc_txt}
Passages:
{_ctx(state['chunks'])}

Question: {state['question']}""", Draft)
        cited = [state["chunks"][i - 1] for i in d.citations if 1 <= i <= len(state["chunks"])]
        self._log(state, "draft", answer=d.answer)
        return {**state, "answer": d.answer, "citations": [{"doc_name": c["doc_name"], "page": c["page_idx"] + 1, "id": c["id"]} for c in cited]}

    @observe(name="verify", as_type="guardrail")
    def verify(self, state: AgentState) -> AgentState:
        if state["answer"].strip() == NOT_FOUND:
            return {**state, "supported": False, "issue": "draft said not found"}
        ids = {c["id"] for c in state["citations"]}
        cited = [c for c in state["chunks"] if c["id"] in ids] or state["chunks"]
        calc = state.get("calc")
        calc_txt = f"\nCalculator output used by the answer: {calc['expression']} = {calc['result']:.6g}" if calc and "result" in calc else ""
        ch: Check = self._call(state, f"""Check whether the answer is supported by the cited passages.
Every number must appear in the passages or follow from them via the calculator output.{calc_txt}

Passages:
{_ctx(cited)}

Question: {state['question']}
Answer: {state['answer']}""", Check)
        self._log(state, "verify", supported=ch.supported, issue=ch.issue)
        return {**state, "supported": ch.supported, "issue": ch.issue}

    def broaden(self, state: AgentState) -> AgentState:
        """Retry once: add a query built from the verifier's complaint, keep the original ones."""
        q = f"{state['question']} {state.get('issue', '')}".strip()
        self._log(state, "retry", query=q)
        return {**state, "queries": [*state["queries"], q], "attempts": state.get("attempts", 0) + 1, "calc": None}

    def give_up(self, state: AgentState) -> AgentState:
        self._log(state, "not_found", reason=state.get("issue"))
        return {**state, "answer": NOT_FOUND, "citations": []}

    # ---------- routing ----------
    @staticmethod
    def after_retrieve(state) -> Literal["calculate", "draft"]:
        return "calculate" if state.get("needs_calculation") else "draft"

    @staticmethod
    def after_verify(state) -> Literal["done", "retry", "give_up"]:
        if state.get("supported"):
            return "done"
        return "retry" if state.get("attempts", 0) < MAX_RETRIES else "give_up"

    def _build(self):
        g = StateGraph(AgentState)
        for name in ("analyze", "retrieve", "calculate", "draft", "verify", "broaden", "give_up"):
            g.add_node(name, getattr(self, name))
        g.set_entry_point("analyze")
        g.add_edge("analyze", "retrieve")
        g.add_conditional_edges("retrieve", self.after_retrieve, {"calculate": "calculate", "draft": "draft"})
        g.add_edge("calculate", "draft")
        g.add_edge("draft", "verify")
        g.add_conditional_edges("verify", self.after_verify, {"done": END, "retry": "broaden", "give_up": "give_up"})
        g.add_edge("broaden", "retrieve")
        g.add_edge("give_up", END)
        return g.compile()

    @observe(name="finsight_agent", as_type="agent")
    def run(self, question: str) -> dict:
        t = time.time()
        s = self.graph.invoke({"question": question, "steps": [], "tokens": {"input": 0, "output": 0}})
        return {
            "question": question, "answer": s["answer"], "citations": s.get("citations", []),
            "supported": s.get("supported", False), "calc": s.get("calc"), "steps": s.get("steps", []),
            "retrieved": [{"doc_name": c["doc_name"], "page_idx": c["page_idx"], "kind": c["kind"]} for c in s.get("chunks", [])],
            "input_tokens": s["tokens"]["input"], "output_tokens": s["tokens"]["output"], "latency_s": time.time() - t,
            "model": settings.llm_model,
        }
