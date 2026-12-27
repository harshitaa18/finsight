"""Week 1 baseline: naive top-k vector RAG.

question -> embed -> top-k chunks from ONE shared store (no metadata filters, no
reranking, no tools) -> LLM answers using only the context, with page citations.
Every later improvement is measured against this.
"""
import time
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from . import db
from .config import settings
from .embeddings import embed_query
from .llm import generate

PROMPT = """You are a financial analyst answering questions about SEC filings.
Use ONLY the numbered context passages below. If they do not contain the information
needed, answer exactly "Not found in the provided filings." Do not use outside knowledge.
When a calculation is needed, show the formula and the inputs briefly, then the result.
Cite the passages you used by their numbers.

Context:
{context}

Question: {question}"""


class AnswerOut(BaseModel):
    answer: str = Field(description="Concise final answer, including units/currency.")
    citations: list[int] = Field(description="Numbers of the context passages that support the answer.")


@dataclass
class RAGResult:
    question: str
    answer: str
    citations: list[dict]  # [{doc_name, page}] (page is 1-indexed for humans)
    retrieved: list[dict]
    input_tokens: int = 0
    output_tokens: int = 0
    retrieval_s: float = 0.0
    generation_s: float = 0.0
    extra: dict = field(default_factory=dict)


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i}] (source: {c['doc_name']}, page {c['page_idx'] + 1})\n{c['content']}" for i, c in enumerate(chunks, 1))


def retrieve(conn, question: str, k: int) -> list[dict]:
    return db.vector_search(conn, embed_query(question), k)


def answer(conn, question: str, k: int | None = None, retriever=None) -> RAGResult:
    """Single-shot RAG. `retriever` (finsight.retrieval.Retriever) defaults to plain vector search."""
    k = k or settings.top_k
    t = time.time()
    chunks = retriever.search(question, k) if retriever else retrieve(conn, question, k)
    t_ret = time.time() - t
    out = generate(PROMPT.format(context=format_context(chunks), question=question), AnswerOut)
    parsed: AnswerOut | None = out.parsed  # type: ignore[assignment]
    text = parsed.answer if parsed else out.text
    cited = [chunks[i - 1] for i in (parsed.citations if parsed else []) if 1 <= i <= len(chunks)]
    return RAGResult(
        question=question,
        answer=text,
        citations=[{"doc_name": c["doc_name"], "page": c["page_idx"] + 1} for c in cited],
        retrieved=[{k_: c[k_] for k_ in ("doc_name", "page_idx", "kind", "score")} for c in chunks],
        input_tokens=out.input_tokens,
        output_tokens=out.output_tokens,
        retrieval_s=t_ret,
        generation_s=out.latency_s,
    )


if __name__ == "__main__":
    import sys

    r = answer(db.connect(), " ".join(sys.argv[1:]) or "What was 3M's FY2018 capital expenditure?")
    print(r.answer)
    for c in r.citations:
        print(f"  - {c['doc_name']} p.{c['page']}")
