"""Retrieval + answer metrics. Pure functions so they are unit-testable.

Retrieval is scored against FinanceBench gold evidence pages, keyed by (doc_name, page_idx).
- page_hit@k  : did ANY gold page appear in the top-k?   (what the LLM needs to have a chance)
- page_recall@k: fraction of gold pages that appeared in the top-k (multi-page questions)
- doc_hit@k   : did the top-k contain the right FILING at all? (separates "wrong company/year"
                failures from "right filing, wrong page" failures)
- mrr         : 1/rank of first gold page (0 if none) -> rewards ranking it near the top
"""
from collections.abc import Iterable


def gold_pages(evidence: Iterable) -> set[tuple[str, int]]:
    return {(e.doc_name, e.page_idx) for e in evidence}


def retrieval_metrics(retrieved: list[dict], gold: set[tuple[str, int]], ks=(1, 3, 5, 10)) -> dict:
    keys = [(r["doc_name"], r["page_idx"]) for r in retrieved]
    gold_docs = {d for d, _ in gold}
    out = {}
    for k in ks:
        top = keys[:k]
        found = gold & set(top)
        out[f"page_hit@{k}"] = float(bool(found))
        out[f"page_recall@{k}"] = len(found) / len(gold) if gold else 0.0
        out[f"doc_hit@{k}"] = float(any(d in gold_docs for d, _ in top))
    rank = next((i for i, key in enumerate(keys, 1) if key in gold), None)
    out["mrr"] = 1.0 / rank if rank else 0.0
    return out


def mean(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else float("nan")
