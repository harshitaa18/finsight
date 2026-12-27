"""Run the FinanceBench eval (150 open-source questions) for one system configuration.

  # retrieval only (no LLM calls, free):
  python evals/run_eval.py --name vector --retriever vector --retrieval-only
  python evals/run_eval.py --name hybrid_filters_rerank_ft --retriever "hybrid+filters+rerank=models/finsight-reranker" --retrieval-only
  # end to end (answers + LLM judge):
  python evals/run_eval.py --name baseline --retriever vector --system rag
  python evals/run_eval.py --name agent --retriever "hybrid+filters+rerank=models/finsight-reranker" --system agent

Writes evals/results/<name>.jsonl (per question; resumable), <name>_summary.json, and
<name>_spotcheck.csv (for manual review of the judge's labels).
Cost: set PRICE_IN_PER_M / PRICE_OUT_PER_M (USD per 1M tokens, from the provider's pricing
page) to get cost per question; defaults to 0 (free tier).
"""
import argparse
import csv
import json
import os
import statistics
import time
from pathlib import Path

from tqdm import tqdm

from finsight import db, rag
from finsight.data import load_questions
from finsight.metrics import gold_pages, mean, retrieval_metrics
from finsight.query_parse import parse
from finsight.retrieval import Retriever, RetrieverConfig

RESULTS = Path(__file__).parent / "results"
KS = (1, 3, 5, 10)


def run(a) -> dict:
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"{a.name}.jsonl"
    done = {json.loads(l)["id"] for l in out_path.read_text().splitlines()} if out_path.exists() else set()
    qs = [q for q in load_questions() if q.id not in done]
    if a.ids:
        qs = [q for q in qs if q.id in set(a.ids.split(","))]
    qs = qs[: a.limit]
    conn = db.connect()
    retriever = Retriever(conn, RetrieverConfig.from_spec(a.retriever))
    agent = None
    if not a.retrieval_only:
        from finsight.judge import judge
        if a.system == "agent":
            from finsight.agent import FinSightAgent
            agent = FinSightAgent(retriever, k_per_query=a.k)

    with out_path.open("a") as f:
        for q in tqdm(qs, desc=a.name):
            gold = gold_pages(q.evidence)
            t = time.time()
            ranked = retriever.search(q.question, max(KS))
            meta = parse(q.question)
            rec = {
                "id": q.id, "question": q.question, "gold_answer": q.answer, "company": q.company,
                "doc_name": q.doc_name, "question_type": q.question_type, "reasoning": q.reasoning,
                "system": a.system, "retriever": a.retriever,
                "parsed_company_ok": float(meta.company == q.company),
                "gold_pages": sorted([d, p + 1] for d, p in gold),
                "retrieved": [[c["doc_name"], c["page_idx"] + 1, c["kind"], round(float(c["score"]), 4)] for c in ranked],
                "retrieval_s": time.time() - t,
                **retrieval_metrics(ranked, gold, KS),
            }
            if not a.retrieval_only:
                try:
                    if agent:
                        r = agent.run(q.question)
                        ans, cites, extra = r["answer"], r["citations"], {"steps": r["steps"], "calc": r["calc"]}
                        in_t, out_t, lat = r["input_tokens"], r["output_tokens"], r["latency_s"]
                    else:
                        r = rag.answer(conn, q.question, a.k, retriever)
                        ans, cites, extra = r.answer, r.citations, {}
                        in_t, out_t, lat = r.input_tokens, r.output_tokens, r.retrieval_s + r.generation_s
                    v = judge(q.question, q.answer, ans)
                except Exception as e:  # record and continue; a crashed question counts as wrong
                    rec.update(error=repr(e)[:500])
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    continue
                rec.update(
                    answer=ans, citations=cites, label=v.label, judge_reason=v.reason,
                    correct=float(v.label == "correct"), hallucination=float(v.label == "incorrect"),
                    refusal=float(v.label == "refusal"),
                    cited_gold=float(any((c["doc_name"], c["page"] - 1) in gold for c in cites)),
                    input_tokens=in_t, output_tokens=out_t, latency_s=lat, **extra,
                )
                time.sleep(a.sleep)  # stay under free-tier requests/minute
            f.write(json.dumps(rec) + "\n")
            f.flush()
    return summarize(a.name)


def summarize(name: str) -> dict:
    rows = [json.loads(l) for l in (RESULTS / f"{name}.jsonl").read_text().splitlines()]
    s = {"run": name, "system": rows[0].get("system"), "retriever": rows[0].get("retriever"), "n": len(rows)}
    for key in [f"{m}@{kk}" for kk in KS for m in ("page_hit", "page_recall", "doc_hit")] + ["mrr", "parsed_company_ok"]:
        s[key] = round(mean(rows, key), 4)
    s["retrieval_p50_s"] = round(statistics.median(r["retrieval_s"] for r in rows), 3)
    answered = [r for r in rows if "label" in r]
    if answered:
        s["errors"] = sum("error" in r for r in rows)
        # errored questions count as incorrect-but-not-hallucinated in accuracy (denominator = all rows)
        s["accuracy"] = round(sum(r["correct"] for r in answered) / len(rows), 4)
        s["hallucination_rate"] = round(sum(r["hallucination"] for r in answered) / len(rows), 4)
        s["refusal_rate"] = round(sum(r["refusal"] for r in answered) / len(rows), 4)
        s["cited_gold_page"] = round(mean(answered, "cited_gold"), 4)
        lat = sorted(r["latency_s"] for r in answered)
        s["latency_p50_s"] = round(statistics.median(lat), 2)
        s["latency_p95_s"] = round(lat[int(0.95 * (len(lat) - 1))], 2)
        s["avg_input_tokens"] = round(mean(answered, "input_tokens"))
        s["avg_output_tokens"] = round(mean(answered, "output_tokens"))
        pin, pout = float(os.getenv("PRICE_IN_PER_M", 0)), float(os.getenv("PRICE_OUT_PER_M", 0))
        s["cost_per_question_usd"] = round((s["avg_input_tokens"] * pin + s["avg_output_tokens"] * pout) / 1e6, 6)
        s["by_question_type"] = {
            t: {"n": len(sub), "accuracy": round(mean(sub, "correct"), 4)}
            for t in sorted({r["question_type"] for r in answered})
            for sub in [[r for r in answered if r["question_type"] == t]]
        }
        with (RESULTS / f"{name}_spotcheck.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "question", "gold_answer", "answer", "judge_label", "judge_reason", "manual_label"])
            for r in answered:
                w.writerow([r["id"], r["question"], r["gold_answer"], r["answer"], r["label"], r["judge_reason"], ""])
    (RESULTS / f"{name}_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--retriever", default="vector", help="vector | bm25 | hybrid, plus +filters, +rerank[=model]")
    ap.add_argument("--system", default="rag", choices=["rag", "agent"])
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--k", type=int, default=5, help="chunks given to the LLM (per query for the agent)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", help="comma-separated financebench ids (for CI smoke tests)")
    ap.add_argument("--sleep", type=float, default=4.0)
    run(ap.parse_args())
