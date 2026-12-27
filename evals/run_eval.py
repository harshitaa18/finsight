"""Run the FinanceBench eval (150 open-source questions).

  python evals/run_eval.py --name baseline                 # full: retrieval + answer + judge
  python evals/run_eval.py --name baseline --retrieval-only  # no LLM calls (free, fast)

Writes:
  evals/results/<name>.jsonl         per-question records (resumable: reruns skip done ids)
  evals/results/<name>_summary.json  aggregate metrics
  evals/results/<name>_spotcheck.csv  question / gold / prediction / judge label for manual review
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from tqdm import tqdm

from finsight import db, rag
from finsight.data import load_questions
from finsight.metrics import gold_pages, mean, retrieval_metrics

RESULTS = Path(__file__).parent / "results"
KS = (1, 3, 5, 10)


def run(name: str, retrieval_only: bool, k: int, limit: int | None, sleep: float) -> None:
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"{name}.jsonl"
    done = {json.loads(l)["id"] for l in out_path.read_text().splitlines()} if out_path.exists() else set()
    qs = [q for q in load_questions() if q.id not in done][:limit]
    conn = db.connect()
    if not retrieval_only:
        from finsight.judge import judge

    with out_path.open("a") as f:
        for q in tqdm(qs, desc=name):
            gold = gold_pages(q.evidence)
            # retrieve max(KS) once so recall@10 is measured even if the LLM only sees top-k
            t = time.time()
            ranked = rag.retrieve(conn, q.question, max(max(KS), k))
            rec = {
                "id": q.id, "question": q.question, "gold_answer": q.answer, "company": q.company,
                "doc_name": q.doc_name, "question_type": q.question_type, "reasoning": q.reasoning,
                "gold_pages": sorted([d, p + 1] for d, p in gold),
                "retrieved": [[c["doc_name"], c["page_idx"] + 1, c["kind"], round(float(c["score"]), 4)] for c in ranked],
                "retrieval_s": time.time() - t,
                **retrieval_metrics(ranked, gold, KS),
            }
            if not retrieval_only:
                r = rag.answer(conn, q.question, k)
                v = judge(q.question, q.answer, r.answer)
                rec.update(
                    answer=r.answer, citations=r.citations, label=v.label, judge_reason=v.reason,
                    correct=float(v.label == "correct"), hallucination=float(v.label == "incorrect"),
                    refusal=float(v.label == "refusal"),
                    # did the answer cite at least one gold page? (citation precision proxy)
                    cited_gold=float(any((c["doc_name"], c["page"] - 1) in gold for c in r.citations)),
                    input_tokens=r.input_tokens, output_tokens=r.output_tokens,
                    latency_s=r.retrieval_s + r.generation_s,
                )
                time.sleep(sleep)  # stay under free-tier requests/minute
            f.write(json.dumps(rec) + "\n")
            f.flush()
    summarize(name, k)


def summarize(name: str, k: int) -> dict:
    rows = [json.loads(l) for l in (RESULTS / f"{name}.jsonl").read_text().splitlines()]
    s = {"run": name, "n": len(rows), "llm_context_k": k}
    for key in [f"{m}@{kk}" for kk in KS for m in ("page_hit", "page_recall", "doc_hit")] + ["mrr"]:
        s[key] = round(mean(rows, key), 4)
    if "label" in rows[0]:
        for key in ("correct", "hallucination", "refusal", "cited_gold"):
            s[key] = round(mean(rows, key), 4)
        lat = sorted(r["latency_s"] for r in rows)
        s["latency_p50_s"] = round(statistics.median(lat), 2)
        s["latency_p95_s"] = round(lat[int(0.95 * (len(lat) - 1))], 2)
        s["avg_input_tokens"] = round(mean(rows, "input_tokens"))
        s["avg_output_tokens"] = round(mean(rows, "output_tokens"))
        by_type = {}
        for t in sorted({r["question_type"] for r in rows}):
            sub = [r for r in rows if r["question_type"] == t]
            by_type[t] = {"n": len(sub), "correct": round(mean(sub, "correct"), 4), f"page_hit@{k}": round(mean(sub, f"page_hit@{k}"), 4)}
        s["by_question_type"] = by_type
        with (RESULTS / f"{name}_spotcheck.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "question", "gold_answer", "answer", "judge_label", "judge_reason", "manual_label"])
            for r in rows:
                w.writerow([r["id"], r["question"], r["gold_answer"], r["answer"], r["label"], r["judge_reason"], ""])
    (RESULTS / f"{name}_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--k", type=int, default=5, help="chunks given to the LLM")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sleep", type=float, default=4.0)
    a = ap.parse_args()
    run(a.name, a.retrieval_only, a.k, a.limit, a.sleep)
