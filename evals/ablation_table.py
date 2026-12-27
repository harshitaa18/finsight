"""Collect *_summary.json files into the README ablation table (markdown). Only real runs."""
import json
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
COLS = [("page_hit@5", "Page hit@5"), ("page_recall@10", "Page recall@10"), ("doc_hit@5", "Doc hit@5"), ("mrr", "MRR"),
        ("accuracy", "Accuracy"), ("hallucination_rate", "Halluc."), ("refusal_rate", "Refusal"),
        ("latency_p50_s", "p50 s"), ("avg_input_tokens", "In tok/q")]


def fmt(v, key):
    if v is None:
        return "–"
    return f"{v:.1%}" if isinstance(v, float) and key not in ("latency_p50_s",) and v <= 1 else str(v)


def main(order=None):
    rows = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*_summary.json"))]
    if order:
        rows = sorted(rows, key=lambda r: order.index(r["run"]) if r["run"] in order else 99)
    out = ["| Run | System | Retriever | n | " + " | ".join(c[1] for c in COLS) + " |", "|" + "---|" * (len(COLS) + 4)]
    for r in rows:
        out.append(f"| {r['run']} | {r.get('system') or '–'} | `{r.get('retriever')}` | {r['n']} | " + " | ".join(fmt(r.get(k), k) for k, _ in COLS) + " |")
    print("\n".join(out))


if __name__ == "__main__":
    import sys

    main(sys.argv[1:] or None)
