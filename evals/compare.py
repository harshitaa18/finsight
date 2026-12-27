"""Is run B really better than run A? Paired comparison on the same 150 questions.

  python evals/compare.py r_vector r_vector_filters --metric page_hit@5

Reports the difference with a paired bootstrap 95% CI, and for 0/1 metrics an exact
McNemar test (only questions where the two runs DISAGREE carry information).
With n=150, a single question is 0.67 points, so small gaps are often noise.
"""
import argparse
import json
import random
from math import comb
from pathlib import Path

R = Path(__file__).parent / "results"


def load(name, metric):
    return {json.loads(l)["id"]: json.loads(l).get(metric) for l in (R / f"{name}.jsonl").read_text().splitlines()}


def compare(a_name, b_name, metric, iters=10000, seed=0):
    a, b = load(a_name, metric), load(b_name, metric)
    ids = sorted(i for i in a.keys() & b.keys() if a[i] is not None and b[i] is not None)
    d = [b[i] - a[i] for i in ids]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(iters))
    out = {"a": a_name, "b": b_name, "metric": metric, "n": len(ids),
           "a_mean": round(sum(a[i] for i in ids) / len(ids), 4), "b_mean": round(sum(b[i] for i in ids) / len(ids), 4),
           "diff": round(sum(d) / len(d), 4), "ci95": [round(boots[int(0.025 * iters)], 4), round(boots[int(0.975 * iters)], 4)]}
    if all(v in (0.0, 1.0) for v in [*a.values(), *b.values()] if v is not None):
        b_only = sum(1 for i in ids if b[i] > a[i])
        a_only = sum(1 for i in ids if a[i] > b[i])
        n, k = a_only + b_only, min(a_only, b_only)
        p = min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2**n) if n else 1.0
        out.update(b_wins=b_only, a_wins=a_only, mcnemar_p=round(p, 4))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--metric", default="page_hit@5")
    x = ap.parse_args()
    print(json.dumps(compare(x.a, x.b, x.metric)))
