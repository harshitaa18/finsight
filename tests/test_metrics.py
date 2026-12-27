from finsight.data import load_questions
from finsight.metrics import retrieval_metrics

GOLD = {("A_2020_10K", 5), ("A_2020_10K", 6)}


def r(doc, page):
    return {"doc_name": doc, "page_idx": page}


def test_retrieval_metrics():
    ranked = [r("B_2020_10K", 5), r("A_2020_10K", 9), r("A_2020_10K", 6), r("A_2020_10K", 5)]
    m = retrieval_metrics(ranked, GOLD, ks=(1, 3, 5))
    assert m["page_hit@1"] == 0 and m["doc_hit@1"] == 0
    assert m["page_hit@3"] == 1 and m["page_recall@3"] == 0.5 and m["doc_hit@3"] == 1
    assert m["page_recall@5"] == 1.0
    assert m["mrr"] == 1 / 3


def test_no_hit():
    m = retrieval_metrics([r("Z", 0)], GOLD, ks=(1,))
    assert m["page_hit@1"] == 0 and m["mrr"] == 0


def test_dataset_loads():
    qs = load_questions()
    assert len(qs) == 150 and all(q.evidence for q in qs)
