"""Fine-tune a cross-encoder reranker with PyTorch + Hugging Face sentence-transformers.

Base model: cross-encoder/ms-marco-MiniLM-L-6-v2 (22M params, trained on MS MARCO web search).
It's a strong general reranker but has never seen 10-K tables; fine-tuning on in-domain
(query, passage, label) pairs teaches it things like "the row label + year column matters".

Cross-encoder vs bi-encoder: a bi-encoder (our bge-small) embeds query and passage
separately, which is fast enough to search 80k chunks. A cross-encoder reads them TOGETHER
through full attention, which is more accurate but needs one forward pass per pair. So it
only re-scores the top ~30 candidates from the hybrid retriever.

Loss: binary cross-entropy on (query, passage) -> 1/0. Before/after quality is measured on
the held-out dev filings (MRR@10 and hit@1 over 1 positive + hard negatives).

  python training/train_reranker.py --epochs 1 --out models/finsight-reranker
"""
import argparse
import json
import random
import time

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

from finsight.config import ROOT, settings

DATA = settings.data_dir / "processed" / "reranker"


def load(split):
    return [json.loads(l) for l in (DATA / f"{split}.jsonl").read_text().splitlines()]


def evaluate(model: CrossEncoder, rows) -> dict:
    rr, hit1 = [], []
    for r in rows:
        docs = [r["positive"], *r["negatives"]]
        scores = model.predict([(r["query"], d) for d in docs], batch_size=32, show_progress_bar=False)
        rank = 1 + int((scores[1:] > scores[0]).sum())
        rr.append(1 / rank if rank <= 10 else 0.0)
        hit1.append(float(rank == 1))
    return {"mrr@10": round(float(np.mean(rr)), 4), "hit@1": round(float(np.mean(hit1)), 4), "n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--out", default=str(ROOT / "models" / "finsight-reranker"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    train, dev = load("train"), load("dev")
    pairs = [(r["query"], r["positive"], 1.0) for r in train] + [(r["query"], n, 0.0) for r in train for n in r["negatives"]]
    random.shuffle(pairs)
    ds = Dataset.from_dict({"query": [p[0] for p in pairs], "passage": [p[1] for p in pairs], "label": [p[2] for p in pairs]})
    print(f"train queries={len(train)} pairs={len(pairs)}  dev queries={len(dev)}")

    model = CrossEncoder(a.base, num_labels=1, max_length=a.max_length, device="cpu")
    before = evaluate(model, dev)
    print("dev before:", before)

    n_pos = len(train)
    # positives are 1 in (1 + #negatives): weight them up so the loss isn't dominated by negatives
    loss = BinaryCrossEntropyLoss(model, pos_weight=torch.tensor((len(pairs) - n_pos) / n_pos))
    args = CrossEncoderTrainingArguments(
        output_dir=str(ROOT / "models" / "_ckpt"), num_train_epochs=a.epochs, per_device_train_batch_size=a.batch_size,
        learning_rate=a.lr, warmup_ratio=0.1, logging_steps=50, save_strategy="no", report_to="none", seed=a.seed,
        use_cpu=True, dataloader_drop_last=False,
    )
    t = time.time()
    CrossEncoderTrainer(model=model, args=args, train_dataset=ds, loss=loss).train()
    train_s = time.time() - t
    after = evaluate(model, dev)
    print("dev after:", after)
    model.save_pretrained(a.out)
    report = {"base": a.base, "epochs": a.epochs, "lr": a.lr, "train_queries": len(train), "train_pairs": len(pairs),
              "train_seconds": round(train_s), "dev_before": before, "dev_after": after}
    (ROOT / "evals" / "results" / "reranker_training.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
