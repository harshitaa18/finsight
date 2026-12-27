"""Build (query, positive, hard negatives) training data for the reranker.

NO LEAKAGE: only filings that NO FinanceBench eval question references are used
(the 150 questions touch 84 filings; FinanceBench ships 368). We assert this below.

Queries are synthesized from financial-statement tables, e.g. row "Purchases of property,
plant and equipment" under column 2019 in a Coca-Cola 10-K becomes
"What was Coca-Cola's purchases of property, plant and equipment in FY2019?".
The positive is that table's chunk. Hard negatives are the BM25 top hits from the SAME
filing that are on a different page: lexically similar but wrong. Those are exactly the
mistakes a reranker must learn to fix (random negatives would be too easy to teach much).
Split is by filing, so dev queries come from filings never seen in training.

  python training/make_reranker_data.py --n-filings 60                                   # templates only
  python training/make_reranker_data.py --n-filings 60 --llm-per-filing 32 --template-per-filing 10  # v2 mix

v1 lesson (measured): template-only data made every positive a TABLE; the fine-tuned model
learned "table = relevant" and ranked a table first for 136/150 FinanceBench questions, dropping
page_hit@5 from 50% (base reranker) to 33%. v2 adds natural LLM-written questions over a 50/50
mix of text and table chunks, so chunk type is no longer a shortcut.
"""
import argparse
import json
import random
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import bm25s
import Stemmer
from pydantic import BaseModel

from finsight.chunking import chunk_document
from finsight.config import settings
from finsight.data import load_doc_info, test_doc_names
from finsight.ingest import PAGES_DIR, PDF_DIR, _parse_one
from finsight.parsing import load_pages
from finsight.query_parse import keyword_query

OUT = settings.data_dir / "processed" / "reranker"
YEAR = re.compile(r"^(?:FY\s?)?((?:19|20)\d{2})$")
NUM = re.compile(r"^\(?-?\$?\s?[\d,]+\.?\d*\)?%?$")
TEMPLATES = [
    "What was {c}'s {l} in FY{y}?",
    "How much was {l} for {c} in fiscal {y}?",
    "{c} {l} {y}",
    "What did {c} report as {l} for {y}?",
    "Report the {l} of {c} for fiscal year {y}.",
]


BAD_LABEL = re.compile(r"^\(|in (millions|thousands|billions)|except per share|^total$|^year", re.I)


def is_line_item(label: str) -> bool:
    """Keep real line items ("Purchases of property, plant and equipment"), drop fragments
    like "(in millions)", "diluted", "2019" that make nonsense queries."""
    words = re.findall(r"[A-Za-z]{2,}", label)
    return 2 <= len(words) <= 14 and len(label) <= 90 and not BAD_LABEL.search(label) and not YEAR.match(label)


def table_queries(chunk, rng, max_per_table=3):
    lines = [l.strip("|").split("|") for l in chunk.content.splitlines()[1:]]
    header = next((cells for cells in lines if sum(bool(YEAR.match(c.strip())) for c in cells) >= 2), None)
    if not header:
        return []
    years = [YEAR.match(c.strip()).group(1) for c in header if YEAR.match(c.strip())]
    qs = []
    for cells in lines:
        label, vals = cells[0].strip(), [c.strip() for c in cells[1:] if NUM.match(c.strip())]
        if is_line_item(label) and len(vals) >= 2:
            y = rng.choice(years[: len(vals)])
            label = re.sub(r"\s+", " ", label).rstrip(":").lower()
            qs.append(rng.choice(TEMPLATES).format(c=chunk.company, l=label, y=y))
    rng.shuffle(qs)
    return qs[:max_per_table]


class GenQ(BaseModel):
    passage: int
    question: str  # "SKIP" if the passage has no answerable fact


class GenBatch(BaseModel):
    items: list[GenQ]


GEN_PROMPT = """You write evaluation questions for a financial analyst assistant.
For EACH numbered passage from {company}'s SEC filing ({doc}), write one question an equity
analyst might ask that is answered by a specific fact or figure in that passage alone.
Name the company and the fiscal period in the question. Vary the style: direct lookups,
"what drove ...", "how much did ... change", ratio inputs. Do not copy row labels verbatim;
paraphrase as an analyst would (e.g. "capital expenditure" for "purchases of property and equipment").
If a passage has no specific answerable fact (boilerplate, table of contents, signatures), use "SKIP".

{passages}"""


def informative(c) -> bool:
    body = c.content.split("]", 1)[-1]
    return len(body.split()) >= 60 and len(re.findall(r"\d", body)) >= 10 and "table of contents" not in body.lower()[:200]


def llm_queries(name, info, chunks, rng, per_filing, batch=8):
    """Natural questions from Gemini over a 50/50 sample of text and table chunks."""
    from finsight.llm import generate

    text = [c for c in chunks if c.kind == "text" and informative(c)]
    tabs = [c for c in chunks if c.kind == "table" and informative(c)]
    pick = rng.sample(text, min(len(text), per_filing // 2)) + rng.sample(tabs, min(len(tabs), per_filing // 2))
    out = []
    for i in range(0, len(pick), batch):
        group = pick[i : i + batch]
        passages = "\n\n".join(f"[{j}] {c.content[:2500]}" for j, c in enumerate(group, 1))
        try:
            r = generate(GEN_PROMPT.format(company=info["company"], doc=name, passages=passages), GenBatch, temperature=0.7)
        except Exception as e:  # rate limit exhaustion etc.: skip this batch
            print("gen failed:", repr(e)[:200])
            continue
        for it in r.parsed.items if r.parsed else []:
            if 1 <= it.passage <= len(group) and it.question.strip().upper() != "SKIP" and len(it.question) > 15:
                out.append((it.question.strip(), group[it.passage - 1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-filings", type=int, default=60)
    ap.add_argument("--negatives", type=int, default=4)
    ap.add_argument("--max-queries-per-filing", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm-per-filing", type=int, default=0, help="natural questions per filing generated by the LLM")
    ap.add_argument("--template-per-filing", type=int, default=None, help="cap on template queries per filing")
    a = ap.parse_args()
    rng = random.Random(a.seed)

    info, banned = load_doc_info(), test_doc_names()
    pool = sorted(n for n in info if n not in banned and (PDF_DIR / f"{n}.pdf").exists())
    # spread across companies rather than many years of one company
    by_co = defaultdict(list)
    for n in pool:
        by_co[info[n]["company"]].append(n)
    for v in by_co.values():
        rng.shuffle(v)
    chosen = []
    while len(chosen) < a.n_filings and any(by_co.values()):
        for co in sorted(by_co):
            if by_co[co] and len(chosen) < a.n_filings:
                chosen.append(by_co[co].pop())
    assert not set(chosen) & banned, "leakage: eval filing selected for training"

    todo = [n for n in chosen if not (PAGES_DIR / f"{n}.json").exists()]
    print(f"{len(chosen)} training filings from {len({info[n]['company'] for n in chosen})} companies; parsing {len(todo)}")
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(_parse_one, todo))

    stemmer = Stemmer.Stemmer("english")
    dev_docs = set(rng.sample(chosen, max(1, len(chosen) * 15 // 100)))
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"train": open(OUT / "train.jsonl", "w"), "dev": open(OUT / "dev.jsonl", "w")}
    counts = defaultdict(int)
    for name in chosen:
        chunks = chunk_document(load_pages(PAGES_DIR / f"{name}.json"), {**info[name], "doc_name": name}, settings.chunk_words, settings.chunk_overlap_words)
        if len(chunks) < 20:
            continue
        retriever = bm25s.BM25()
        retriever.index(bm25s.tokenize([c.content for c in chunks], stopwords="en", stemmer=stemmer, show_progress=False), show_progress=False)
        samples = [(q, c) for c in chunks if c.kind == "table" for q in table_queries(c, rng)]
        rng.shuffle(samples)
        samples = samples[: a.template_per_filing if a.template_per_filing is not None else a.max_queries_per_filing]
        if a.llm_per_filing:
            samples += llm_queries(name, info[name], chunks, rng, a.llm_per_filing)
        for q, pos in samples:
            toks = bm25s.tokenize([keyword_query(q)], stopwords="en", stemmer=stemmer, return_ids=False, show_progress=False)[0]
            scores = retriever.get_scores(toks)
            ranked = sorted(range(len(chunks)), key=lambda i: -scores[i])
            negs = [chunks[i].content for i in ranked[:30] if chunks[i].page_idx != pos.page_idx][: a.negatives - 1]
            negs.append(rng.choice([c for c in chunks if c.page_idx != pos.page_idx]).content)  # one easy negative
            split = "dev" if name in dev_docs else "train"
            out[split].write(json.dumps({"query": q, "positive": pos.content, "negatives": negs, "doc_name": name, "page_idx": pos.page_idx, "kind": pos.kind}) + "\n")
            counts[split] += 1
    print(dict(counts), "->", OUT)


if __name__ == "__main__":
    main()
