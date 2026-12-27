"""Configurable retriever used for every ablation:

  vector  : dense bge-small embeddings, pgvector HNSW (Week 1 baseline)
  bm25    : Okapi BM25 over the same chunks (bm25s, in memory)
  hybrid  : both, fused with Reciprocal Rank Fusion (RRF)
  + filters: restrict to the company / fiscal year parsed from the question
  + rerank : a cross-encoder re-scores the top candidates (base or fine-tuned)

Why hybrid: dense embeddings capture meaning ("capex" ~ "purchases of PP&E") but blur exact
tokens; BM25 nails exact terms (line-item names, "EBITDAR", tickers, years). They fail on
different questions, so fusing them helps.
Why RRF instead of adding scores: BM25 scores are unbounded and cosine is in [-1,1], so raw
scores aren't comparable. RRF uses only ranks: score(d) = sum_i 1/(60 + rank_i(d)).
"""
from dataclasses import dataclass
from functools import lru_cache

import bm25s
import numpy as np
import Stemmer

from . import db
from .embeddings import embed_query
from .query_parse import keyword_query, parse

RRF_K = 60
POOL = 50  # candidates per retriever before fusion / reranking


@dataclass(frozen=True)
class RetrieverConfig:
    mode: str = "vector"  # vector | bm25 | hybrid
    filters: bool = False
    reranker: str | None = None  # HF model id or local path of a cross-encoder
    rerank_pool: int = 30

    @classmethod
    def from_spec(cls, spec: str) -> "RetrieverConfig":
        """'hybrid+filters+rerank=models/reranker' -> config"""
        parts = spec.split("+")
        kw = {"mode": parts[0]}
        for p in parts[1:]:
            if p == "filters":
                kw["filters"] = True
            elif p.startswith("rerank"):
                kw["reranker"] = p.split("=", 1)[1] if "=" in p else "cross-encoder/ms-marco-MiniLM-L-6-v2"
        return cls(**kw)


class Corpus:
    """All chunk rows + a BM25 index, loaded once from Postgres."""

    def __init__(self, conn):
        rows = conn.execute("SELECT id, doc_name, company, year, page_idx, kind, content FROM chunks ORDER BY id").fetchall()
        cols = ["id", "doc_name", "company", "year", "page_idx", "kind", "content"]
        self.rows = [dict(zip(cols, r, strict=True)) for r in rows]
        self.id_pos = {r["id"]: i for i, r in enumerate(self.rows)}
        self.company = np.array([r["company"] for r in self.rows])
        self.year = np.array([r["year"] or -1 for r in self.rows])
        self.stemmer = Stemmer.Stemmer("english")
        self.bm25 = bm25s.BM25()
        self.bm25.index(bm25s.tokenize([r["content"] for r in self.rows], stopwords="en", stemmer=self.stemmer, show_progress=False), show_progress=False)

    def mask(self, company: str | None, year: int | None) -> np.ndarray | None:
        if company is None:
            return None
        m = self.company == company
        if year is not None and (m & (self.year == year)).any():
            m = m & (self.year == year)
        return m if m.any() else None

    def bm25_search(self, query: str, k: int, mask: np.ndarray | None) -> list[dict]:
        toks = bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer, return_ids=False, show_progress=False)[0]
        scores = self.bm25.get_scores(toks)
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [{**self.rows[i], "score": float(scores[i])} for i in top if np.isfinite(scores[i]) and scores[i] > 0]


@lru_cache(maxsize=4)
def _cross_encoder(name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name, device="cpu", max_length=512)


def rrf(rank_lists: list[list[dict]], k: int = RRF_K) -> list[dict]:
    scores, items = {}, {}
    for lst in rank_lists:
        for rank, c in enumerate(lst, 1):
            scores[c["id"]] = scores.get(c["id"], 0.0) + 1.0 / (k + rank)
            items.setdefault(c["id"], c)
    return [{**items[i], "score": s} for i, s in sorted(scores.items(), key=lambda x: -x[1])]


class Retriever:
    def __init__(self, conn, cfg: RetrieverConfig, corpus: Corpus | None = None, conn_factory=None):
        """conn_factory: returns a per-thread connection when the retriever is used from threads."""
        self.conn, self.cfg = conn, cfg
        self.conn_factory = conn_factory or (lambda: conn)
        needs_corpus = cfg.mode != "vector" or cfg.filters
        self.corpus = corpus or (Corpus(conn) if needs_corpus else None)

    def search(self, question: str, k: int = 10) -> list[dict]:
        cfg = self.cfg
        meta = parse(question) if cfg.filters else None
        mask = self.corpus.mask(meta.company, meta.year) if meta and self.corpus else None
        allowed = None if mask is None else [r["id"] for r, ok in zip(self.corpus.rows, mask, strict=True) if ok]
        pool = max(POOL, k, cfg.rerank_pool if cfg.reranker else 0)
        lists = []
        if cfg.mode in ("vector", "hybrid"):
            lists.append(db.vector_search(self.conn_factory(), embed_query(question), pool, allowed_ids=allowed))
        if cfg.mode in ("bm25", "hybrid"):
            lists.append(self.corpus.bm25_search(keyword_query(question), pool, mask))
        cands = lists[0] if len(lists) == 1 else rrf(lists)
        if cfg.reranker:
            cands = cands[: cfg.rerank_pool]
            scores = _cross_encoder(cfg.reranker).predict([(question, c["content"]) for c in cands], batch_size=16)
            cands = [{**c, "score": float(s)} for c, s in sorted(zip(cands, scores, strict=True), key=lambda x: -x[1])]
        return cands[:k]
