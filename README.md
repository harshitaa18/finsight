# FinSight: a financial report analyst agent

Ask a question about a company's SEC filing ("What was Amazon's operating margin in 2022?").
FinSight finds the right page in the filing, does any math, and answers with **page-level
citations**. Accuracy is measured on [FinanceBench](https://github.com/patronus-ai/financebench)
(150 open-source questions with gold answers and gold evidence pages, over 84 10-K/10-Q/8-K filings).

> Status: **Week 1: data pipeline + naive RAG baseline.** Results below are filled in only from real runs.

## Quickstart

```bash
make up            # Postgres 16 + pgvector in Docker
uv sync --extra dev
make data          # clone FinanceBench (PDFs + questions)
make parse         # PDF -> page text + markdown tables (cached in data/processed/pages)
make index         # chunk -> embed (bge-small, local) -> pgvector
cp .env.example .env   # add GEMINI_API_KEY
uv run python -m finsight.rag "What is the FY2018 capital expenditure amount for 3M?"
make eval          # all 150 questions -> evals/results/
```

## Pipeline (Week 1 baseline)

```
PDF ──PyMuPDF──> pages (text + tables as markdown) ──> page-bounded chunks + metadata
                                                         (company, year, doc_type, page)
                                                                    │ bge-small-en-v1.5 (384d)
question ──embed──> pgvector HNSW top-k (cosine) <──────────────────┘
                         │
                         └──> Gemini 2.5 Flash (JSON: answer + cited passage ids) ──> answer + [doc p.N]
```

| Decision | Why |
|---|---|
| Chunks never cross page boundaries | Every answer must cite a page; a chunk spanning pages makes citations ambiguous. |
| Tables extracted separately as Markdown | `get_text()` flattens a table into one number per line, losing which column (year) a value belongs to. |
| Header `[Company DOCTYPE Year]` prepended to each chunk | Many pages never name the company; the header lets embeddings separate 3M 2018 from 3M 2022. |
| One shared index over all 84 filings | Harder and more realistic than one index per filing: retrieval must find the right filing, not just the page. |
| pgvector instead of a dedicated vector DB | Vectors and metadata in one place: filters are SQL `WHERE`, and Postgres full-text search gives the keyword half of hybrid search (Week 2). |
| Local embeddings (bge-small) | Free, no rate limits; reranker fine-tuning in Week 2 uses the same sentence-transformers / PyTorch stack. |
| FinanceBench pages are 0-indexed | Verified against `evidence_text_full_page`; stored 0-based, shown 1-based. |

## Evaluation

`evals/run_eval.py` scores every question on:
- **Retrieval**: `page_hit@k`, `page_recall@k`, `doc_hit@k`, MRR against gold evidence pages.
- **Answers**: LLM judge (correct / incorrect / refusal, as in the FinanceBench paper); hallucination rate = incorrect answers; a CSV for manual spot checks.
- **Cost/latency**: tokens per question, p50/p95 latency.

## Results

| System | page_hit@5 | doc_hit@5 | Answer accuracy | Hallucination rate |
|---|---|---|---|---|
| Naive RAG (Week 1) | _pending_ | _pending_ | _pending_ | _pending_ |

## Roadmap
- **Week 2:** hybrid search (BM25 + vector) with company/year filters; a fine-tuned reranker (trained on filings *not* in the eval set); calculator tool.
- **Week 3:** LangGraph agent (route → retrieve / table lookup / calculate → draft → self-check → answer or "not found").
- **Week 4:** eval CI, FastAPI, Next.js UI, Docker deploy, Langfuse tracing.

## Data & licence
FinanceBench by Patronus AI (CC-BY-NC-4.0). Filings are public SEC documents. No proprietary data is used.
