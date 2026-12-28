# FinSight: a financial report analyst agent

Ask a question about a company's SEC filing, e.g. *"What was 3M's FY2018 capital expenditure?"*.
FinSight finds the right page in the right filing, does any arithmetic with a calculator
tool, checks that its sources support the answer, and replies with **page-level citations**,
or says *"Not found in the provided filings."* instead of guessing.

Accuracy is measured on [FinanceBench](https://github.com/patronus-ai/financebench): 150
open-source questions with gold answers and gold evidence pages over 84 real 10-K / 10-Q /
8-K / earnings filings.

> 🎥 Demo video: _coming soon_

**Stack:** Python · PyTorch · Hugging Face sentence-transformers · Postgres + pgvector · BM25 ·
LangGraph · Gemini (OpenAI-compatible API) · FastAPI · Next.js · Docker · GitHub Actions ·
Prometheus · Langfuse

## Results

All numbers below come from real runs of `evals/run_eval.py` on the 150 FinanceBench
open-source questions; each row adds one change to the row above. Retrieval runs need no
LLM. Answer runs use an LLM judge (see [Evaluation](#evaluation)).

<!-- RESULTS:START -->
### Retrieval ablation (n = 150, no LLM involved)

`page_hit@5` = a gold evidence page is in the top 5 chunks; `doc_hit@5` = the right filing is.

| Retriever | Page hit@1 | Page hit@5 | Page recall@10 | Doc hit@5 | MRR | p50 latency |
|---|---|---|---|---|---|---|
| BM25 only | 9.3% | 17.3% | 22.0% | 64.7% | 0.125 | – |
| Dense (bge-small) | 11.3% | 33.3% | 42.7% | 86.7% | 0.221 | 0.75 s |
| Hybrid (BM25 + dense, RRF) | 14.0% | 31.3% | 38.0% | 83.3% | 0.215 | – |
| Dense + company/year filters | 20.0% | 44.0% | 54.7% | 96.0% | 0.315 | 1.05 s |
| Hybrid + filters | 16.0% | 40.7% | 49.0% | 96.0% | 0.267 | – |
| **Dense + filters + cross-encoder rerank** (default) | **20.0%** | **50.0%** | **59.0%** | **97.3%** | **0.328** | 1.25 s |
| Hybrid + filters + rerank | 18.7% | 45.3% | 53.3% | 96.7% | 0.302 | – |
| Dense + filters + *my fine-tuned* rerank (v1) | 7.3% | 33.3% | 51.2% | 95.3% | 0.188 | – |
| Hybrid + filters + *my fine-tuned* rerank (v1) | 10.7% | 40.0% | 50.7% | 94.7% | 0.226 | – |

Paired tests on `page_hit@5` (bootstrap 95% CI, exact McNemar):

| Change | Δ | 95% CI | wins / losses | p |
|---|---|---|---|---|
| + metadata filters | **+10.7 pts** | [+6.0, +15.3] | 16 / 0 | < 0.001 |
| + base cross-encoder rerank | +6.0 pts | [−1.3, +12.7] | 19 / 10 | 0.14 (not significant) |
| hybrid instead of dense (with filters) | −3.3 pts | [−10.0, +3.3] | 11 / 16 | 0.44 (no gain) |
| fine-tuned v1 instead of no rerank | **−10.7 pts** | [−19.3, −2.0] | 16 / 32 | 0.03 (significantly worse) |

What this says:
- **Finding the right filing is the main lever.** Without filters, 13% of questions retrieve
  nothing from the right filing; parsing the company/year from the question fixes almost all
  of it and never hurts a question (16 wins, 0 losses).
- **Hybrid BM25 did not help here.** Every chunk shares boilerplate financial vocabulary, so
  BM25 adds noise as often as it adds exact matches. It stays in the code as an option, but
  the default is dense + filters + rerank.
- **My fine-tuned reranker (v1) made retrieval worse,** even though it improved a lot on its own
  held-out dev set (MRR@10 0.687 → 0.946, hit@1 0.488 → 0.893 on synthetic queries from
  unseen filings). Its training queries were generated from tables, so it learned
  "tables are relevant": it put a table at rank 1 for 136/150 test questions, while the base
  model did so for 9. That is distribution shift between synthetic training queries and
  real analyst questions, and it is why the dev set was not a sufficient check. The fix is
  training queries that match real questions (narrative + table, generated per chunk by
  an LLM), so its results are listed under [Limitations](#limitations) until it is measured.

### Answer quality (n = 150, Gemini 3.5 Flash-Lite as answerer and judge)

| System | Retriever | Correct | Hallucinated (wrong answer) | "Not found" | Cites a gold page | p50 / p95 latency | Input tokens / q |
|---|---|---|---|---|---|---|---|
| Naive RAG (baseline) | dense, top-5 | 34.7% | 7.3% | 58.0% | 26.0% | 1.78 s / 4.51 s | 2,199 |
| RAG | dense + filters + rerank | _run interrupted by the free-tier daily quota; rerun pending_ | | | | | |
| LangGraph agent | dense + filters + rerank | _run interrupted by the free-tier daily quota; rerun pending_ | | | | | |

Baseline accuracy by FinanceBench question type: domain-relevant 40%, metrics-generated 24%,
novel-generated 40%. Cost on the free tier is $0; output was 42 tokens per question on average.
<!-- RESULTS:END -->

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion [offline ingestion]
    PDF[SEC filing PDFs] -->|PyMuPDF text + tables| Pages[pages + markdown tables]
    Pages -->|page-bounded chunks + company/year/type/page metadata| Chunks
    Chunks -->|bge-small-en-v1.5| PG[(Postgres + pgvector)]
    Chunks --> BM25[(BM25 index)]
  end
  subgraph Agent [LangGraph agent]
    Q[question] --> A[analyze: company/year filters, sub-queries, needs math?]
    A --> R[retrieve: dense search within the filtered filing, cross-encoder rerank]
    R -->|needs math| C[calculate: LLM extracts cited operands, AST calculator computes]
    R --> D[draft answer with citations]
    C --> D
    D --> V{verify: do the cited pages support it?}
    V -->|yes| Ans[answer + page citations]
    V -->|no, first time| R
    V -->|no, after retry| NF["Not found"]
  end
  PG --> R
  BM25 --> R
  API[FastAPI /ask] --> Agent
  UI[Next.js UI] --> API
```

## Design decisions (and why)

| Decision | Why |
|---|---|
| **Chunks never cross page boundaries** | Every answer must cite a page; a chunk spanning two pages makes the citation ambiguous. |
| **Tables extracted separately as Markdown** | `get_text()` flattens a table into one number per line, losing which year column a number belongs to. Table detection is expensive (~0.8 s/page), so parsing is parallel and cached. |
| **`[Company DOCTYPE Year]` header on every chunk** | Most pages never name the company or year; the header lets both BM25 and embeddings tell 3M 2018 from 3M 2022. |
| **One shared index over all 84 filings** | Harder and more realistic than one index per filing: retrieval must find the right filing, not just the right page. |
| **pgvector (not a separate vector DB)** | Vectors and metadata live together, so filters are SQL `WHERE` clauses; one fewer service to run. HNSW for unfiltered search; filtered search scans the (small) subset exactly so it never returns fewer than k rows. |
| **Hybrid BM25 + dense with RRF (built, measured, not the default)** | The hypothesis: dense embeddings match meaning ("capex" ≈ "purchases of PP&E") and BM25 matches exact tokens (line items, years). RRF fuses on ranks, so scores need no calibration. Measured: no gain once filters are on (−3.3 pts, p = 0.44), so the default is dense only. |
| **Metadata filters parsed from the question** | Built from data analysis: 26/150 questions use nicknames (JnJ, JPM, AMEX), hence an alias table; when years appear, the gold filing's year is the latest one mentioned in 129/133 cases. Falls back to no filter if nothing matches. Uses only the question text, never the gold filing. |
| **Cross-encoder reranker** | A bi-encoder embeds query and passage separately (fast enough for 40k chunks); a cross-encoder reads them together (more accurate, but one forward pass per pair), so it only re-scores the top 30. The default is the base `ms-marco-MiniLM-L-6-v2`; my fine-tuned version is in the ablation above. |
| **Leak-free reranker training data** | Synthetic questions come from **60 of the 284 FinanceBench filings that no eval question uses** (asserted in code); the 150 test questions are never seen. Hard negatives are BM25 hits from the same filing on other pages. |
| **Calculator tool** | LLMs make arithmetic slips; the agent extracts cited operands and an expression, and a safe AST evaluator (numbers and operators only, no `eval`) computes the result. |
| **Verify step + "not found"** | For finance, a refusal is far cheaper than a confident wrong number. The verifier checks the draft against its cited pages, retries retrieval once, then refuses. |
| **Two LLM backends, one interface** | Gemini (free tier, OpenAI-compatible endpoint) or Claude (official Anthropic SDK), chosen by model name in config. Both return Pydantic-validated structured outputs, so the agent code never parses free text. Using a different model as judge than as answerer reduces self-preference bias. |

## Evaluation

`evals/run_eval.py --name NAME --retriever SPEC [--system rag|agent] [--retrieval-only]`

- **Retrieval** against gold evidence pages: `page_hit@k` (any gold page in the top k),
  `page_recall@k`, `doc_hit@k` (right filing at all), MRR.
- **Answers**: an LLM judge labels each answer *correct / incorrect / refusal*, the three
  labels FinanceBench uses. **Hallucination rate** = incorrect answers ÷ all questions
  (refusals are not hallucinations). Every run also writes `<name>_spotcheck.csv` for manual
  review of the judge.
- **Latency** p50/p95, **tokens per question**, and **cost per question** (token counts ×
  `PRICE_IN_PER_M` / `PRICE_OUT_PER_M`; $0 on the free tier).
- **CI**: `.github/workflows/eval.yml` re-runs a 19-question subset (3 filings) on pushes to `main`
  and fails if metrics drop below floors in `evals/thresholds.json`.

## Quickstart

```bash
docker compose up -d db            # Postgres 16 + pgvector
uv sync --extra dev
./scripts/download_data.sh         # FinanceBench PDFs + questions (~700 MB)
make parse index                   # PDF -> pages -> chunks -> embeddings -> pgvector (~1-2 h on CPU)
cp .env.example .env               # add GEMINI_API_KEY
uv run python -m finsight.rag "What is the FY2018 capital expenditure amount for 3M?"
uv run uvicorn api.main:app --port 8000      # API (docs at /docs, metrics at /metrics)
cd ui && npm install && npm run dev          # UI at http://localhost:3000
```

Reranker:
```bash
uv run python training/make_reranker_data.py --n-filings 60   # synthetic, leak-free
uv run python training/train_reranker.py --epochs 1           # -> models/finsight-reranker
```

Full stack in Docker: `docker compose --profile app up --build`.

## Observability

- **Prometheus** (`GET /metrics`): request latency histograms, end-to-end answer latency,
  LLM token counters (→ cost), and answered vs not-found counts.
- **Langfuse**: set `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` and every request becomes a
  trace with one span per agent step and one generation per LLM call (model + tokens).
  Disabled when keys are absent, so tests and CI don't depend on it.

## Deployment

The API image bakes in the embedding and reranker base weights. Free-tier options: the API on
Hugging Face Spaces (Docker SDK, 16 GB CPU) or Render, with Postgres + pgvector on Neon or
Supabase (both offer pgvector on free tiers), and the UI on Vercel or Render. Set
`DATABASE_URL`, `GEMINI_API_KEY` and `NEXT_PUBLIC_API_URL`.

## Repository layout

```
src/finsight/   parsing, chunking, embeddings, db, retrieval, query_parse, calculator, llm, rag, agent, judge, metrics
training/       reranker data generation + fine-tuning (PyTorch / sentence-transformers)
evals/          eval runner, ablation table, CI thresholds, results/*.json
api/            FastAPI service      ui/  Next.js app      tests/  pytest (no network needed)
```

## Limitations

- Gold evidence covers only the pages FinanceBench annotators chose; a correct answer
  sourced from a different page still counts as a retrieval miss.
- The LLM judge can be wrong, especially on open-ended "domain-relevant" questions; the
  spot-check CSVs exist so judgments can be audited.
- The fine-tuned reranker (v1) is worse than the base model on real questions (see Results):
  its template-generated table queries under-represent narrative questions. A v2 with
  LLM-generated queries is in progress.
- The judge is the same model family as the answerer (Gemini Flash-Lite), so it may share
  its blind spots; use the spot-check CSVs to audit it.
- BM25 query normalization (dropping instruction sentences like "Round to two decimals")
  was designed after looking at eval failures; there is no separate dev split of
  FinanceBench, so the BM25/hybrid rows are slightly optimistic.
- Free-tier quotas (500 requests/day on Flash-Lite) cap how many answer runs fit in a day;
  the eval runner is resumable for this reason.
- Scanned PDFs (no text layer) are not OCR'd.
- Indexing runs on CPU and takes 1–2 hours for 84 filings.

## Data & licence

FinanceBench by Patronus AI (CC-BY-NC-4.0). Filings are public SEC documents. No proprietary
or employer data is used.
