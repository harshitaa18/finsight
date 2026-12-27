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
_pending: filled in from `evals/results/*_summary.json`_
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
    A --> R[retrieve: BM25 + vector, RRF fusion, fine-tuned cross-encoder rerank]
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
| **Hybrid BM25 + dense with RRF** | Dense embeddings match meaning ("capex" ≈ "purchases of PP&E"); BM25 matches exact tokens (line items, tickers, years). RRF fuses on ranks, so BM25's unbounded scores and cosine scores never need calibrating against each other. |
| **Metadata filters parsed from the question** | Built from data analysis: 26/150 questions use nicknames (JnJ, JPM, AMEX), hence an alias table; when years appear, the gold filing's year is the latest one mentioned in 129/133 cases. Falls back to no filter if nothing matches. Uses only the question text, never the gold filing. |
| **Fine-tuned cross-encoder reranker** | A bi-encoder embeds query and passage separately (fast enough for 80k chunks); a cross-encoder reads them together (more accurate, but one forward pass per pair), so it only re-scores the top 30. |
| **Leak-free reranker training data** | Synthetic questions are generated from tables in **284 FinanceBench filings that no eval question uses** (asserted in code); the 150 test questions are never seen. Hard negatives are BM25 hits from the same filing on other pages. |
| **Calculator tool** | LLMs make arithmetic slips; the agent extracts cited operands and an expression, and a safe AST evaluator (numbers and operators only, no `eval`) computes the result. |
| **Verify step + "not found"** | For finance, a refusal is far cheaper than a confident wrong number. The verifier checks the draft against its cited pages, retries retrieval once, then refuses. |
| **OpenAI-compatible LLM client** | Gemini via its OpenAI-compatible endpoint; switching to any other compatible model is a config change. Pydantic schemas give structured JSON outputs. |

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
- Reranker training queries are template-generated from tables, so they under-represent
  narrative questions ("what drove margin change?").
- Scanned PDFs (no text layer) are not OCR'd.
- Indexing runs on CPU and takes 1–2 hours for 84 filings.

## Data & licence

FinanceBench by Patronus AI (CC-BY-NC-4.0). Filings are public SEC documents. No proprietary
or employer data is used.
