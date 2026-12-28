"""FinSight HTTP API (FastAPI).

  uvicorn api.main:app --port 8000

Endpoints
  POST /ask                  {question, mode: "agent"|"rag"} -> answer, citations, agent steps
  GET  /filings              indexed filings (company, year, type)
  GET  /page/{doc}/{page}    PNG of a cited filing page (1-indexed), for the UI's citation preview
  GET  /health               liveness + DB check
  GET  /metrics              Prometheus metrics (request latency, LLM tokens, outcomes)

Observability: Prometheus for service health (latency histograms, error and refusal counts,
token usage -> cost), Langfuse (if keys are set) for per-request traces of each agent step.
"""
import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import pymupdf
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from finsight import db, rag, tracing
from finsight.agent import NOT_FOUND, FinSightAgent
from finsight.config import settings
from finsight.retrieval import Retriever, RetrieverConfig

RETRIEVER_SPEC = "vector+filters+rerank"  # overridden by FINSIGHT_RETRIEVER env (e.g. add +rerank=models/finsight-reranker)

REQS = Histogram("finsight_request_seconds", "HTTP request latency", ["path", "status"])
ASK = Histogram("finsight_ask_seconds", "End-to-end answer latency", ["mode"], buckets=(1, 2, 5, 10, 20, 40, 80))
TOKENS = Counter("finsight_llm_tokens_total", "LLM tokens used", ["direction"])
OUTCOMES = Counter("finsight_answers_total", "Answers by outcome", ["mode", "outcome"])

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    conn = db.connect()
    spec = os.getenv("FINSIGHT_RETRIEVER", RETRIEVER_SPEC)
    retriever = Retriever(conn, RetrieverConfig.from_spec(spec))  # builds BM25 index once
    state.update(conn=conn, retriever=retriever, agent=FinSightAgent(retriever), spec=spec)
    yield
    tracing.flush()
    conn.close()


app = FastAPI(title="FinSight", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.time()
    resp = await call_next(request)
    route = request.scope.get("route")
    REQS.labels(getattr(route, "path", "unmatched"), resp.status_code).observe(time.time() - t)
    return resp


class AskIn(BaseModel):
    question: str = Field(min_length=5, max_length=1000)
    mode: str = Field("agent", pattern="^(agent|rag)$")


@app.post("/ask")
async def ask(body: AskIn):
    t = time.time()
    if body.mode == "agent":
        out = await run_in_threadpool(state["agent"].run, body.question)
    else:
        r = await run_in_threadpool(rag.answer, state["conn"], body.question, settings.top_k, state["retriever"])
        out = {"question": r.question, "answer": r.answer, "citations": r.citations, "steps": [], "calc": None,
               "retrieved": r.retrieved, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens}
    out["latency_s"] = round(time.time() - t, 2)
    ASK.labels(body.mode).observe(out["latency_s"])
    TOKENS.labels("input").inc(out["input_tokens"])
    TOKENS.labels("output").inc(out["output_tokens"])
    OUTCOMES.labels(body.mode, "not_found" if out["answer"] == NOT_FOUND else "answered").inc()
    return out


@app.get("/filings")
def filings():
    rows = state["conn"].execute("SELECT doc_name, company, year, doc_type, count(*) FROM chunks GROUP BY 1,2,3,4 ORDER BY 2,3").fetchall()
    return [{"doc_name": r[0], "company": r[1], "year": r[2], "doc_type": r[3], "chunks": r[4]} for r in rows]


@lru_cache(maxsize=256)
def _render(doc_name: str, page: int) -> bytes:
    path = settings.fb_dir / "pdfs" / f"{doc_name}.pdf"
    if "/" in doc_name or ".." in doc_name or not path.exists():
        raise HTTPException(404, "unknown filing")
    with pymupdf.open(path) as doc:
        if not 1 <= page <= len(doc):
            raise HTTPException(404, "page out of range")
        return doc[page - 1].get_pixmap(dpi=110).tobytes("png")


@app.get("/page/{doc_name}/{page}")
def page_image(doc_name: str, page: int):
    return Response(_render(doc_name, page), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/health")
def health():
    state["conn"].execute("SELECT 1")
    return {"status": "ok", "retriever": state["spec"], "llm": settings.llm_model, "tracing": tracing.ENABLED}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# Single-container deploy: serve the statically exported UI from the same origin (mounted last so
# it never shadows an API route). Unset locally, where the UI runs with `npm run dev`.
_static = os.getenv("FINSIGHT_STATIC_DIR")
if _static and Path(_static).is_dir():
    app.mount("/", StaticFiles(directory=_static, html=True), name="ui")
