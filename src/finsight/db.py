"""Postgres + pgvector storage.

Why pgvector over a dedicated vector DB: one database holds vectors AND metadata, so
company/year filters (Week 2) are plain SQL WHERE clauses, and Postgres full-text search
gives us the BM25-style half of hybrid search without another service.
"""
import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .config import settings

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id         BIGSERIAL PRIMARY KEY,
    doc_name   TEXT NOT NULL,
    company    TEXT NOT NULL,
    year       INT,
    doc_type   TEXT,
    page_idx   INT NOT NULL,
    kind       TEXT NOT NULL,
    chunk_idx  INT NOT NULL,
    content    TEXT NOT NULL,
    embedding  vector({dim}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_name);
CREATE INDEX IF NOT EXISTS chunks_company_year_idx ON chunks (company, year);
"""

# HNSW: approximate nearest neighbour index; cosine distance since embeddings are normalized.
HNSW = "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);"


def connect() -> psycopg.Connection:
    conn = psycopg.connect(settings.database_url, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    register_vector(conn)
    return conn


def init_schema(conn, dim: int, reset: bool = False) -> None:
    if reset:
        conn.execute("DROP TABLE IF EXISTS chunks;")
    conn.execute(SCHEMA.format(dim=dim))


def ingested_docs(conn) -> set[str]:
    return {r[0] for r in conn.execute("SELECT DISTINCT doc_name FROM chunks")}


def insert_chunks(conn, chunks, vectors: np.ndarray) -> None:
    with conn.cursor() as cur:
        with cur.copy(
            "COPY chunks (doc_name, company, year, doc_type, page_idx, kind, chunk_idx, content, embedding) FROM STDIN WITH (FORMAT BINARY)"
        ) as copy:
            copy.set_types(["text", "text", "int4", "text", "int4", "text", "int4", "text", "vector"])
            for c, v in zip(chunks, vectors, strict=True):
                copy.write_row((c.doc_name, c.company, c.year, c.doc_type, c.page_idx, c.kind, c.chunk_idx, c.content, v))


def build_index(conn) -> None:
    conn.execute(HNSW)


def vector_search(conn, qvec: np.ndarray, k: int = 5, allowed_ids: list[int] | None = None) -> list[dict]:
    if allowed_ids is None:
        sql, params = "", ()
    else:
        # Filtered search: the metadata subset (one filing, ~1-3k chunks) is small, so an exact
        # scan is fast and avoids HNSW's post-filtering returning fewer than k rows.
        sql, params = "WHERE id = ANY(%s)", (allowed_ids,)
    rows = conn.execute(
        f"""SELECT id, doc_name, company, year, page_idx, kind, content, 1 - (embedding <=> %s) AS score
           FROM chunks {sql} ORDER BY embedding <=> %s LIMIT %s""",
        (qvec, *params, qvec, k),
    ).fetchall()
    cols = ["id", "doc_name", "company", "year", "page_idx", "kind", "content", "score"]
    return [dict(zip(cols, r, strict=True)) for r in rows]
