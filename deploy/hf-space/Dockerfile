# FinSight on a Hugging Face Docker Space: one container = Postgres + pgvector (read-only index,
# restored at build time), the FastAPI API and the static Next.js UI.
FROM node:22-slim AS ui
WORKDIR /ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci
COPY ui ./
# Empty API base -> the UI calls /ask, /page/... on its own origin.
RUN NEXT_OUTPUT=export NEXT_PUBLIC_API_URL="" npm run build

FROM pgvector/pgvector:pg16
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 HF_HOME=/opt/hf UV_PYTHON_INSTALL_DIR=/opt/python \
    FINSIGHT_STATIC_DIR=/app/static PGDATA=/app/pgdata PGHOST=/tmp \
    DATABASE_URL=postgresql://user@/finsight?host=/tmp
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN useradd -m -u 1000 user && mkdir -p /app /opt/hf /opt/python && chown -R user /app /opt/hf /opt/python
WORKDIR /app
USER user
COPY --chown=user pyproject.toml uv.lock README.md ./
RUN uv python install 3.12 && uv sync --frozen --no-dev --no-install-project --python 3.12
COPY --chown=user src ./src
COPY --chown=user api ./api
RUN uv sync --frozen --no-dev --python 3.12
RUN uv run --no-sync python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
# Index: restore the pg_dump of the chunks table into a cluster baked into the image.
COPY --chown=user chunks.dump /tmp/chunks.dump
RUN initdb -U user --auth=trust >/dev/null \
    && pg_ctl -w -o "-c listen_addresses= -k /tmp" start \
    && createdb finsight && psql -d finsight -c "CREATE EXTENSION vector" \
    && pg_restore -d finsight --no-owner /tmp/chunks.dump \
    && psql -d finsight -tc "select count(*) from chunks" \
    && pg_ctl -w stop && rm /tmp/chunks.dump
COPY --from=ui --chown=user /ui/out ./static
COPY --chown=user pdfs ./data/raw/financebench/pdfs
COPY --chown=user start.sh ./
EXPOSE 7860
CMD ["bash", "start.sh"]
