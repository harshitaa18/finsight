# FinSight API image (CPU). Model weights are baked in at build time so cold starts don't download.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 HF_HOME=/opt/hf
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY api ./api
RUN uv sync --frozen --no-dev
RUN uv run python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
# Fine-tuned reranker + filings PDFs (for page previews) are mounted or copied at deploy time:
#   -v ./models:/app/models -v ./data/raw/financebench/pdfs:/app/data/raw/financebench/pdfs
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
