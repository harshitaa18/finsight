.PHONY: up data parse index eval-retrieval eval test
up:            ; docker compose up -d
data:          ; ./scripts/download_data.sh
parse:         ; uv run python -m finsight.ingest parse --workers 4
index:         ; uv run python -m finsight.ingest index
eval-retrieval:; uv run python evals/run_eval.py --name baseline_retrieval --retrieval-only
eval:          ; uv run python evals/run_eval.py --name baseline
test:          ; uv run pytest -q
