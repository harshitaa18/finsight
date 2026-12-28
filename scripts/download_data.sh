#!/usr/bin/env bash
# Download FinanceBench (Patronus AI, CC-BY-NC-4.0): 150 open-source questions + 368 SEC filing PDFs (~700MB).
#   ./scripts/download_data.sh             questions, metadata and PDFs
#   ./scripts/download_data.sh --metadata  questions + metadata only (a few MB; used by unit tests in CI)
set -euo pipefail
DEST="$(dirname "$0")/../data/raw/financebench"
if [ "${1:-}" = "--metadata" ]; then
  if [ -f "$DEST/data/financebench_open_source.jsonl" ]; then echo "already present: $DEST/data"; exit 0; fi
  git clone --depth 1 --filter=blob:none --sparse https://github.com/patronus-ai/financebench.git "$DEST"
  git -C "$DEST" sparse-checkout set data
  echo "questions: $(wc -l < "$DEST/data/financebench_open_source.jsonl")"
  exit 0
fi
if [ -d "$DEST/.git" ]; then
  # upgrade a metadata-only checkout to the full dataset
  git -C "$DEST" sparse-checkout disable 2>/dev/null || true
else
  git clone --depth 1 https://github.com/patronus-ai/financebench.git "$DEST"
fi
echo "questions: $(wc -l < "$DEST/data/financebench_open_source.jsonl")  pdfs: $(ls "$DEST/pdfs" | wc -l)"
