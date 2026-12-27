#!/usr/bin/env bash
# Download FinanceBench (Patronus AI, CC-BY-NC-4.0): 150 open-source questions + 368 SEC filing PDFs (~700MB).
set -euo pipefail
DEST="$(dirname "$0")/../data/raw/financebench"
if [ -d "$DEST/.git" ]; then echo "already present: $DEST"; exit 0; fi
git clone --depth 1 https://github.com/patronus-ai/financebench.git "$DEST"
echo "questions: $(wc -l < "$DEST/data/financebench_open_source.jsonl")  pdfs: $(ls "$DEST/pdfs" | wc -l)"
