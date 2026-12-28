#!/usr/bin/env bash
# Start the baked-in Postgres, then the API (which also serves the UI) on the Space port.
set -e
pg_ctl -w -o "-c listen_addresses=localhost" -l /tmp/pg.log start
exec uv run --no-sync uvicorn api.main:app --host 0.0.0.0 --port 7860
