Postgres dump (pg_dump -Fc) of the FinSight `chunks` table: 84 FinanceBench filings,
40,530 chunks, bge-small-en-v1.5 embeddings (384-d). Public SEC filings only.
Restore: docker exec -i finsight-db pg_restore -U finsight -d finsight --clean --if-exists < chunks.dump
