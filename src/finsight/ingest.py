"""Ingestion: PDF -> pages (cached JSON) -> chunks -> embeddings -> pgvector.

  python -m finsight.ingest parse   [--all] [--workers 4]   # slow (table detection), cached
  python -m finsight.ingest index   [--all] [--reset]       # chunk + embed + load

Default scope is the 84 filings referenced by the 150 eval questions, indexed together in
ONE shared store, so retrieval must also find the right company/filing (not just the page).
--all adds the other ~280 FinanceBench filings (harder: more distractors).
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from tqdm import tqdm

from .chunking import chunk_document
from .config import settings
from .data import load_doc_info, test_doc_names
from .parsing import load_pages, parse_pdf, save_pages

PDF_DIR = settings.fb_dir / "pdfs"
PAGES_DIR = settings.data_dir / "processed" / "pages"


def _scope(all_docs: bool, ids_file: str | None = None) -> list[str]:
    info = load_doc_info()
    if ids_file:  # only filings needed by these question ids (CI subset)
        from pathlib import Path

        from .data import load_questions

        ids = set(Path(ids_file).read_text().split())
        names = sorted({e.doc_name for q in load_questions() if q.id in ids for e in q.evidence})
    else:
        names = sorted(info) if all_docs else sorted(test_doc_names())
    return [n for n in names if (PDF_DIR / f"{n}.pdf").exists()]


def _parse_one(name: str) -> tuple[str, int, float]:
    t = time.time()
    pages = parse_pdf(PDF_DIR / f"{name}.pdf", extract_tables=True)
    save_pages(pages, PAGES_DIR / f"{name}.json")
    return name, len(pages), time.time() - t


def cmd_parse(all_docs: bool, workers: int, ids_file: str | None = None) -> None:
    todo = [n for n in _scope(all_docs, ids_file) if not (PAGES_DIR / f"{n}.json").exists()]
    print(f"parsing {len(todo)} filings with {workers} workers")
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_parse_one, n) for n in todo]
        for f in tqdm(as_completed(futs), total=len(futs)):
            try:
                name, n, dt = f.result()
                tqdm.write(f"{name}: {n} pages in {dt:.0f}s")
            except Exception as e:  # keep going; report at the end
                tqdm.write(f"FAILED: {e}")


def cmd_index(all_docs: bool, reset: bool, ids_file: str | None = None) -> None:
    from . import db
    from .embeddings import dim, embed_passages

    info = load_doc_info()
    conn = db.connect()
    db.init_schema(conn, dim(), reset=reset)
    done = db.ingested_docs(conn)
    names = [n for n in _scope(all_docs, ids_file) if n not in done and (PAGES_DIR / f"{n}.json").exists()]
    total = 0
    for name in tqdm(names, desc="index"):
        meta = {**info[name], "doc_name": name}
        chunks = chunk_document(load_pages(PAGES_DIR / f"{name}.json"), meta, settings.chunk_words, settings.chunk_overlap_words)
        vecs = embed_passages([c.content for c in chunks])
        db.insert_chunks(conn, chunks, vecs)
        total += len(chunks)
    db.build_index(conn)
    n = conn.execute("SELECT count(*), count(DISTINCT doc_name) FROM chunks").fetchone()
    print(f"inserted {total} chunks; table now has {n[0]} chunks from {n[1]} filings")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["parse", "index"])
    ap.add_argument("--all", action="store_true", help="all FinanceBench filings, not just eval ones")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--ids-file", help="only filings used by the question ids in this file")
    a = ap.parse_args()
    cmd_parse(a.all, a.workers, a.ids_file) if a.cmd == "parse" else cmd_index(a.all, a.reset, a.ids_file)


if __name__ == "__main__":
    main()
