"""PDF -> per-page text and tables using PyMuPDF.

Design choice: we keep page boundaries intact because every answer must cite a page.
Tables are extracted separately as Markdown so row/column structure survives; plain
`get_text()` flattens a table into one number per line, which loses which column a
number belongs to (a common failure mode on financial statements).
"""
from dataclasses import dataclass, field
from pathlib import Path

import json
import re

import pymupdf

NUM_RE = re.compile(r"\(?\$?\d[\d,]*\.?\d*\)?%?")


def looks_tabular(text: str, min_numbers: int = 30) -> bool:
    """Cheap gate: table detection is ~0.8s/page, so only run it on number-dense pages
    (financial statements, segment tables). Prose pages skip it."""
    return len(NUM_RE.findall(text)) >= min_numbers


@dataclass
class Page:
    page_idx: int  # 0-indexed
    text: str
    tables: list[str] = field(default_factory=list)  # markdown


def parse_pdf(path: Path, extract_tables: bool = True) -> list[Page]:
    pages = []
    with pymupdf.open(path) as doc:
        for i, pg in enumerate(doc):
            text = pg.get_text("text")
            tables = []
            if extract_tables and looks_tabular(text):
                try:
                    for t in pg.find_tables().tables:
                        md = t.to_markdown(clean=True).strip()
                        if md.count("\n") >= 2:  # header + separator + at least one row
                            tables.append(md)
                except Exception:  # malformed pages shouldn't kill a whole filing
                    pass
            pages.append(Page(i, text, tables))
    return pages


def save_pages(pages: list[Page], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([p.__dict__ for p in pages]))


def load_pages(path: Path) -> list[Page]:
    return [Page(**d) for d in json.loads(path.read_text())]
