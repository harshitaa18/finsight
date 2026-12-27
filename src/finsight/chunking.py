"""Page-aware chunking with metadata.

- Chunks never cross a page boundary, so each chunk maps to exactly one citable page.
- Text is split into overlapping word windows (overlap keeps sentences that straddle a
  boundary retrievable from at least one chunk).
- Each table becomes its own chunk (kind="table"), prefixed with a header line so the
  embedding knows which company/year it belongs to.
"""
import re
from dataclasses import dataclass


@dataclass
class Chunk:
    doc_name: str
    company: str
    year: int | None
    doc_type: str
    page_idx: int
    kind: str  # "text" | "table"
    chunk_idx: int
    content: str

    @property
    def citation(self) -> str:
        return f"{self.doc_name} p.{self.page_idx + 1}"


def _clean(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def split_words(text: str, size: int, overlap: int) -> list[str]:
    if size <= overlap:
        raise ValueError("chunk size must exceed overlap")
    words = text.split()
    if not words:
        return []
    out, step = [], size - overlap
    for start in range(0, len(words), step):
        out.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return out


def chunk_document(pages, meta: dict, size: int = 250, overlap: int = 50, min_words: int = 8) -> list[Chunk]:
    company, doc_name = meta["company"], meta["doc_name"]
    year = meta.get("doc_period")
    doc_type = meta.get("doc_type", "unknown")
    header = f"[{company} {doc_type.upper()} {year}]"
    chunks: list[Chunk] = []
    for p in pages:
        for piece in split_words(_clean(p.text), size, overlap):
            if len(piece.split()) >= min_words:
                chunks.append(Chunk(doc_name, company, year, doc_type, p.page_idx, "text", len(chunks), f"{header} {piece}"))
        for t in p.tables:
            chunks.append(Chunk(doc_name, company, year, doc_type, p.page_idx, "table", len(chunks), f"{header}\n{t}"))
    return chunks
