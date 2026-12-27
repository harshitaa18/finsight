"""Loaders for the FinanceBench open-source split (questions + filing metadata)."""
import json
from dataclasses import dataclass
from pathlib import Path

from .config import settings


@dataclass
class Evidence:
    doc_name: str
    page_idx: int  # 0-indexed, same as PyMuPDF (verified against evidence_text_full_page)
    text: str


@dataclass
class Question:
    id: str
    company: str
    doc_name: str
    question: str
    answer: str
    question_type: str
    reasoning: str | None
    evidence: list[Evidence]


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_questions(fb_dir: Path | None = None) -> list[Question]:
    fb_dir = fb_dir or settings.fb_dir
    out = []
    for r in _jsonl(fb_dir / "data" / "financebench_open_source.jsonl"):
        out.append(
            Question(
                id=r["financebench_id"],
                company=r["company"],
                doc_name=r["doc_name"],
                question=r["question"],
                answer=r["answer"],
                question_type=r["question_type"],
                reasoning=r.get("question_reasoning"),
                evidence=[
                    Evidence(e["doc_name"], int(e["evidence_page_num"]), e["evidence_text"])
                    for e in r["evidence"]
                ],
            )
        )
    return out


def load_doc_info(fb_dir: Path | None = None) -> dict[str, dict]:
    """doc_name -> {company, gics_sector, doc_type, doc_period, doc_link}"""
    fb_dir = fb_dir or settings.fb_dir
    return {r["doc_name"]: r for r in _jsonl(fb_dir / "data" / "financebench_document_information.jsonl")}


def test_doc_names() -> set[str]:
    """Filings referenced by the 150 eval questions. Week 2 training data must come from OTHER filings."""
    return {e.doc_name for q in load_questions() for e in q.evidence} | {q.doc_name for q in load_questions()}
