"""Extract company + fiscal year from a question, for metadata filtering.

Uses ONLY the question text (never the gold doc_name). Data analysis on FinanceBench:
- 26/150 questions use a nickname/ticker (JnJ, JPM, AMEX, Coca Cola, MGM), hence ALIASES.
- When years are mentioned, the gold filing's period equals the LATEST year mentioned
  in 129/133 questions (e.g. "FY2021 vs FY2022" -> the FY2022 10-K), hence max(years).
"""
import re
from dataclasses import dataclass

from .data import load_doc_info

ALIASES = {
    "Johnson & Johnson": ["jnj", "j&j", "johnson and johnson"],
    "JPMorgan": ["jpm", "jp morgan", "jpmorgan chase"],
    "American Express": ["amex"],
    "Coca-Cola": ["coca cola", "coke"],
    "MGM Resorts": ["mgm"],
    "AES Corporation": ["aes"],
    "PG&E Corporation": ["pg&e", "pacific gas"],
    "McDonalds": ["mcdonald's", "mcdonald"],
    "Paypal": ["paypal"],
    "Activision Blizzard": ["activision"],
    "Block": ["block inc", "square"],
    "Kraft Heinz": ["kraft"],
    "Lockheed Martin": ["lockheed"],
    "CVS Health": ["cvs"],
    "Ulta Beauty": ["ulta"],
}
YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")


@dataclass
class QueryMeta:
    company: str | None
    year: int | None


def _patterns() -> list[tuple[re.Pattern, str]]:
    companies = sorted({v["company"] for v in load_doc_info().values()})
    pats = []
    for c in companies:
        names = {c.lower(), c.lower().replace("-", " ")} | set(ALIASES.get(c, []))
        for n in names:
            pats.append((re.compile(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])"), c))
    # longest names first so "american express" wins over shorter overlaps
    return sorted(pats, key=lambda p: -len(p[0].pattern))


_PATS: list | None = None


def parse(question: str) -> QueryMeta:
    global _PATS
    _PATS = _PATS or _patterns()
    q = question.lower()
    company = next((c for pat, c in _PATS if pat.search(q)), None)
    years = [int(y) for y in YEAR_RE.findall(question)]
    return QueryMeta(company, max(years) if years else None)


INSTRUCTION = re.compile(
    r"^(give|answer|please|respond|provide|use|round|calculate what|if .{0,40}(not|n't) (useful|available|relevant)|"
    r"(this|the) (metric|ratio) is (defined|calculated))",
    re.I,
)


def keyword_query(question: str) -> str:
    """Normalize a question for BM25 (keyword) search:
    - split fiscal-year tokens: 'FY2018' -> '2018' (filings write the bare year in tables);
    - drop instruction sentences ('Give a response ... relying on the cash flow statement')
      whose words (question, response, details, shown) only add noise to lexical matching.
    The dense retriever still gets the full question."""
    q = re.sub(r"\bFY\s?((?:19|20)\d{2})\b", r"\1", question, flags=re.I)
    sents = re.split(r"(?<=[.?!])\s+", q)
    kept = [s for s in sents if not INSTRUCTION.match(s.strip())]
    return " ".join(kept or sents)
