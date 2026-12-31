"""FinanceBench questions, page text and the dev/test split."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

RAW = Path("data/raw")
PAGES = Path("data/pages.jsonl")


@dataclass(frozen=True)
class Question:
    id: str
    company: str
    doc: str
    text: str
    answer: str
    kind: str
    gold: frozenset  # {(doc, zero-based page)}


@dataclass(frozen=True)
class Page:
    doc: str
    page: int
    text: str


def load_questions(path: Path = RAW / "questions.jsonl") -> list[Question]:
    out = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        gold = frozenset((e.get("doc_name") or r["doc_name"], e["evidence_page_num"]) for e in r["evidence"])
        out.append(Question(r["financebench_id"], r["company"], r["doc_name"], r["question"], r["answer"],
                            r["question_type"], gold))
    return out


def split(questions: list[Question]) -> tuple[list[Question], list[Question]]:
    """Dev and test share no company. Companies are taken in alphabetical order, every third one is dev."""
    companies = sorted({q.company for q in questions})
    dev = set(companies[::3])
    return [q for q in questions if q.company in dev], [q for q in questions if q.company not in dev]


def extract_pages() -> list[Page]:
    """Text of every page of every filing, cached in data/pages.jsonl."""
    if PAGES.exists():
        return [Page(**json.loads(line)) for line in PAGES.read_text().splitlines()]
    import pypdfium2 as pdfium

    pages = []
    for path in sorted((RAW / "pdfs").glob("*.pdf")):
        pdf = pdfium.PdfDocument(path)
        for i, page in enumerate(pdf):
            text = page.get_textpage().get_text_bounded()
            pages.append(Page(path.stem, i, re.sub(r"[ \t]+", " ", text.replace("\r", ""))))
        pdf.close()
    PAGES.write_text("".join(json.dumps(p.__dict__) + "\n" for p in pages))
    return pages
