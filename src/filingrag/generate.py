"""Compare three settings on numeric test questions: no pages, retrieved pages, and the labelled pages."""

import json
from pathlib import Path

from . import answer, grade
from .data import extract_pages, load_questions, split
from .index import Retriever

SETTINGS = ("closed-book", "retrieved", "labelled-pages")
TOP_PAGES = 5
# The configuration with the best recall@5 on the dev split (results/retrieval.json).
BEST = {"method": "dense", "route": True}


def run(which: str = "test", out: Path = Path("results/answers.jsonl"), retriever_config: dict | None = None):
    """One line per question and setting. Finished lines are skipped, so an interrupted run resumes."""
    config = retriever_config or BEST
    dev, test = split(load_questions())
    questions = [q for q in (dev if which == "dev" else test) if grade.is_numeric(q.answer)]
    pages = {(p.doc, p.page): p for p in extract_pages()}
    done = set()
    if out.exists():
        done = {(r["id"], r["setting"]) for r in map(json.loads, out.read_text().splitlines())}
    retriever = Retriever(list(pages.values()))
    model = answer.LocalModel()
    for n, q in enumerate(questions, 1):
        for setting in SETTINGS:
            if (q.id, setting) in done:
                continue
            if setting == "closed-book":
                keys = []
            elif setting == "retrieved":
                keys = retriever.search(q.text, **config)[:TOP_PAGES]
            else:
                keys = sorted(q.gold)
            given = [pages[k] for k in keys]
            raw = model.complete(answer.SYSTEM, answer.prompt(q.text, given)) if given else \
                model.complete(answer.CLOSED_BOOK, f"Question: {q.text}")
            reply = answer.parse_reply(raw, len(given))
            record = {
                "id": q.id, "setting": setting, "company": q.company,
                "correct": grade.correct(reply.answer, q.answer, q.text),
                "not_found": "NOT FOUND" in reply.answer.upper(),
                "evidence_retrieved": q.gold <= set(keys),
                "inputs": len(reply.inputs),
                "unsupported_inputs": answer.unsupported_inputs(reply, given) if given else [],
                "cited_evidence": any(keys[i] in q.gold for i in reply.pages),
                "pages": [list(k) for k in keys], "answer": reply.answer, "raw": raw,
            }
            with out.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
        print(f"{n}/{len(questions)}", flush=True)
    return summarise(out)


def summarise(out: Path = Path("results/answers.jsonl")) -> dict:
    records = [json.loads(line) for line in out.read_text().splitlines()]

    def rate(rows):
        return {"n": len(rows), "correct": sum(r["correct"] for r in rows),
                "not_found": sum(r["not_found"] for r in rows)}

    by = {s: [r for r in records if r["setting"] == s] for s in SETTINGS}
    retrieved = by["retrieved"]
    checked = [r for r in retrieved if r["inputs"] and not r["not_found"]]
    return {
        "settings": {s: rate(rows) for s, rows in by.items()},
        "retrieved_when_all_evidence_found": rate([r for r in retrieved if r["evidence_retrieved"]]),
        "retrieved_when_evidence_missed": rate([r for r in retrieved if not r["evidence_retrieved"]]),
        "input_check": {
            "all_inputs_on_pages": rate([r for r in checked if not r["unsupported_inputs"]]),
            "some_input_not_on_pages": rate([r for r in checked if r["unsupported_inputs"]]),
        },
    }


def ask_one(question: str) -> None:
    pages = {(p.doc, p.page): p for p in extract_pages()}
    given = [pages[k] for k in Retriever(list(pages.values())).search(question, **BEST)[:TOP_PAGES]]
    reply = answer.parse_reply(answer.LocalModel().complete(answer.SYSTEM, answer.prompt(question, given)),
                               len(given))
    print(reply.answer)
    for i in reply.pages:
        print(f"  cited: {given[i].doc}, PDF page {given[i].page + 1}")
    for x in answer.unsupported_inputs(reply, given):
        print(f"  warning: the figure {x} is not on any page the model was given")
