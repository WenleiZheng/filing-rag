"""Retrieval quality against the human-labelled evidence pages. No language model involved."""

import json
from pathlib import Path

import numpy as np

from .data import extract_pages, load_questions, split
from .index import Retriever
from .route import candidates

CONFIGS = {
    "bm25": dict(method="bm25", route=False),
    "dense": dict(method="dense", route=False),
    "hybrid": dict(method="hybrid", route=False),
    "bm25 + routing": dict(method="bm25", route=True),
    "dense + routing": dict(method="dense", route=True),
    "hybrid + routing": dict(method="hybrid", route=True),
    "hybrid + routing + rerank": dict(method="hybrid", route=True, rerank=True),
    "dense + routing + rerank": dict(method="dense", route=True, rerank=True),
}
KS = (1, 3, 5, 10)


def score(ranked: list, gold: frozenset) -> dict:
    """recall@k is the share of a question's evidence pages found in the top k pages."""
    out = {f"recall@{k}": len(gold & set(ranked[:k])) / len(gold) for k in KS}
    first = next((i for i, page in enumerate(ranked[:10]) if page in gold), None)
    out["mrr@10"] = 0.0 if first is None else 1 / (first + 1)
    return out


def interval(a: list[float], b: list[float], groups: list[str], draws: int = 2000) -> tuple[float, float]:
    """95% interval of mean(a - b), resampling companies because questions about one company are related."""
    rng = np.random.default_rng(0)
    diff = np.array(a) - np.array(b)
    names = sorted(set(groups))
    members = [np.flatnonzero([g == n for g in groups]) for n in names]
    means = [diff[np.concatenate([members[i] for i in rng.integers(len(names), size=len(names))])].mean()
             for _ in range(draws)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run(out: Path = Path("results/retrieval.json")) -> dict:
    dev, test = split(load_questions())
    retriever = Retriever(extract_pages())
    report = {"chunks": len(retriever.chunks), "filings": len(retriever.docs),
              "dev_questions": len(dev), "test_questions": len(test), "routing": {}, "splits": {}}
    for name, questions in (("dev", dev), ("test", test)):
        rows = {}
        for config, kwargs in CONFIGS.items():
            rows[config] = [score(retriever.search(q.text, **kwargs), q.gold) for q in questions]
        report["splits"][name] = {
            config: {m: round(float(np.mean([r[m] for r in per_q])), 3) for m in per_q[0]}
            for config, per_q in rows.items()}
        chosen = [candidates(q.text, retriever.docs) for q in questions]
        report["routing"][name] = {
            "keeps_an_evidence_filing": round(float(np.mean(
                [any(doc in c for doc, _ in q.gold) for q, c in zip(questions, chosen, strict=True)])), 3),
            "median_filings_searched": float(np.median([len(c) for c in chosen]))}
        if name == "test":
            companies = [q.company for q in questions]
            at5 = {c: [r["recall@5"] for r in per_q] for c, per_q in rows.items()}
            report["test_recall@5_differences"] = {
                f"{a} minus {b}": [round(x, 3) for x in interval(at5[a], at5[b], companies)]
                for a, b in (("hybrid + routing", "hybrid"), ("hybrid + routing", "bm25 + routing"),
                             ("hybrid + routing + rerank", "hybrid + routing"),
                             ("dense + routing", "hybrid + routing"),
                             ("dense + routing + rerank", "dense + routing"))}
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report
