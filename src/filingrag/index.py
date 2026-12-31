"""Chunking, BM25, dense retrieval, rank fusion and cross-encoder reranking. Results are ranked pages."""

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import Page
from .route import candidates, parse

EMBEDDER = "BAAI/bge-small-en-v1.5"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
EMBEDDINGS = Path("data/embeddings.npy")


@dataclass(frozen=True)
class Chunk:
    doc: str
    page: int
    text: str


def chunk_pages(pages: list[Page], size: int = 180, overlap: int = 40) -> list[Chunk]:
    """Word windows inside a page. Each starts with company and year, which a table page often omits."""
    chunks = []
    for p in pages:
        words = p.text.split()
        company, year, quarter = parse(p.doc)
        head = f"{company} {year}{quarter or ''} filing. "
        for start in range(0, max(len(words) - overlap, 1), size - overlap):
            if words:
                chunks.append(Chunk(p.doc, p.page, head + " ".join(words[start:start + size])))
    return chunks


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower().replace(",", ""))


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        counts = [Counter(tokenize(t)) for t in texts]
        self.length = np.array([sum(c.values()) for c in counts], dtype=np.float32)
        self.mean_length = float(self.length.mean())
        postings = defaultdict(lambda: ([], []))
        for i, c in enumerate(counts):
            for term, n in c.items():
                postings[term][0].append(i)
                postings[term][1].append(n)
        self.postings = {t: (np.array(i), np.array(n, dtype=np.float32)) for t, (i, n) in postings.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.length), dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.length / self.mean_length)
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            ids, tf = self.postings[term]
            idf = math.log(1 + (len(self.length) - len(ids) + 0.5) / (len(ids) + 0.5))
            out[ids] += idf * tf * (self.k1 + 1) / (tf + norm[ids])
        return out


def fuse(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion."""
    score = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            score[item] += 1 / (k + rank + 1)
    return sorted(score, key=score.get, reverse=True)


class Retriever:
    def __init__(self, pages: list[Page], use_models: bool = True):
        self.chunks = chunk_pages(pages)
        self.docs = sorted({c.doc for c in self.chunks})
        self.bm25 = BM25([c.text for c in self.chunks])
        self.vectors = self.embedder = self.reranker = None
        if use_models:
            from sentence_transformers import CrossEncoder, SentenceTransformer

            self.embedder = SentenceTransformer(EMBEDDER)
            self.reranker = CrossEncoder(RERANKER)
            if EMBEDDINGS.exists() and len(cached := np.load(EMBEDDINGS)) == len(self.chunks):
                self.vectors = cached
            else:
                self.vectors = self.embedder.encode(
                    [c.text for c in self.chunks], batch_size=32, normalize_embeddings=True,
                    show_progress_bar=True)
                np.save(EMBEDDINGS, self.vectors)

    def search(self, question: str, method: str = "hybrid", route: bool = True, rerank: bool = False,
               pool: int = 50) -> list[tuple[str, int]]:
        """Pages, best first."""
        allowed = set(candidates(question, self.docs)) if route else set(self.docs)
        ids = np.array([i for i, c in enumerate(self.chunks) if c.doc in allowed])
        rankings = []
        if method in ("bm25", "hybrid"):
            s = self.bm25.scores(question)[ids]
            rankings.append(ids[np.argsort(-s, kind="stable")[:pool]].tolist())
        if method in ("dense", "hybrid"):
            query = self.embedder.encode(
                "Represent this sentence for searching relevant passages: " + question,
                normalize_embeddings=True)
            rankings.append(ids[np.argsort(-(self.vectors[ids] @ query), kind="stable")[:pool]].tolist())
        ranked = fuse(rankings) if len(rankings) > 1 else rankings[0]
        if rerank:
            top = ranked[:pool]
            scores = self.reranker.predict([(question, self.chunks[i].text) for i in top])
            ranked = [top[i] for i in np.argsort(-scores, kind="stable")]
        return list(dict.fromkeys((self.chunks[i].doc, self.chunks[i].page) for i in ranked))
