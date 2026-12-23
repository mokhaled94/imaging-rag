"""Hybrid search: dense vectors + BM25, fused by rank, then reranked by a cross-encoder."""

import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import chromadb
from rank_bm25 import BM25Okapi

from .ingest import Chunk
from .models import Embedder, Reranker

Mode = Literal["dense", "bm25", "hybrid", "rerank"]
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> list[str]:
    """Merge rankings by position, so cosine and BM25 scores never need a shared scale."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class HybridIndex:
    def __init__(
        self,
        embedder: Embedder,
        reranker: Reranker | None = None,
        path: str | None = None,
        candidates: int = 30,
        rerank_top: int = 20,
    ):
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.rerank_top = rerank_top
        client = chromadb.PersistentClient(path) if path else chromadb.EphemeralClient()
        self.collection = client.get_or_create_collection(
            "chunks", configuration={"hnsw": {"space": "cosine"}}
        )
        self._lock = threading.RLock()
        self._refresh()

    def _refresh(self) -> None:
        """Rebuild the in-memory BM25 side from Chroma, which is the source of truth."""
        rows = self.collection.get(include=["documents", "metadatas"])
        self.chunks = {
            id_: Chunk(id_, doc, meta["source"], meta["page"])
            for id_, doc, meta in zip(
                rows["ids"], rows["documents"], rows["metadatas"], strict=True
            )
        }
        self._ids = list(self.chunks)
        corpus = [tokenize(c.text) or [""] for c in self.chunks.values()]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def add(self, chunks: Sequence[Chunk]) -> None:
        """Index chunks. Re-adding a source replaces its previous version."""
        if not chunks:
            return
        vectors = self.embedder.embed([c.text for c in chunks])
        with self._lock:
            for source in {c.source for c in chunks}:
                self.collection.delete(where={"source": source})
            for i in range(0, len(chunks), 1000):
                part = chunks[i : i + 1000]
                self.collection.upsert(
                    ids=[c.id for c in part],
                    documents=[c.text for c in part],
                    embeddings=vectors[i : i + 1000],
                    metadatas=[{"source": c.source, "page": c.page} for c in part],
                )
            self._refresh()

    def sources(self) -> dict[str, int]:
        with self._lock:
            counts: dict[str, int] = {}
            for c in self.chunks.values():
                counts[c.source] = counts.get(c.source, 0) + 1
            return dict(sorted(counts.items()))

    def _dense(self, query: str) -> list[str]:
        result = self.collection.query(
            query_embeddings=self.embedder.embed([query]),
            n_results=min(self.candidates, len(self._ids)),
            include=[],
        )
        return result["ids"][0]

    def _sparse(self, query: str) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self._ids[i] for i in order[: self.candidates] if scores[i] > 0]

    def search(self, query: str, k: int = 5, mode: Mode = "rerank") -> list[Hit]:
        with self._lock:
            if not self._ids:
                return []
            if mode == "dense":
                ids = self._dense(query)
            elif mode == "bm25":
                ids = self._sparse(query)
            else:
                ids = reciprocal_rank_fusion([self._dense(query), self._sparse(query)])
            chunks = [self.chunks[i] for i in ids]

        if mode == "rerank" and self.reranker and chunks:
            chunks = chunks[: self.rerank_top]
            scores = self.reranker.score(query, [c.text for c in chunks])
            ranked = sorted(zip(chunks, scores, strict=True), key=lambda p: p[1], reverse=True)
            return [Hit(c, s) for c, s in ranked[:k]]
        return [Hit(c, 1 / rank) for rank, c in enumerate(chunks[:k], 1)]
