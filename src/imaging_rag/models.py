"""Local embedding and reranking models. Both run on CPU and need no API key."""

from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...
    def count_tokens(self, text: str) -> int: ...


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class LocalEmbedder:
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(name)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self.model.encode(list(texts), normalize_embeddings=True, batch_size=32).tolist()

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer.tokenize(text))


class LocalReranker:
    def __init__(self, name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(name)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t) for t in texts])]
