import hashlib
import math

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from imaging_rag.answer import check_citations
from imaging_rag.api import app, get_index, get_llm
from imaging_rag.index import HybridIndex, reciprocal_rank_fusion, tokenize
from imaging_rag.ingest import Chunk, chunk_file, split_text


def words(text):
    return len(text.split())


class HashEmbedder:
    """Deterministic bag-of-words vectors, so tests download nothing."""

    def embed(self, texts):
        out = []
        for text in texts:
            v = [0.01] * 64
            for t in tokenize(text):
                v[int(hashlib.md5(t.encode()).hexdigest(), 16) % 64] += 1
            norm = math.sqrt(sum(x * x for x in v))
            out.append([x / norm for x in v])
        return out

    count_tokens = staticmethod(words)


class PreferLonger:
    def score(self, query, texts):
        return [float(len(t)) for t in texts]


@pytest.fixture
def index(tmp_path):
    return HybridIndex(HashEmbedder(), path=str(tmp_path / "index"))


@pytest.fixture
def client(index):
    llm = FakeListChatModel(responses=["Window width sets contrast [1]. Invented [9]."])
    app.dependency_overrides = {get_index: lambda: index, get_llm: lambda: llm}
    yield TestClient(app)
    app.dependency_overrides = {}


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} here." for i in range(20))
    chunks = split_text(text, size=12, overlap=4, count=words)
    assert all(words(c) <= 12 for c in chunks)
    for a, b in zip(chunks, chunks[1:], strict=False):
        last_sentence = a.split(". ")[-1]
        assert b.startswith(last_sentence)
    assert all(any(f"number {i} " in c for c in chunks) for i in range(20))


def test_long_sentence_is_split_without_losing_words():
    text = " ".join(str(i) for i in range(50))
    chunks = split_text(text, size=10, overlap=0, count=words)
    assert " ".join(chunks) == text
    assert max(map(words, chunks)) <= 10


def test_empty_and_unsupported_files_are_rejected(tmp_path):
    empty = tmp_path / "a.txt"
    empty.write_text("  ")
    with pytest.raises(ValueError, match="No extractable text"):
        chunk_file(empty, 10, 2, words)
    with pytest.raises(ValueError, match="Unsupported"):
        chunk_file(tmp_path / "a.exe", 10, 2, words)


def test_fusion_rewards_agreement():
    assert reciprocal_rank_fusion([["a", "b", "c"], ["d", "b", "e"]])[0] == "b"


def test_search_modes_and_reranking(index):
    index.add(
        [
            Chunk("1", "Window width controls contrast", "a.txt", 1),
            Chunk("2", "Window width and window centre are both set in Hounsfield units", "b", 1),
            Chunk("3", "Vessel segmentation finds arteries", "c.txt", 1),
        ]
    )
    for mode in ("dense", "bm25", "hybrid"):
        assert index.search("window width contrast", mode=mode)[0].chunk.id == "1"
    index.reranker = PreferLonger()
    assert index.search("window width contrast", mode="rerank")[0].chunk.id == "2"


def test_readding_a_source_replaces_it(index):
    index.add([Chunk("1", "old text", "a.txt", 1), Chunk("2", "more old", "a.txt", 1)])
    index.add([Chunk("3", "new text", "a.txt", 1)])
    assert index.sources() == {"a.txt": 1}


def test_index_survives_restart(tmp_path):
    path = str(tmp_path / "idx")
    HybridIndex(HashEmbedder(), path=path).add([Chunk("1", "hello world", "a", 1)])
    assert HybridIndex(HashEmbedder(), path=path).search("hello")[0].chunk.source == "a"


def test_invented_citations_are_removed():
    a = check_citations("True [1][2]. False [7].", available=2)
    assert (a.text, a.cited, a.invalid) == ("True [1][2]. False .", [1, 2], [7])


def test_upload_search_and_chat(client):
    r = client.post(
        "/documents", files={"file": ("../../notes.txt", b"Window width sets contrast.")}
    )
    assert r.status_code == 201
    assert r.json() == {"source": "notes.txt", "chunks": 1}
    assert client.post("/search", json={"question": "window width"}).json()[0]["page"] == 1
    body = client.post("/chat", json={"question": "What does width do?"}).json()
    assert "[9]" not in body["answer"]
    assert body["invalid_citations"] == [9]
    assert body["passages"][0]["cited"] is True


def test_bad_uploads(client):
    assert client.post("/documents", files={"file": ("x.exe", b"MZ")}).status_code == 415
    assert client.post("/documents", files={"file": ("x.pdf", b"junk")}).status_code == 422


def test_chat_with_empty_index(client):
    assert "No documents" in client.post("/chat", json={"question": "Anything?"}).json()["answer"]
