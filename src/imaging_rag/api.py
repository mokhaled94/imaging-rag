import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from .answer import generate
from .config import get_settings
from .index import HybridIndex
from .ingest import SUPPORTED, chunk_file
from .models import LocalEmbedder, LocalReranker

app = FastAPI(title="Imaging RAG", version="0.1.0")


@lru_cache
def get_index() -> HybridIndex:
    s = get_settings()
    return HybridIndex(
        LocalEmbedder(s.embedding_model),
        LocalReranker(s.reranker_model),
        path=s.index_dir,
        candidates=s.candidates,
        rerank_top=s.rerank_top,
    )


@lru_cache
def get_llm() -> BaseChatModel:
    return init_chat_model(get_settings().llm)


Index = Annotated[HybridIndex, Depends(get_index)]


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Passage(BaseModel):
    number: int
    source: str
    page: int
    text: str
    cited: bool = False


class ChatResponse(BaseModel):
    answer: str
    passages: list[Passage]
    invalid_citations: list[int]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/documents")
def documents(index: Index) -> dict[str, int]:
    """Indexed sources and their chunk counts."""
    return index.sources()


@app.post("/documents", status_code=201)
def upload(index: Index, file: UploadFile = File()) -> dict[str, str | int]:
    s = get_settings()
    # The client controls the file name, so keep only its last component.
    name = Path((file.filename or "").replace("\\", "/")).name
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(415, f"Supported types: {', '.join(sorted(SUPPORTED))}")
    limit = s.max_upload_mb * 1024 * 1024
    body = file.file.read(limit + 1)
    if len(body) > limit:
        raise HTTPException(413, f"Files are limited to {s.max_upload_mb} MB")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(body)
        try:
            chunks = chunk_file(
                path, s.chunk_tokens, s.chunk_overlap, index.embedder.count_tokens, source=name
            )
        except Exception as exc:  # pypdf raises many types on malformed input
            detail = str(exc) if isinstance(exc, ValueError) else "Could not read this file"
            raise HTTPException(422, detail) from exc
    index.add(chunks)
    return {"source": name, "chunks": len(chunks)}


@app.post("/search")
def search(body: Question, index: Index) -> list[Passage]:
    """Retrieval only. Works without an LLM key."""
    hits = index.search(body.question, body.top_k or get_settings().top_k)
    return [
        Passage(number=n, source=h.chunk.source, page=h.chunk.page, text=h.chunk.text)
        for n, h in enumerate(hits, 1)
    ]


@app.post("/chat")
def chat(
    body: Question, index: Index, llm: Annotated[BaseChatModel, Depends(get_llm)]
) -> ChatResponse:
    hits = index.search(body.question, body.top_k or get_settings().top_k)
    answer = generate(body.question, hits, llm)
    return ChatResponse(
        answer=answer.text,
        invalid_citations=answer.invalid,
        passages=[
            Passage(
                number=n,
                source=h.chunk.source,
                page=h.chunk.page,
                text=h.chunk.text,
                cited=n in answer.cited,
            )
            for n, h in enumerate(hits, 1)
        ],
    )
