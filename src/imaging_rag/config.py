from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # "provider:model", as understood by langchain.chat_models.init_chat_model
    llm: str = "anthropic:claude-sonnet-5-6"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    index_dir: str = "data/index"
    # MiniLM silently truncates input at 256 tokens, so bigger chunks would lose their tail.
    chunk_tokens: int = 220
    chunk_overlap: int = 40

    candidates: int = 30  # taken from each retriever before fusion
    rerank_top: int = 20  # fused results passed to the cross-encoder
    top_k: int = 5  # passages shown to the LLM
    max_upload_mb: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()
