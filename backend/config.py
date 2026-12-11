"""Centralized environment and runtime configuration for FinSight AI."""

import os
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys & Models
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_fallback_model: str = "gemini-1.5-flash"
    gemini_embedding_model: str = "models/gemini-embedding-2"

    # Embedding & Retrieval
    embedding_provider: str = "local"  # "local" (BAAI/bge-small-en-v1.5) or "gemini"
    local_embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranker: bool = True
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retrieval_candidates: int = 50
    retrieval_top_k: int = 5
    min_rerank_score: float = 2.2   # Calibrated Cross-Encoder logit floor; below -> low-confidence refusal
    min_rrf_score: float = 0.008    # Fallback floor when reranker is disabled

    # Infrastructure (Step 3)
    database_url: str = ""          # e.g. postgresql+psycopg://postgres:postgres@localhost:5432/finsight
    redis_url: str = ""             # e.g. redis://localhost:6379/0
    backend_url: str = ""           # Optional URL for Streamlit client -> FastAPI backend

    # Caching & Timeouts
    stock_cache_ttl_seconds: int = 600
    embedding_cache_ttl_seconds: int = 604800  # 7 days
    http_timeout_seconds: float = 20.0
    yfinance_max_retries: int = 3

    # Ops & Rate Limiting (Step 4)
    rate_limit_chat: str = "30/minute"
    rate_limit_ingest: str = "10/minute"
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings(
        gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        database_url=os.environ.get("DATABASE_URL", ""),
        redis_url=os.environ.get("REDIS_URL", ""),
        backend_url=os.environ.get("BACKEND_URL", ""),
        embedding_provider=os.environ.get("EMBEDDING_PROVIDER", "local"),
    )
