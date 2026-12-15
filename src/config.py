"""Central configuration for FinRAG ingestion, indexing, retrieval, and API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Runtime settings with environment-variable overrides."""

    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("FINRAG_DATA_DIR", PROJECT_ROOT / "data"))
    )
    raw_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("FINRAG_RAW_DIR", PROJECT_ROOT / "data" / "raw")
        )
    )
    processed_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("FINRAG_PROCESSED_DIR", PROJECT_ROOT / "data" / "processed")
        )
    )
    index_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("FINRAG_INDEX_DIR", PROJECT_ROOT / "data" / "index")
        )
    )
    benchmarks_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("FINRAG_BENCHMARKS_DIR", PROJECT_ROOT / "benchmarks")
        )
    )

    # Models
    embedding_model: str = field(
        default_factory=lambda: os.getenv("FINRAG_EMBED_MODEL", "all-MiniLM-L6-v2")
    )
    reranker_model: str = field(
        default_factory=lambda: os.getenv(
            "FINRAG_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
    )
    embedding_batch_size: int = field(
        default_factory=lambda: int(os.getenv("FINRAG_EMBED_BATCH_SIZE", "128"))
    )

    # Chunking
    chunk_size: int = field(
        default_factory=lambda: int(os.getenv("FINRAG_CHUNK_SIZE", "220"))
    )
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("FINRAG_CHUNK_OVERLAP", "45"))
    )
    min_chunk_words: int = field(
        default_factory=lambda: int(os.getenv("FINRAG_MIN_CHUNK_WORDS", "25"))
    )

    # FAISS HNSW parameters
    hnsw_m: int = field(default_factory=lambda: int(os.getenv("FINRAG_HNSW_M", "32")))
    hnsw_ef_construction: int = field(
        default_factory=lambda: int(os.getenv("FINRAG_HNSW_EF_CONSTRUCTION", "200"))
    )
    hnsw_ef_search: int = field(
        default_factory=lambda: int(os.getenv("FINRAG_HNSW_EF_SEARCH", "64"))
    )

    # Retrieval & caching
    rrf_k: int = field(default_factory=lambda: int(os.getenv("FINRAG_RRF_K", "60")))
    cache_max_size: int = field(
        default_factory=lambda: int(os.getenv("FINRAG_CACHE_SIZE", "512"))
    )
    cache_ttl_seconds: int = field(
        default_factory=lambda: int(os.getenv("FINRAG_CACHE_TTL", "3600"))
    )

    # SEC EDGAR client
    sec_user_agent: str = field(
        default_factory=lambda: os.getenv(
            "FINRAG_SEC_USER_AGENT", "FinRAGResearch/1.0 (salmanmalvasi3@gmail.com)"
        )
    )
    sec_rate_limit_delay: float = field(
        default_factory=lambda: float(os.getenv("FINRAG_SEC_DELAY", "0.25"))
    )

    # Optional external LLM (OpenAI-compatible endpoint; falls back to extractive grounded generator)
    llm_api_key: str = field(default_factory=lambda: os.getenv("FINRAG_LLM_API_KEY", ""))
    llm_base_url: str = field(
        default_factory=lambda: os.getenv(
            "FINRAG_LLM_BASE_URL", "https://api.openai.com/v1"
        )
    )
    llm_model: str = field(
        default_factory=lambda: os.getenv("FINRAG_LLM_MODEL", "gpt-4o-mini")
    )

    @property
    def db_path(self) -> Path:
        return self.index_dir / "chunks.db"

    @property
    def faiss_flat_path(self) -> Path:
        return self.index_dir / "faiss_flat.index"

    @property
    def faiss_hnsw_path(self) -> Path:
        return self.index_dir / "faiss_hnsw.index"

    @property
    def embeddings_path(self) -> Path:
        return self.index_dir / "embeddings.npy"

    @property
    def stats_path(self) -> Path:
        return self.index_dir / "index_stats.json"


settings = Settings()
