"""Domain models for SEC filing chunks, search filters, retrieval results, and RAG responses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """Single indexed passage from an SEC filing with structured provenance metadata."""

    text: str
    company: str
    filing: str
    quarter: str
    filing_date: str
    page: int
    ticker: str = ""
    section: str = "General"
    chunk_id: str = ""
    faiss_id: int = -1
    word_count: int = 0
    char_count: int = 0
    source_file: str = ""

    def __post_init__(self) -> None:
        if self.word_count == 0 and self.text:
            self.word_count = len(self.text.split())
        if self.char_count == 0 and self.text:
            self.char_count = len(self.text)

    def citation_label(self) -> str:
        prefix = self.ticker or self.company
        period = f" {self.quarter}" if self.quarter else ""
        return f"{prefix} {self.filing}{period} ({self.filing_date}) | {self.section} | p.{self.page}"

    def contextual_text(self) -> str:
        """Prepend structured issuer/filing/section header to resolve first-person SEC prose."""
        header = f"{self.company} ({self.ticker}) | {self.filing} {self.quarter} | {self.section}"
        return f"{header}: {self.text}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "faiss_id": self.faiss_id,
            "ticker": self.ticker,
            "company": self.company,
            "filing": self.filing,
            "quarter": self.quarter,
            "filing_date": self.filing_date,
            "section": self.section,
            "page": self.page,
            "word_count": self.word_count,
            "char_count": self.char_count,
            "source_file": self.source_file,
            "text": self.text,
        }


@dataclass
class SearchFilter:
    """Optional structured metadata filter pushed down to SQLite."""

    ticker: str | None = None
    company: str | None = None
    filing: str | None = None
    quarter: str | None = None
    section: str | None = None

    def normalized(self) -> SearchFilter:
        return SearchFilter(
            ticker=self.ticker.strip().upper() if self.ticker else None,
            company=self.company.strip() if self.company else None,
            filing=self.filing.strip().upper() if self.filing else None,
            quarter=self.quarter.strip().upper() if self.quarter else None,
            section=self.section.strip() if self.section else None,
        )

    def is_empty(self) -> bool:
        return not any(
            [self.ticker, self.company, self.filing, self.quarter, self.section]
        )

    def cache_key_tuple(self) -> tuple[str | None, ...]:
        norm = self.normalized()
        return (norm.ticker, norm.company, norm.filing, norm.quarter, norm.section)


@dataclass
class SearchResult:
    """Single retrieved passage with score breakdown."""

    chunk: Chunk
    score: float
    rank: int
    retrieval_source: str = "hybrid"
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": round(float(self.score), 6),
            "retrieval_source": self.retrieval_source,
            "dense_score": round(float(self.dense_score), 6)
            if self.dense_score is not None
            else None,
            "bm25_score": round(float(self.bm25_score), 6)
            if self.bm25_score is not None
            else None,
            "rerank_score": round(float(self.rerank_score), 6)
            if self.rerank_score is not None
            else None,
            "citation": self.chunk.citation_label(),
            "chunk": self.chunk.to_dict(),
        }


@dataclass
class SearchResponse:
    """Full search result payload with per-stage timing breakdown."""

    query: str
    mode: str
    index_type: str
    results: list[SearchResult]
    timings_ms: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False
    total_candidates: int = 0


@dataclass
class Citation:
    """Structured citation pointing back to a specific SEC filing chunk."""

    citation_id: int
    chunk_id: str
    label: str
    ticker: str
    filing: str
    filing_date: str
    section: str
    page: int
    score: float
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_id": self.citation_id,
            "chunk_id": self.chunk_id,
            "label": self.label,
            "ticker": self.ticker,
            "filing": self.filing,
            "filing_date": self.filing_date,
            "section": self.section,
            "page": self.page,
            "score": round(float(self.score), 6),
            "excerpt": self.excerpt,
        }


@dataclass
class RAGResponse:
    """End-to-end grounded answer with citations and stage timings."""

    query: str
    answer: str
    citations: list[Citation]
    mode: str
    index_type: str
    generator: str
    grounded_ratio: float
    timings_ms: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False
