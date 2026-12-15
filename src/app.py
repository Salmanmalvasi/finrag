"""Production FastAPI backend for FinRAG hybrid SEC filing retrieval & grounded Q&A."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from functools import partial
from typing import Any, Literal

import anyio
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.config import Settings, settings
from src.generator import OpenAICompatibleGenerator
from src.models import SearchFilter
from src.retriever import HybridRetriever

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Request / Response Schemas (Pydantic v2)
# ---------------------------------------------------------------------------


class FilterPayload(BaseModel):
    ticker: str | None = Field(default=None, examples=["AAPL"])
    company: str | None = Field(default=None, examples=["Apple"])
    filing: str | None = Field(default=None, examples=["10-K"])
    quarter: str | None = Field(default=None, examples=["FY2025"])
    section: str | None = Field(default=None, examples=["Item 1A"])


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["bm25", "dense", "hybrid", "hybrid_rerank"] = "hybrid"
    index_type: Literal["flat", "hnsw"] = "hnsw"
    filters: FilterPayload | None = None
    use_cache: bool = True


class QueryRequest(SearchRequest):
    pass


class ChunkOut(BaseModel):
    chunk_id: str
    faiss_id: int
    ticker: str
    company: str
    filing: str
    quarter: str
    filing_date: str
    section: str
    page: int
    word_count: int
    char_count: int
    source_file: str
    text: str


class SearchResultOut(BaseModel):
    rank: int
    score: float
    retrieval_source: str
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None
    citation: str
    chunk: ChunkOut


class SearchAPIResponse(BaseModel):
    request_id: str
    query: str
    mode: str
    index_type: str
    cache_hit: bool
    total_candidates: int
    timings_ms: dict[str, float]
    results: list[SearchResultOut]


class CitationOut(BaseModel):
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


class QueryAPIResponse(BaseModel):
    request_id: str
    query: str
    answer: str
    mode: str
    index_type: str
    generator: str
    grounded_ratio: float
    cache_hit: bool
    timings_ms: dict[str, float]
    citations: list[CitationOut]


# ---------------------------------------------------------------------------
# Lightweight Thread-Safe Endpoint Metrics & Pure ASGI Telemetry Middleware
# ---------------------------------------------------------------------------


class EndpointMetrics:
    """Tracks bounded rolling latency windows (p50/p95/mean) per route."""

    def __init__(self, window_size: int = 1000) -> None:
        self._lock = threading.Lock()
        self._latencies: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=window_size)
        )
        self._counts: dict[str, int] = defaultdict(int)

    def record(self, route: str, latency_ms: float) -> None:
        with self._lock:
            self._counts[route] += 1
            self._latencies[route].append(latency_ms)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            out: dict[str, Any] = {}
            for route, count in self._counts.items():
                vals = list(self._latencies[route])
                arr = np.array(vals, dtype="float64") if vals else np.array([0.0])
                out[route] = {
                    "requests": count,
                    "mean_ms": round(float(np.mean(arr)), 3),
                    "p50_ms": round(float(np.percentile(arr, 50)), 3),
                    "p95_ms": round(float(np.percentile(arr, 95)), 3),
                }
            return out


class RequestTelemetryMiddleware:
    """Zero-overhead pure ASGI middleware for X-Request-ID and latency headers."""

    def __init__(self, app: Any, metrics: EndpointMetrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        req_id: str | None = None
        for k, v in scope.get("headers", ()):
            if k == b"x-request-id":
                req_id = v.decode("latin-1")
                break
        if not req_id:
            req_id = uuid.uuid4().hex[:12]

        scope.setdefault("state", {})["request_id"] = req_id
        path = scope.get("path", "")
        t0 = time.perf_counter()

        async def send_wrapper(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                headers = list(message.get("headers", ()))
                headers.append((b"x-request-id", req_id.encode("latin-1")))
                headers.append((b"x-process-time-ms", f"{elapsed_ms:.3f}".encode("latin-1")))
                message["headers"] = headers
                self.metrics.record(path, elapsed_ms)
            await send(message)

        await self.app(scope, receive, send_wrapper)


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_app(
    cfg: Settings = settings,
    *,
    retriever: HybridRetriever | None = None,
    preload_reranker: bool = False,
) -> FastAPI:
    """Create configured FastAPI app with lifespan resource initialization."""
    metrics = EndpointMetrics()
    state: dict[str, Any] = {
        "retriever": retriever,
        "generator": OpenAICompatibleGenerator(cfg=cfg),
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["retriever"] is None:
            state["retriever"] = HybridRetriever(
                cfg=cfg, preload_reranker=preload_reranker
            )
        if state["generator"] is None:
            state["generator"] = OpenAICompatibleGenerator(cfg=cfg)
        yield
        if retriever is None and state["retriever"] is not None:
            state["retriever"].close()

    app = FastAPI(
        title="FinRAG SEC Filing Search & RAG Backend",
        description=(
            "Low-latency hybrid retrieval (FAISS Flat/HNSW + SQLite FTS5 BM25 + RRF + "
            "Cross-Encoder reranking) and citation-grounded Q&A over SEC 10-K/10-Q filings."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(RequestTelemetryMiddleware, metrics=metrics)

    def _get_retriever() -> HybridRetriever:
        ret = state.get("retriever")
        if ret is None:
            raise HTTPException(status_code=503, detail="Retriever is not initialized")
        return ret

    def _to_filter(payload: FilterPayload | None) -> SearchFilter | None:
        if payload is None:
            return None
        sf = SearchFilter(
            ticker=payload.ticker,
            company=payload.company,
            filing=payload.filing,
            quarter=payload.quarter,
            section=payload.section,
        )
        return None if sf.is_empty() else sf

    @app.get("/health")
    def health() -> dict[str, Any]:
        ret = _get_retriever()
        filings = ret.store.list_filings_summary()
        return {
            "status": "ok",
            "total_chunks": ret.flat_index.ntotal,
            "filings_indexed": len(filings),
            "companies_indexed": len({f["ticker"] for f in filings}),
            "embedding_model": ret.embedder.model_name,
            "embedding_dim": ret.embedder.dimension,
            "device": ret.embedder.device,
            "startup_load_ms": ret.startup_load_ms,
            "cache": ret.cache.stats(),
        }

    @app.get("/v1/filings")
    def list_filings() -> dict[str, Any]:
        ret = _get_retriever()
        filings = ret.store.list_filings_summary()
        return {
            "count": len(filings),
            "companies": sorted({f["ticker"] for f in filings}),
            "filings": filings,
        }

    @app.post("/v1/search", response_model=SearchAPIResponse)
    async def search(req: SearchRequest, request: Request) -> JSONResponse:
        ret = _get_retriever()
        sf = _to_filter(req.filters)

        # Event-loop fast path for warm LRU cache hits (no threadpool hop)
        resp = (
            ret.get_cached(
                req.query,
                top_k=req.top_k,
                mode=req.mode,
                index_type=req.index_type,
                search_filter=sf,
            )
            if req.use_cache
            else None
        )
        if resp is None:
            resp = await anyio.to_thread.run_sync(
                partial(
                    ret.search,
                    req.query,
                    top_k=req.top_k,
                    mode=req.mode,
                    index_type=req.index_type,
                    search_filter=sf,
                    use_cache=req.use_cache,
                )
            )

        return JSONResponse(
            content={
                "request_id": getattr(request.state, "request_id", ""),
                "query": resp.query,
                "mode": resp.mode,
                "index_type": resp.index_type,
                "cache_hit": resp.cache_hit,
                "total_candidates": resp.total_candidates,
                "timings_ms": resp.timings_ms,
                "results": [r.to_dict() for r in resp.results],
            }
        )

    @app.post("/v1/query", response_model=QueryAPIResponse)
    async def query_rag(req: QueryRequest, request: Request) -> JSONResponse:
        ret = _get_retriever()
        gen: OpenAICompatibleGenerator = state["generator"]
        sf = _to_filter(req.filters)

        search_resp = (
            ret.get_cached(
                req.query,
                top_k=req.top_k,
                mode=req.mode,
                index_type=req.index_type,
                search_filter=sf,
            )
            if req.use_cache
            else None
        )
        if search_resp is None:
            search_resp = await anyio.to_thread.run_sync(
                partial(
                    ret.search,
                    req.query,
                    top_k=req.top_k,
                    mode=req.mode,
                    index_type=req.index_type,
                    search_filter=sf,
                    use_cache=req.use_cache,
                )
            )

        rag_resp = await anyio.to_thread.run_sync(gen.generate, req.query, search_resp)
        return JSONResponse(
            content={
                "request_id": getattr(request.state, "request_id", ""),
                "query": rag_resp.query,
                "answer": rag_resp.answer,
                "mode": rag_resp.mode,
                "index_type": rag_resp.index_type,
                "generator": rag_resp.generator,
                "grounded_ratio": rag_resp.grounded_ratio,
                "cache_hit": rag_resp.cache_hit,
                "timings_ms": rag_resp.timings_ms,
                "citations": [c.to_dict() for c in rag_resp.citations],
            }
        )

    @app.get("/v1/metrics")
    def get_metrics() -> dict[str, Any]:
        ret = _get_retriever()
        return {
            "routes": metrics.snapshot(),
            "cache": ret.cache.stats(),
            "index": ret.index_stats.get("indexes", {}),
            "corpus": ret.index_stats.get("corpus", {}),
        }

    @app.post("/v1/cache/clear")
    def clear_cache() -> dict[str, str]:
        ret = _get_retriever()
        ret.cache.clear()
        return {"status": "cleared"}

    return app


app = create_app()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    uvicorn.run("src.app:app", host="0.0.0.0", port=8000, reload=False)
