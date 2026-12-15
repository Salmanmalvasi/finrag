"""Hybrid retrieval engine combining FAISS (Flat/HNSW), SQLite FTS5 BM25, RRF, Cross-Encoder & LRU cache."""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import faiss
import numpy as np
from sentence_transformers import CrossEncoder

if sys.platform == "darwin":
    # Single-threaded FAISS avoids macOS libomp contention with PyTorch MPS/OpenMP
    # and eliminates thread-spawn jitter on single-query HNSW search.
    faiss.omp_set_num_threads(1)

from src.config import Settings, settings
from src.embedder import Embedder
from src.models import Chunk, SearchFilter, SearchResponse, SearchResult
from src.store import ChunkStore

logger = logging.getLogger(__name__)

RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
IndexType = Literal["flat", "hnsw"]


class ThreadSafeLRUCache:
    """Thread-safe bounded LRU + TTL cache with operational hit/miss counters."""

    def __init__(self, max_size: int = 512, ttl_seconds: int = 3600) -> None:
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._data: OrderedDict[tuple[Any, ...], tuple[float, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: tuple[Any, ...], *, count_miss: bool = True) -> Any | None:
        now = time.monotonic()
        with self._lock:
            item = self._data.get(key)
            if item is None:
                if count_miss:
                    self.misses += 1
                return None
            expires_at, value = item
            if now >= expires_at:
                del self._data[key]
                if count_miss:
                    self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return value

    def set(self, key: tuple[Any, ...], value: Any) -> None:
        if self.max_size <= 0:
            return
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = (expires_at, value)
            while len(self._data) > self.max_size:
                self._data.popitem(last=False)
                self.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.hits = 0
            self.misses = 0
            self.evictions = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            hit_rate = (self.hits / total * 100.0) if total > 0 else 0.0
            return {
                "size": len(self._data),
                "max_size": self.max_size,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "hit_rate_pct": round(hit_rate, 2),
            }


class HybridRetriever:
    """
    Multi-stage SEC filing retriever:
      - Lexical BM25 via SQLite FTS5 with relational metadata pushdown
      - Dense vector search via FAISS IndexFlatIP (exact) or IndexHNSWFlat (ANN)
        with native IDSelectorBatch metadata filtering
      - Reciprocal Rank Fusion (RRF) combining dense + BM25 rankings
      - Optional Cross-Encoder reranking on top hybrid candidates
      - Bounded LRU+TTL query cache
    """

    def __init__(
        self,
        cfg: Settings = settings,
        *,
        embedder: Embedder | None = None,
        preload_reranker: bool = False,
        device: str | None = None,
    ) -> None:
        self.cfg = cfg
        if not cfg.db_path.exists():
            raise FileNotFoundError(
                f"Chunk database not found at {cfg.db_path}. Run `python -m src.build_index` first."
            )

        load_t0 = time.perf_counter()
        self.store = ChunkStore(cfg.db_path, read_only=True)
        self.flat_index = faiss.read_index(str(cfg.faiss_flat_path))
        self.hnsw_index = faiss.read_index(str(cfg.faiss_hnsw_path))
        self.hnsw_index.hnsw.efSearch = cfg.hnsw_ef_search

        self.embedder = embedder or Embedder(
            model_name=cfg.embedding_model,
            device=device,
        )
        self._embed_lock = threading.Lock()
        self._reranker: CrossEncoder | None = None
        self._reranker_lock = threading.Lock()
        self._io_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="finrag-ret")
        if preload_reranker:
            self._get_reranker()

        self.cache = ThreadSafeLRUCache(
            max_size=cfg.cache_max_size,
            ttl_seconds=cfg.cache_ttl_seconds,
        )
        self.index_stats: dict[str, Any] = {}
        if cfg.stats_path.exists():
            self.index_stats = json.loads(cfg.stats_path.read_text(encoding="utf-8"))

        self._warmup(include_reranker=preload_reranker)
        self.startup_load_ms = round((time.perf_counter() - load_t0) * 1000.0, 2)
        logger.info(
            "HybridRetriever loaded %d chunks (Flat + HNSW + SQLite FTS5) in %.1f ms",
            self.flat_index.ntotal,
            self.startup_load_ms,
        )

    def _warmup(self, include_reranker: bool = False) -> None:
        """Warm PyTorch MPS/CPU kernels, FAISS HNSW graph, and SQLite mmap pages at startup."""
        try:
            q_vec = self.embedder.embed_query("revenue operating income risk factors")
            if self.hnsw_index.ntotal > 0:
                self.hnsw_index.search(q_vec, 1)
            self.store.search_bm25("revenue", top_k=1)
            if include_reranker and self._reranker is not None:
                self._reranker.predict(
                    [("revenue growth", "Quarterly revenue grew year over year.")],
                    show_progress_bar=False,
                )
        except Exception as exc:
            logger.debug("Warmup skipped: %s", exc)

    def _get_reranker(self) -> CrossEncoder:
        if self._reranker is None:
            with self._reranker_lock:
                if self._reranker is None:
                    logger.info(
                        "Loading cross-encoder reranker: %s (device=%s)",
                        self.cfg.reranker_model,
                        self.embedder.device,
                    )
                    self._reranker = CrossEncoder(
                        self.cfg.reranker_model,
                        device=self.embedder.device,
                    )
        return self._reranker

    def close(self) -> None:
        self._io_pool.shutdown(wait=False)
        self.store.close()

    def _dense_search_raw(
        self,
        query_vec: np.ndarray,
        top_k: int,
        index_type: IndexType = "hnsw",
        search_filter: SearchFilter | None = None,
    ) -> list[tuple[int, float]]:
        """Execute FAISS search with native IDSelectorBatch pushdown when filtered."""
        index = self.hnsw_index if index_type == "hnsw" else self.flat_index
        k = min(max(1, top_k), index.ntotal)

        if search_filter and not search_filter.is_empty():
            allowed_ids = self.store.get_filtered_faiss_ids(search_filter)
            if len(allowed_ids) == 0:
                return []
            k = min(k, len(allowed_ids))
            selector = faiss.IDSelectorBatch(allowed_ids)
            if index_type == "hnsw":
                params = faiss.SearchParametersHNSW(
                    sel=selector,
                    efSearch=max(self.cfg.hnsw_ef_search, k * 2),
                )
            else:
                params = faiss.SearchParameters(sel=selector)
            scores, ids = index.search(query_vec, k, params=params)
        else:
            scores, ids = index.search(query_vec, k)

        hits: list[tuple[int, float]] = []
        for fid, score in zip(ids[0].tolist(), scores[0].tolist()):
            if fid >= 0:
                hits.append((int(fid), float(score)))
        return hits

    def _make_cache_key(
        self,
        clean_query: str,
        *,
        top_k: int,
        mode: RetrievalMode,
        index_type: IndexType,
        norm_filter: SearchFilter | None,
        candidate_k: int,
        rerank_k: int,
        rrf_k: int | None,
    ) -> tuple[Any, ...]:
        return (
            clean_query.lower(),
            top_k,
            mode,
            index_type,
            norm_filter.cache_key_tuple() if norm_filter else None,
            candidate_k,
            rerank_k,
            rrf_k or self.cfg.rrf_k,
        )

    def get_cached(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        index_type: IndexType = "hnsw",
        search_filter: SearchFilter | None = None,
        candidate_k: int = 30,
        rerank_k: int = 15,
        rrf_k: int | None = None,
    ) -> SearchResponse | None:
        """Non-blocking O(1) cache lookup for async event-loop fast path."""
        t_start = time.perf_counter()
        clean_query = query.strip()
        if not clean_query:
            return None
        norm_filter = search_filter.normalized() if search_filter else None
        cache_key = self._make_cache_key(
            clean_query,
            top_k=top_k,
            mode=mode,
            index_type=index_type,
            norm_filter=norm_filter,
            candidate_k=candidate_k,
            rerank_k=rerank_k,
            rrf_k=rrf_k,
        )
        cached: SearchResponse | None = self.cache.get(cache_key, count_miss=False)
        if cached is None:
            return None
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return SearchResponse(
            query=clean_query,
            mode=cached.mode,
            index_type=cached.index_type,
            results=cached.results,
            timings_ms={"total_ms": round(elapsed_ms, 3), "cache_ms": round(elapsed_ms, 3)},
            cache_hit=True,
            total_candidates=cached.total_candidates,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        index_type: IndexType = "hnsw",
        search_filter: SearchFilter | None = None,
        candidate_k: int = 30,
        rerank_k: int = 15,
        rrf_k: int | None = None,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
        use_cache: bool = True,
    ) -> SearchResponse:
        """Execute retrieval in bm25, dense, hybrid (RRF), or hybrid_rerank mode."""
        t_start = time.perf_counter()
        clean_query = query.strip()
        if not clean_query:
            return SearchResponse(
                query=query,
                mode=mode,
                index_type=index_type,
                results=[],
                timings_ms={"total_ms": 0.0},
            )

        norm_filter = search_filter.normalized() if search_filter else None
        cache_key = self._make_cache_key(
            clean_query,
            top_k=top_k,
            mode=mode,
            index_type=index_type,
            norm_filter=norm_filter,
            candidate_k=candidate_k,
            rerank_k=rerank_k,
            rrf_k=rrf_k,
        )

        if use_cache:
            cached: SearchResponse | None = self.cache.get(cache_key)
            if cached is not None:
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                return SearchResponse(
                    query=clean_query,
                    mode=cached.mode,
                    index_type=cached.index_type,
                    results=cached.results,
                    timings_ms={"total_ms": round(elapsed_ms, 3), "cache_ms": round(elapsed_ms, 3)},
                    cache_hit=True,
                    total_candidates=cached.total_candidates,
                )

        timings: dict[str, float] = {}
        eff_rrf_k = rrf_k or self.cfg.rrf_k
        fetch_k = max(top_k, candidate_k)

        dense_hits: list[tuple[int, float]] = []
        bm25_hits: list[tuple[Chunk, float]] = []

        # 1 & 2. Execute Dense + BM25 concurrently in hybrid modes (GPU/FAISS || CPU/SQLite FTS5)
        if mode in ("hybrid", "hybrid_rerank"):
            def _run_bm25() -> tuple[list[tuple[Chunk, float]], float]:
                t_b = time.perf_counter()
                res = self.store.search_bm25(
                    clean_query,
                    top_k=fetch_k,
                    search_filter=norm_filter,
                )
                return res, round((time.perf_counter() - t_b) * 1000.0, 3)

            bm25_future = self._io_pool.submit(_run_bm25)

            t0 = time.perf_counter()
            with self._embed_lock:
                q_vec = self.embedder.embed_query(clean_query)
            timings["embed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

            t0 = time.perf_counter()
            dense_hits = self._dense_search_raw(
                q_vec,
                top_k=fetch_k,
                index_type=index_type,
                search_filter=norm_filter,
            )
            timings["dense_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

            bm25_hits, timings["bm25_ms"] = bm25_future.result()

        elif mode == "dense":
            t0 = time.perf_counter()
            with self._embed_lock:
                q_vec = self.embedder.embed_query(clean_query)
            timings["embed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

            t0 = time.perf_counter()
            dense_hits = self._dense_search_raw(
                q_vec,
                top_k=top_k,
                index_type=index_type,
                search_filter=norm_filter,
            )
            timings["dense_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

        elif mode == "bm25":
            t0 = time.perf_counter()
            bm25_hits = self.store.search_bm25(
                clean_query,
                top_k=top_k,
                search_filter=norm_filter,
            )
            timings["bm25_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

        # 3. Combine & hydrate chunks
        results: list[SearchResult] = []
        total_candidates = 0

        if mode == "bm25":
            total_candidates = len(bm25_hits)
            for rank, (chunk, score) in enumerate(bm25_hits[:top_k], start=1):
                results.append(
                    SearchResult(
                        chunk=chunk,
                        score=score,
                        rank=rank,
                        retrieval_source="bm25",
                        bm25_score=score,
                    )
                )

        elif mode == "dense":
            total_candidates = len(dense_hits)
            t0 = time.perf_counter()
            chunk_map = self.store.get_by_faiss_ids([fid for fid, _ in dense_hits[:top_k]])
            timings["hydrate_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            for rank, (fid, score) in enumerate(dense_hits[:top_k], start=1):
                ch = chunk_map.get(fid)
                if ch is not None:
                    results.append(
                        SearchResult(
                            chunk=ch,
                            score=score,
                            rank=rank,
                            retrieval_source=f"dense_{index_type}",
                            dense_score=score,
                        )
                    )

        else:
            # Reciprocal Rank Fusion (RRF)
            t0 = time.perf_counter()
            fused_scores: dict[int, float] = {}
            dense_score_map: dict[int, float] = {}
            bm25_score_map: dict[int, float] = {}
            bm25_chunk_map: dict[int, Chunk] = {}

            for rank, (fid, d_score) in enumerate(dense_hits, start=1):
                dense_score_map[fid] = d_score
                fused_scores[fid] = fused_scores.get(fid, 0.0) + dense_weight / (eff_rrf_k + rank)

            for rank, (chunk, b_score) in enumerate(bm25_hits, start=1):
                fid = chunk.faiss_id
                bm25_score_map[fid] = b_score
                bm25_chunk_map[fid] = chunk
                fused_scores[fid] = fused_scores.get(fid, 0.0) + bm25_weight / (eff_rrf_k + rank)

            sorted_fids = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)
            total_candidates = len(sorted_fids)
            keep_n = max(top_k, rerank_k) if mode == "hybrid_rerank" else top_k
            top_fids = sorted_fids[:keep_n]

            missing_fids = [fid for fid, _ in top_fids if fid not in bm25_chunk_map]
            hydrated = self.store.get_by_faiss_ids(missing_fids) if missing_fids else {}
            chunk_lookup = {**bm25_chunk_map, **hydrated}
            timings["fusion_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

            candidates: list[SearchResult] = []
            for rank, (fid, rrf_score) in enumerate(top_fids, start=1):
                ch = chunk_lookup.get(fid)
                if ch is None:
                    continue
                candidates.append(
                    SearchResult(
                        chunk=ch,
                        score=rrf_score,
                        rank=rank,
                        retrieval_source="hybrid_rrf",
                        dense_score=dense_score_map.get(fid),
                        bm25_score=bm25_score_map.get(fid),
                    )
                )

            if mode == "hybrid_rerank" and candidates:
                t0 = time.perf_counter()
                reranker = self._get_reranker()
                pairs = [(clean_query, c.chunk.contextual_text()) for c in candidates]
                with self._reranker_lock:
                    ce_scores = reranker.predict(pairs, show_progress_bar=False)

                # Rank-fuse RRF + Cross-Encoder to combine neural cross-attention with
                # issuer/lexical stability (prevents general-domain CE entity drift).
                ce_order = sorted(
                    range(len(candidates)),
                    key=lambda idx: float(ce_scores[idx]),
                    reverse=True,
                )
                ce_rank_map = {idx: rk for rk, idx in enumerate(ce_order, start=1)}
                for idx, (cand, ce_score) in enumerate(zip(candidates, ce_scores)):
                    rrf_rank = idx + 1
                    ce_rank = ce_rank_map[idx]
                    fused = 0.75 / (20.0 + rrf_rank) + 0.25 / (20.0 + ce_rank)
                    cand.rerank_score = float(ce_score)
                    cand.score = fused
                    cand.retrieval_source = "hybrid_rerank"
                candidates.sort(key=lambda r: r.score, reverse=True)
                timings["rerank_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

            results = candidates[:top_k]
            for new_rank, item in enumerate(results, start=1):
                item.rank = new_rank

        timings["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
        response = SearchResponse(
            query=clean_query,
            mode=mode,
            index_type=index_type,
            results=results,
            timings_ms=timings,
            cache_hit=False,
            total_candidates=total_candidates,
        )
        if use_cache:
            self.cache.set(cache_key, response)
        return response
