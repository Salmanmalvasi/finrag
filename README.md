# FinRAG — Hybrid Financial Filing Retrieval & Grounded RAG Backend

A low-latency, production-style **Financial Search & Retrieval-Augmented Generation (RAG) backend** engineered for SEC EDGAR 10-K and 10-Q filings. FinRAG combines a rate-limited SEC ingestion/parsing pipeline, a dual-index **FAISS (`IndexFlatIP` / `IndexHNSWFlat`) + SQLite FTS5 BM25** hybrid retrieval engine with native metadata filter pushdown, a thread-safe LRU+TTL cache fast-path, and an instrumented **FastAPI + Uvicorn** HTTP service with verifiable inline citations.

All performance and retrieval quality metrics below are measured directly on **45 real SEC 10-K/10-Q filings across 15 S&P 500 companies** (`154.71 MB` raw HTML/iXBRL, `14,459` indexed passages) and are reproducible via `python -m src.evaluate`.

---

## System Architecture

```text
                       SEC EDGAR API (15 S&P 500 Issuers, 45 10-K/10-Q Filings)
                                                │
                                                ▼
  ┌──────────────────────────────────────────────────────────────────────────────────────────┐
  │ OFFLINE INDEXING PIPELINE  (src/ingest.py -> src/parser.py -> src/chunker.py -> build)   │
  │  • Polite rate-limited EDGAR client with retry/backoff + manifest tracking               │
  │  • Fast lxml iXBRL/HTML parser: strips 90.71% boilerplate, detects SEC Item sections     │
  │  • Sentence-aligned overlapping chunker (220w / 45w overlap) + SHA-256 deduplication     │
  │  • Contextual provenance headers injected before 384d all-MiniLM-L6-v2 MPS embedding     │
  └───────────────────────────────┬───────────────────────────────┬──────────────────────────┘
                                  ▼                               ▼
                    ┌───────────────────────────┐   ┌───────────────────────────────┐
                    │ SQLite + FTS5 Store       │   │ FAISS Vector Indexes          │
                    │  • chunks (B-tree indexes)│   │  • IndexFlatIP (exact, 21 MB) │
                    │  • chunks_fts (BM25)      │   │  • IndexHNSWFlat M=32 (25 MB) │
                    │  • WAL + 256MB mmap       │   │  • IDSelectorBatch pushdown   │
                    └─────────────┬─────────────┘   └───────────────┬───────────────┘
                                  └──────────────┬──────────────────┘
                                                 ▼
  ┌──────────────────────────────────────────────────────────────────────────────────────────┐
  │ ONLINE SERVING LAYER  (src/app.py + src/retriever.py + src/generator.py)                 │
  │  Client HTTP/1.1 -> Pure ASGI Telemetry Middleware (X-Request-ID, X-Process-Time-Ms)     │
  │     ├─ Cache Hit  -> Async Event-Loop Fast Path (O(1) ThreadSafeLRUCache, 0.30ms srv)    │
  │     └─ Cache Miss -> anyio threadpool -> Parallel [SQLite FTS5 BM25 || Embed + FAISS]    │
  │                      -> Reciprocal Rank Fusion (RRF) -> Optional Cross-Encoder Rerank    │
  │                      -> /v1/search (ranked passages) or /v1/query (cited grounded RAG)   │
  └──────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Key Backend Engineering Highlights

- **Concurrent Dual-Index Hybrid Retrieval (`src/retriever.py`, `src/store.py`):** Executes SQLite FTS5 BM25 lexical search on a background worker pool in parallel with PyTorch query embedding and FAISS HNSW ANN lookup, fusing candidates via Reciprocal Rank Fusion (RRF).
- **Native Metadata Filter Pushdown:** Structured filters (`ticker`, `company`, `filing`, `quarter`, `section`) query composite SQLite B-tree indexes to produce a sorted `int64` allowlist pushed straight into FAISS `IDSelectorBatch` (`SearchParametersHNSW`) and SQLite `JOIN` clauses—avoiding over-fetch post-filtering.
- **Lock-Free Thread-Local SQLite Read Pool:** Read-only URI connections (`mode=ro`) with `PRAGMA mmap_size=256MB` and `cache_size=64MB` eliminate global DB lock contention across concurrent HTTP requests.
- **Pure ASGI Telemetry & Event-Loop Cache Fast-Path (`src/app.py`):** Replaced Starlette's `BaseHTTPMiddleware` with a zero-overhead pure ASGI `RequestTelemetryMiddleware` and added an `O(1)` event-loop LRU lookup (`get_cached(..., count_miss=False)`) that serves warm requests without threadpool hops—cutting live HTTP p50 latency by **92.8%** (`29.93 ms` → `2.15 ms` E2E, `0.38 ms` server-side) and sustaining **835.6 req/s** across 8 concurrent keep-alive clients.
- **Contextual Provenance Embedding (`src/models.py`):** Prepends `Company (Ticker) | Filing Quarter | Section` headers before dense encoding to resolve ambiguous first-person SEC prose (`"we"`, `"our company"`), achieving **100.0% top-1 issuer accuracy** across all 15 issuers.
- **Data-Driven Reranker Ablation:** Evaluated `cross-encoder/ms-marco-MiniLM-L-6-v2` on long SEC passages; found rank-fused reranking preserves 100% issuer accuracy and slightly edges Recall@5 (`+15.75%` vs dense) at ~`226 ms` GPU p50 cost without beating Hybrid RRF on Hit@1 or MRR@10. Kept Hybrid RRF as the fast default and exposed `mode="hybrid_rerank"` opt-in.
- **Verifiable Citation Grounding (`src/generator.py`):** Deterministic zero-API-key `ExtractiveGroundedGenerator` produces **100.0% citation-grounded** answers (`[1]..[k]`) with optional drop-in OpenAI-compatible LLM support (`FINRAG_LLM_API_KEY`) and automatic fallback on upstream errors.

---

## Reproducible Benchmark Results

Full machine-readable output: [`benchmarks/results.json`](benchmarks/results.json) | Generated report: [`benchmarks/BENCHMARK.md`](benchmarks/BENCHMARK.md)  
Hardware / Runtime: Apple Silicon (`mps`), `sentence-transformers/all-MiniLM-L6-v2` (384d), out-of-process Uvicorn HTTP/1.1 loopback benchmark.

### 1. Corpus & Offline Indexing Pipeline

| Metric | Measured Value |
| --- | ---: |
| Companies / SEC Filings | **15 S&P 500 issuers / 45 filings** (10-K & 10-Q) |
| Raw HTML/iXBRL Size → Clean Text | **154.71 MB → 14.37 MB** (**90.71%** boilerplate stripped) |
| Total Words / Approx. Pages | **2,427,816 words** (~4,878 pages) |
| Indexed Chunks (avg length) | **14,459 chunks** (207.9 words/chunk, 20 SHA-256 duplicates skipped) |
| Parse + Chunk Throughput | **18.98 s** (**8.15 MB/s**) |
| SQLite + FTS5 Build / Disk Size | **1.10 s** / **38.23 MB** |
| Embedding Throughput (MPS, batch=128) | **104.3 chunks/s** (138.66 s) |
| FAISS Flat / HNSW (`M=32`) Build & Size | **0.025 s** (21.18 MB) / **2.075 s** (24.93 MB) |
| End-to-End Indexing Wall Time | **167.61 s** |

### 2. Vector Search Scaling (`14,459 × 384d`, 200 Queries)

| Vector Engine | p50 (ms) | p95 (ms) | Mean (ms) | QPS | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| NumPy Brute-Force Cosine | 0.578 | 1.201 | 0.696 | 1,437.4 | Exact BLAS baseline |
| FAISS `IndexFlatIP` | 1.021 | 1.772 | 1.070 | 935.0 | Exact SIMD inner-product (1-thread macOS) |
| **FAISS `IndexHNSWFlat` (`M=32`, `efSearch=64`)** | **0.206** | **0.560** | **0.264** | **3,791.7** | **2.81× faster p50 vs NumPy, 4.96× vs Flat, 99.95% Recall@10 vs exact** |
| FAISS HNSW + `IDSelectorBatch` (Ticker Filter) | 0.518 | 1.207 | 0.619 | 1,614.7 | SQLite B-tree metadata pushdown |

### 3. Retrieval Quality (60 Financial Analyst Queries Across All 15 Issuers)

Ground truth (`benchmarks/eval_queries.json`) contains 60 domain-specific SEC analyst queries (4 per issuer covering revenue segments, margins, CapEx, AI/cloud risks, regulatory capital, and legal disclosures) with pooled, content-verified relevant chunk IDs.

| Retrieval Mode | Hit@1 | Hit@5 | Recall@5 | MRR@10 | NDCG@10 | Top-1 Issuer Acc | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_fts5` | 73.33% | 91.67% | 61.61% | 81.47% | 60.61% | 88.33% | 15.74 | 23.46 |
| `dense_faiss_flat` | 80.00% | 93.33% | 66.33% | 85.39% | 62.43% | 100.00% | 10.98 | 30.04 |
| `dense_faiss_hnsw` | 80.00% | 93.33% | 66.33% | 85.39% | 62.43% | 100.00% | 8.74 | 10.66 |
| **`hybrid_rrf_hnsw` (Default)** | **83.33%** | **96.67%** | **76.44%** | **88.67%** | **68.46%** | **100.00%** | **21.84** | **32.84** |
| `hybrid_rrf_ticker_filtered` | 81.67% | 96.67% | **77.78%** | 87.83% | **69.66%** | 100.00% | 20.13 | 64.28 |
| `hybrid_rrf_cross_encoder` (Opt-In) | 81.67% | 95.00% | 76.78% | 87.60% | 68.37% | 100.00% | 247.64 | 383.72 |

**Measured Hybrid RRF Gains:**
- **vs. Dense FAISS Baseline:** `+15.24%` relative Recall@5 (`+10.11` pts), `+9.66%` relative NDCG@10 (`+6.03` pts), `+3.34` pts Hit@5, `+3.28` pts MRR@10.
- **vs. Standalone BM25 Baseline:** `+24.07%` relative Recall@5 (`+14.83` pts), `+10.00` pts Hit@1, `+8.84%` relative MRR@10, `+12.95%` relative NDCG@10.
- **With Ticker Metadata Pushdown:** `+17.26%` relative Recall@5 and `+11.58%` relative NDCG@10 vs. dense baseline.

### 4. Live FastAPI + Uvicorn HTTP Service Load (Out-of-Process HTTP/1.1)

| Workload | E2E p50 (ms) | E2E p95 (ms) | Throughput | Cache Hit Rate | Server Telemetry / Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `POST /v1/search` (Hybrid HNSW, Cold) | 29.93 | 182.18 | 15.9 req/s | 0.0% | Server p50 `28.28 ms` (embed + HNSW + FTS5 + RRF) |
| `POST /v1/search` (Hybrid HNSW, Warm Cache) | **2.15** | **4.10** | **434.2 req/s** | 100.0% | **92.8% lower p50 (14.0× speedup)**, server p50 `0.38 ms` |
| `POST /v1/search` (8 Concurrent Clients, Mixed) | **3.60** | 207.85 | **140.2 req/s** | 77.5% | 320 requests completed in `2.282 s` |
| `POST /v1/search` (8 Concurrent Clients, Warm Cache) | **7.55** | 20.40 | **835.6 req/s** | 100.0% | 800 requests in `0.957 s`, server p50 `0.30 ms` |
| `POST /v1/query` (End-to-End RAG, Cold) | **29.58** | **38.38** | 34.5 req/s | 0.0% | **100.0% citation-grounded** (`5.0` citations/answer) |

---

## Project Structure

```text
finrag/
├── src/
│   ├── __init__.py          # Platform OpenMP/tokenizer runtime guards
│   ├── config.py            # Dataclass Settings with FINRAG_* env overrides
│   ├── models.py            # Chunk, SearchFilter, SearchResult, Citation, RAGResponse
│   ├── ingest.py            # SEC EDGAR API client (15 issuers, retries, manifest)
│   ├── parser.py            # Fast lxml HTML/iXBRL cleaner + SEC Item section detector
│   ├── chunker.py           # Sentence-aligned overlapping chunker + SHA-256 dedup
│   ├── embedder.py          # Batched L2-normalized SentenceTransformer wrapper (MPS/CUDA/CPU)
│   ├── store.py             # SQLite + FTS5 BM25 repository with thread-local read pool
│   ├── build_index.py       # Offline pipeline -> chunks.db + faiss_flat + faiss_hnsw + stats
│   ├── retriever.py         # HybridRetriever (FAISS + FTS5 + RRF + Cross-Encoder + LRU)
│   ├── generator.py         # ExtractiveGroundedGenerator + optional OpenAI-compatible LLM
│   ├── app.py               # FastAPI service + pure ASGI RequestTelemetryMiddleware
│   └── evaluate.py          # 4-suite reproducible benchmark & Markdown report generator
├── benchmarks/
│   ├── build_eval_set.py    # Pooled ground-truth evaluation dataset builder
│   ├── eval_queries.json    # 60 verified financial analyst queries (15 issuers)
│   ├── results.json         # Latest machine-readable benchmark results
│   └── BENCHMARK.md         # Latest auto-generated Markdown report
├── tests/
│   ├── conftest.py          # Isolated real-SQLite + real-FAISS test fixtures
│   ├── test_pipeline.py     # Parser, chunker, store/FTS5, retriever, cache, generator tests
│   └── test_api.py          # FastAPI endpoints, headers, validation, concurrency tests
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Ingest Real SEC Filings & Build Indexes

```bash
# Download latest 10-K + two latest 10-Q filings for all 15 S&P 500 issuers (45 filings)
python -m src.ingest --max-10k 1 --max-10q 2

# Parse, chunk, build SQLite+FTS5 store, embed on MPS/CUDA/CPU, and build FAISS Flat + HNSW
python -m src.build_index
```

### 3. Run the FastAPI Server

```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### 4. Run Tests & Reproducible Benchmarks

```bash
# Run full unit + API test suite (22 tests, ~1s)
python -m pytest -v

# Reproduce vector scaling, 60-query IR ablation, and live Uvicorn HTTP benchmarks
python -m src.evaluate
```

---

## API Reference

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health` | `GET` | Service status, indexed chunk/filing/company counts, model metadata, cache stats |
| `/v1/filings` | `GET` | Summary of all indexed SEC filings with chunk counts, word counts, and filing dates |
| `/v1/search` | `POST` | Hybrid / dense / BM25 / reranked retrieval with optional metadata filters & per-stage timings |
| `/v1/query` | `POST` | End-to-end citation-grounded RAG Q&A over retrieved SEC passages |
| `/v1/metrics` | `GET` | Rolling p50/p95 route latencies, cache hit/miss counters, and index telemetry |
| `/v1/cache/clear` | `POST` | Flush in-memory LRU query cache and reset cache counters |

### Example Request (`POST /v1/query`)

```bash
curl -s -X POST http://127.0.0.1:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How do US export controls affect NVIDIA data center GPU shipments to China?",
    "top_k": 5,
    "mode": "hybrid",
    "index_type": "hnsw",
    "filters": {"ticker": "NVDA"}
  }' | python3 -m json.tool
```

Response headers include `X-Request-ID` (propagated or auto-generated) and `X-Process-Time-Ms` (server processing latency in milliseconds).

---

## Configuration (`FINRAG_*` Environment Variables)

| Variable | Default | Description |
| --- | --- | --- |
| `FINRAG_EMBED_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformer bi-encoder model |
| `FINRAG_RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Opt-in cross-encoder reranker |
| `FINRAG_HNSW_M` / `FINRAG_HNSW_EF_SEARCH` | `32` / `64` | FAISS HNSW graph connectivity & search beam |
| `FINRAG_RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `FINRAG_CACHE_SIZE` / `FINRAG_CACHE_TTL` | `512` / `3600` | Bounded LRU cache entries and TTL (seconds) |
| `FINRAG_SEC_USER_AGENT` | `FinRAGResearch/1.0 (...)` | Compliant SEC EDGAR User-Agent header |
| `FINRAG_LLM_API_KEY` | *(empty)* | Optional OpenAI-compatible API key for LLM synthesis (defaults to zero-key extractive grounding) |
| `FINRAG_LLM_BASE_URL` / `FINRAG_LLM_MODEL` | `https://api.openai.com/v1` / `gpt-4o-mini` | Target OpenAI-compatible endpoint & model |
