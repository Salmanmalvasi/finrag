# FinRAG Reproducible Benchmark Report

Generated: `2026-12-15T13:49:43.173325Z` | Device: `mps` | Embedding: `all-MiniLM-L6-v2` (384d)

## 1. Corpus & Indexing Pipeline

| Metric | Value |
| --- | ---: |
| Companies / SEC Filings | 15 issuers / 45 filings (10-K & 10-Q) |
| Raw HTML/iXBRL Size | 154.71 MB |
| Clean Text Size (Boilerplate Reduction) | 14.37 MB (90.71% stripped) |
| Total Words / Approx. Pages | 2,427,816 words (~4,878 pages) |
| Indexed Chunks (avg words/chunk) | 14,459 chunks (207.9 words) |
| Parse + Chunk Time | 18.98 s (8.15 MB/s) |
| SQLite + FTS5 Build / Size | 1.10 s / 38.23 MB |
| Embedding Throughput (MPS, batch=128) | 104.3 chunks/s (138.66 s) |
| FAISS Flat / HNSW (M=32) Disk Size | 21.18 MB / 24.93 MB |

## 2. Vector Search Scaling (14,459 x 384d, 200 Queries)

| Engine | p50 (ms) | p95 (ms) | Mean (ms) | QPS | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| NumPy Brute-Force Cosine | 0.578 | 1.201 | 0.696 | 1,437.4 | Exact baseline |
| FAISS `IndexFlatIP` | 1.021 | 1.772 | 1.070 | 935.0 | Exact SIMD cosine |
| FAISS `IndexHNSWFlat` (M=32) | 0.206 | 0.560 | 0.264 | 3,791.7 | **2.81x faster p50 vs NumPy**, 99.95% Recall@10 vs exact |
| FAISS HNSW + `IDSelectorBatch` (Ticker Filter) | 0.518 | 1.207 | 0.619 | 1,614.7 | SQLite B-tree pushdown |

## 3. Retrieval Quality (60 Financial Analyst Queries Across All 15 Issuers)

| Retrieval Mode | Hit@1 | Hit@5 | Recall@5 | MRR@10 | NDCG@10 | Top-1 Issuer Acc | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25_fts5` | 73.33% | 91.67% | 61.61% | 81.47% | 60.61% | 88.33% | 15.74 | 23.46 |
| `dense_faiss_flat` | 80.00% | 93.33% | 66.33% | 85.39% | 62.43% | 100.00% | 10.98 | 30.04 |
| `dense_faiss_hnsw` | 80.00% | 93.33% | 66.33% | 85.39% | 62.43% | 100.00% | 8.74 | 10.66 |
| `hybrid_rrf_hnsw` | 83.33% | 96.67% | 76.44% | 88.67% | 68.46% | 100.00% | 21.84 | 32.84 |
| `hybrid_rrf_cross_encoder` | 81.67% | 95.00% | 76.78% | 87.60% | 68.37% | 100.00% | 247.64 | 383.72 |
| `hybrid_rrf_ticker_filtered` | 81.67% | 96.67% | 77.78% | 87.83% | 69.66% | 100.00% | 20.13 | 64.28 |
| `hybrid_rerank_ticker_filtered` | 80.00% | 95.00% | 76.78% | 86.81% | 69.48% | 100.00% | 236.66 | 444.65 |

**Measured Quality Gains of Hybrid RRF (FAISS HNSW + SQLite FTS5 BM25):**
- **vs. Dense FAISS Baseline:** Recall@5 `+10.11` pts (`+15.24%` rel) | NDCG@10 `+6.03` pts (`+9.66%` rel) | Hit@5 `+3.34` pts | MRR@10 `+3.28` pts
- **vs. Standalone BM25 Baseline:** Hit@1 `+10.00` pts | Recall@5 `+14.83` pts (`+24.07%` rel) | MRR@10 `+7.20` pts (`+8.84%` rel) | NDCG@10 `+12.95%` rel
- **Hybrid RRF + Ticker Pushdown Filter:** Recall@5 `+17.26%` rel | NDCG@10 `+11.58%` rel vs. dense baseline
- **Engineering Ablation Note (Cross-Encoder Reranking):** Rank-fused RRF + `ms-marco-MiniLM-L-6-v2` preserves 100% issuer accuracy and edges out unfiltered Recall@5 (`+15.75%` vs dense), but adds ~226ms GPU p50 latency without improving Hit@1/MRR over Hybrid RRF on long SEC disclosures—so `/v1/search` defaults to Hybrid RRF with reranking opt-in.

## 4. Live FastAPI + Uvicorn HTTP Service Performance (Loopback TCP)

| Workload | p50 (ms) | p95 (ms) | Throughput | Cache Hit Rate | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `POST /v1/search` (Hybrid HNSW, Cold) | 29.93 | 182.18 | 15.9 req/s | 0.0% | Full query embed + HNSW + FTS5 + RRF |
| `POST /v1/search` (Hybrid HNSW, Warm Cache) | 2.15 | 4.10 | 434.2 req/s | 100.0% | **92.8% lower p50** (14.0x speedup, server p50 0.38ms) |
| `POST /v1/search` (8 Concurrent Clients, Mixed) | 3.60 | 207.85 | 140.2 req/s | 77.5% | 320 reqs in 2.282s |
| `POST /v1/search` (8 Concurrent Clients, Warm Cache) | 7.55 | 20.40 | 835.6 req/s | 100.0% | Async cache fast-path (server p50 0.30ms) |
| `POST /v1/query` (End-to-End RAG, Cold) | 29.58 | 38.38 | 34.5 req/s | 0.0% | 100.0% citation-grounded (5.0 citations/ans) |
