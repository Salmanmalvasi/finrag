"""Unit & integration tests for FinRAG parsing, chunking, SQLite+FTS5, FAISS retrieval & generation."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.chunker import chunk_parsed_document, chunk_text
from src.config import PROJECT_ROOT, Settings
from src.evaluate import compute_ir_metrics, latency_summary
from src.generator import ExtractiveGroundedGenerator, OpenAICompatibleGenerator
from src.ingest import _derive_period_label
from src.models import Chunk, SearchFilter, SearchResponse, SearchResult
from src.parser import parse_html, parse_sec_filing
from src.retriever import HybridRetriever, ThreadSafeLRUCache
from src.store import ChunkStore, build_fts_query


# ---------------------------------------------------------------------------
# 1. SEC HTML / iXBRL Parser Tests
# ---------------------------------------------------------------------------


def test_parse_sec_filing_strips_boilerplate_and_detects_sections() -> None:
    html = """<?xml version="1.0" encoding="utf-8"?>
    <html>
      <head><title>Test 10-K</title><style>body { color: black; }</style></head>
      <body>
        <script>window.__xbrl = true;</script>
        <div style="display: none;">HIDDEN XBRL TAXONOMY PAYLOAD</div>
        <p>us-gaap:Revenues</p>
        <p>Cover page line one</p>
        <p>Cover page line two</p>
        <p>Item 1A. Risk Factors 12</p>
        <p>Cover page line four</p>
        <p>42</p>
        <h2>Item 1A. Risk Factors</h2>
        <p>Supply chain disruptions in Asia could materially impact hardware shipments.</p>
        <p>Tariffs and semiconductor foundry bottlenecks could compress gross margins.</p>
        <h2>Item 7. Management's Discussion and Analysis</h2>
        <table>
          <tr><th>Metric</th><th>FY2026</th></tr>
          <tr><td>Revenue</td><td>$120.5B</td></tr>
        </table>
      </body>
    </html>
    """
    doc = parse_sec_filing(html, form="10-K")

    assert "HIDDEN XBRL" not in doc.full_text
    assert "window.__xbrl" not in doc.full_text
    assert "us-gaap:Revenues" not in doc.full_text
    assert "Revenue | $120.5B" in doc.full_text
    assert doc.reduction_pct > 40.0
    assert doc.word_count > 10
    assert doc.page_count >= 1

    section_names = [s.section for s in doc.sections]
    assert "Item 1A. Risk Factors" in section_names
    assert "Item 7. MD&A" in section_names
    # TOC line "Item 1A. Risk Factors 12" should NOT create a duplicate Risk Factors section
    assert section_names.count("Item 1A. Risk Factors") == 1


def test_parse_sec_filing_10q_section_mapping() -> None:
    html = """
    <html><body>
      <p>Quarterly Form 10-Q Header One</p>
      <p>Quarterly Form 10-Q Header Two</p>
      <p>Quarterly Form 10-Q Header Three</p>
      <h2>Item 2. Management's Discussion and Analysis</h2>
      <p>Quarterly net interest income rose on credit card balances.</p>
    </body></html>
    """
    doc = parse_sec_filing(html, form="10-Q")
    assert any(s.section == "Item 2. MD&A" for s in doc.sections)


def test_parse_html_backwards_compatible() -> None:
    clean = parse_html("<html><style>x{}</style><p>Hello   SEC</p><script>bad()</script></html>")
    assert clean == "Hello SEC"


# ---------------------------------------------------------------------------
# 2. Chunker & Deduplication Tests
# ---------------------------------------------------------------------------


def test_chunk_text_overlap_and_validation() -> None:
    text = " ".join(f"w{i}" for i in range(50))
    chunks = chunk_text(text, chunk_size=20, overlap=5)
    assert len(chunks) == 3
    assert chunks[0].split()[-5:] == chunks[1].split()[:5]

    with pytest.raises(ValueError):
        chunk_text(text, chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_text(text, chunk_size=10, overlap=10)


def test_chunk_parsed_document_deduplication_and_alpha_filter() -> None:
    paragraph = (
        "Apple Services revenue increased significantly across cloud storage subscriptions, "
        "digital payment transactions, advertising, and licensed media offerings during the fiscal year. "
        "Operating margin expanded due to favorable revenue mix and disciplined infrastructure utilization."
    )
    html = f"""
    <html><body>
      <p>Intro one</p><p>Intro two</p><p>Intro three</p>
      <h2>Item 7. MD&A</h2>
      <p>{paragraph}</p>
      <p>100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 | 1100 | 1200 | 1300 | 1400 | 1500</p>
    </body></html>
    """
    parsed = parse_sec_filing(html, form="10-K")
    seen: set[str] = set()

    chunks_first, dup1 = chunk_parsed_document(
        parsed,
        ticker="AAPL",
        company="Apple Inc.",
        filing="10-K",
        quarter="FY2026",
        filing_date="2026-11-03",
        source_file="data/raw/AAPL_10-K_2026-11-03.html",
        chunk_size=60,
        overlap=10,
        min_words=15,
        seen_hashes=seen,
    )
    assert len(chunks_first) >= 1
    assert dup1 == 0
    assert all(c.ticker == "AAPL" and c.chunk_id for c in chunks_first)

    # Re-chunking identical content with the same seen_hashes skips all duplicates
    chunks_second, dup2 = chunk_parsed_document(
        parsed,
        ticker="AAPL",
        company="Apple Inc.",
        filing="10-K",
        quarter="FY2026",
        filing_date="2026-11-03",
        source_file="data/raw/AAPL_10-K_2026-11-03.html",
        chunk_size=60,
        overlap=10,
        min_words=15,
        seen_hashes=seen,
    )
    assert chunks_second == []
    assert dup2 == len(chunks_first)


# ---------------------------------------------------------------------------
# 3. Domain Models & Ingest Helpers
# ---------------------------------------------------------------------------


def test_chunk_contextual_text_and_filter_normalization() -> None:
    ch = Chunk(
        text="We increased capital expenditures.",
        company="NVIDIA Corporation",
        filing="10-K",
        quarter="FY2026",
        filing_date="2026-02-25",
        page=42,
        ticker="NVDA",
        section="Item 7. MD&A",
    )
    assert ch.word_count == 4
    assert "NVIDIA Corporation (NVDA) | 10-K FY2026 | Item 7. MD&A" in ch.contextual_text()
    assert ch.citation_label() == "NVDA 10-K FY2026 (2026-02-25) | Item 7. MD&A | p.42"

    sf = SearchFilter(ticker=" aapl ", filing=" 10-k ", quarter=" fy2026 ")
    assert not sf.is_empty()
    assert sf.cache_key_tuple() == ("AAPL", None, "10-K", "FY2026", None)
    assert SearchFilter().is_empty()


def test_derive_period_label() -> None:
    assert _derive_period_label("10-K", "2026-09-26", "2026-11-03") == "FY2026"
    assert _derive_period_label("10-Q", "2026-03-31", "2026-05-01") == "Q1 2026"
    assert _derive_period_label("10-Q", "2026-09-30", "2026-11-03") == "Q3 2026"
    assert _derive_period_label("10-K", "bad-date", "bad-date") == "FY"


# ---------------------------------------------------------------------------
# 4. SQLite + FTS5 Store & Concurrent Read Pool Tests
# ---------------------------------------------------------------------------


def test_build_fts_query_prunes_stopwords_and_sanitizes_operators() -> None:
    q = build_fts_query('What are Apple\'s "Services" OR (10-K) margins* in 2026?')
    assert '"apple"' in q
    assert '"services"' in q
    assert '"margins"' in q
    assert '"2026"' in q
    assert '"what"' not in q
    assert "*" not in q

    # Stopword-only input falls back instead of returning empty
    assert build_fts_query("the and of") != ""
    assert build_fts_query("   !!!   ") == ""


def test_chunk_store_fts5_filters_and_concurrent_reads(tmp_path: Path) -> None:
    db_path = tmp_path / "test_chunks.db"
    store = ChunkStore(db_path, read_only=False)
    store.init_schema(drop_existing=True)

    chunks = [
        Chunk(
            text="Apple Services gross margin reached 74 percent in fiscal 2026.",
            company="Apple Inc.",
            filing="10-K",
            quarter="FY2026",
            filing_date="2026-11-03",
            page=31,
            ticker="AAPL",
            section="Item 7. MD&A",
            chunk_id="c_aapl_1",
        ),
        Chunk(
            text="NVIDIA Blackwell GPU cluster demand drove Data Center revenue growth.",
            company="NVIDIA Corporation",
            filing="10-K",
            quarter="FY2026",
            filing_date="2026-02-25",
            page=40,
            ticker="NVDA",
            section="Item 7. MD&A",
            chunk_id="c_nvda_1",
        ),
        Chunk(
            text="JPMorgan CET1 capital ratio reached 15.3 percent under Basel III.",
            company="JPMorgan Chase & Co.",
            filing="10-Q",
            quarter="Q3 2026",
            filing_date="2026-11-03",
            page=12,
            ticker="JPM",
            section="Item 2. MD&A",
            chunk_id="c_jpm_1",
        ),
    ]
    assert store.insert_chunks(chunks) == 3
    assert store.count() == 3
    store.close()

    ro_store = ChunkStore(db_path, read_only=True)
    try:
        # Filtered BM25
        hits = ro_store.search_bm25(
            "Blackwell GPU Data Center", top_k=5, search_filter=SearchFilter(ticker="NVDA")
        )
        assert len(hits) == 1
        assert hits[0][0].ticker == "NVDA"
        assert hits[0][1] > 0.0

        # B-tree filtered faiss_ids
        fids = ro_store.get_filtered_faiss_ids(SearchFilter(filing="10-Q"))
        assert fids.tolist() == [2]

        # Batch lookup
        hydrated = ro_store.get_by_faiss_ids([0, 2])
        assert set(hydrated.keys()) == {0, 2}
        assert hydrated[0].chunk_id == "c_aapl_1"

        # Filings summary
        summary = ro_store.list_filings_summary()
        assert len(summary) == 3

        # Concurrent thread-local reads
        def _query_worker(i: int) -> str:
            res = ro_store.search_bm25("Apple Services margin", top_k=1)
            return res[0][0].ticker

        with ThreadPoolExecutor(max_workers=6) as pool:
            out = list(pool.map(_query_worker, range(24)))
        assert all(t == "AAPL" for t in out)
    finally:
        ro_store.close()


# ---------------------------------------------------------------------------
# 5. LRU Cache & HybridRetriever (FAISS Flat/HNSW + IDSelectorBatch + RRF)
# ---------------------------------------------------------------------------


def test_thread_safe_lru_cache_eviction_and_ttl() -> None:
    cache = ThreadSafeLRUCache(max_size=2, ttl_seconds=60)
    cache.set(("k1",), "v1")
    cache.set(("k2",), "v2")
    assert cache.get(("k1",)) == "v1"  # k1 becomes MRU
    cache.set(("k3",), "v3")  # evicts k2
    assert cache.get(("k2",)) is None
    assert cache.get(("k1",)) == "v1"
    assert cache.evictions == 1

    # count_miss=False does not increment miss counter
    misses_before = cache.misses
    assert cache.get(("missing",), count_miss=False) is None
    assert cache.misses == misses_before

    # TTL expiration
    short_cache = ThreadSafeLRUCache(max_size=4, ttl_seconds=0)
    short_cache.set(("k",), "val")
    time.sleep(0.01)
    assert short_cache.get(("k",)) is None


def test_hybrid_retriever_modes_filters_and_cache(retriever: HybridRetriever) -> None:
    retriever.cache.clear()

    # 1. Hybrid HNSW retrieval finds NVIDIA export controls
    res_hybrid = retriever.search(
        "NVIDIA export control restrictions China Blackwell GPUs",
        top_k=3,
        mode="hybrid",
        index_type="hnsw",
        use_cache=True,
    )
    assert not res_hybrid.cache_hit
    assert len(res_hybrid.results) >= 1
    assert res_hybrid.results[0].chunk.ticker == "NVDA"
    assert "embed_ms" in res_hybrid.timings_ms
    assert "dense_ms" in res_hybrid.timings_ms
    assert "bm25_ms" in res_hybrid.timings_ms

    # 2. Event-loop fast path get_cached hits immediately without counting miss
    cached_fast = retriever.get_cached(
        "NVIDIA export control restrictions China Blackwell GPUs",
        top_k=3,
        mode="hybrid",
        index_type="hnsw",
    )
    assert cached_fast is not None
    assert cached_fast.cache_hit is True
    assert cached_fast.results[0].chunk.chunk_id == res_hybrid.results[0].chunk.chunk_id

    # 3. Dense Flat vs Dense HNSW
    res_flat = retriever.search(
        "Apple Services revenue growth App Store iCloud",
        top_k=2,
        mode="dense",
        index_type="flat",
        use_cache=False,
    )
    res_hnsw = retriever.search(
        "Apple Services revenue growth App Store iCloud",
        top_k=2,
        mode="dense",
        index_type="hnsw",
        use_cache=False,
    )
    assert res_flat.results[0].chunk.ticker == "AAPL"
    assert res_hnsw.results[0].chunk.ticker == "AAPL"

    # 4. BM25 standalone
    res_bm25 = retriever.search(
        "JPMorgan CET1 Basel III credit card charge-offs",
        top_k=2,
        mode="bm25",
        use_cache=False,
    )
    assert res_bm25.results[0].chunk.ticker == "JPM"

    # 5. Native IDSelectorBatch metadata filter pushdown
    res_filtered = retriever.search(
        "gross margin revenue growth",
        top_k=5,
        mode="hybrid",
        index_type="hnsw",
        search_filter=SearchFilter(ticker="JPM", filing="10-Q"),
        use_cache=False,
    )
    assert len(res_filtered.results) >= 1
    assert all(
        r.chunk.ticker == "JPM" and r.chunk.filing == "10-Q"
        for r in res_filtered.results
    )

    # 6. Non-matching filter returns empty gracefully
    res_empty = retriever.search(
        "revenue growth",
        top_k=5,
        mode="hybrid",
        search_filter=SearchFilter(ticker="ZZZZ"),
        use_cache=False,
    )
    assert res_empty.results == []

    # 7. Empty/whitespace query handled cleanly
    assert retriever.search("   ").results == []


def test_hybrid_rerank_with_mock_cross_encoder(retriever: HybridRetriever) -> None:
    mock_ce = MagicMock()
    # Reverse-score candidates to verify reranking rank-fusion runs cleanly
    mock_ce.predict.side_effect = lambda pairs, show_progress_bar=False: [
        float(i) for i in range(len(pairs))
    ]
    retriever._reranker = mock_ce
    try:
        resp = retriever.search(
            "Apple supply chain Asia tariffs",
            top_k=2,
            mode="hybrid_rerank",
            index_type="hnsw",
            use_cache=False,
        )
        assert len(resp.results) >= 1
        assert all(r.retrieval_source == "hybrid_rerank" for r in resp.results)
        assert all(r.rerank_score is not None for r in resp.results)
        assert "rerank_ms" in resp.timings_ms
        mock_ce.predict.assert_called_once()
    finally:
        retriever._reranker = None


# ---------------------------------------------------------------------------
# 6. Grounded RAG Generator Tests
# ---------------------------------------------------------------------------


def test_extractive_generator_citations_and_empty_handling(
    retriever: HybridRetriever,
) -> None:
    gen = ExtractiveGroundedGenerator(max_sentences=3)

    search_resp = retriever.search(
        "What drove Apple Services revenue growth and gross margin?",
        top_k=3,
        mode="hybrid",
        use_cache=False,
    )
    rag = gen.generate(search_resp.query, search_resp)
    assert rag.grounded_ratio == 1.0
    assert rag.generator == "extractive_grounded"
    assert len(rag.citations) == len(search_resp.results)
    assert "[1]" in rag.answer
    assert "generate_ms" in rag.timings_ms

    # Empty search response
    empty_sr = SearchResponse(
        query="nonexistent", mode="hybrid", index_type="hnsw", results=[]
    )
    empty_rag = gen.generate("nonexistent", empty_sr)
    assert empty_rag.citations == []
    assert empty_rag.grounded_ratio == 1.0
    assert "No relevant" in empty_rag.answer


def test_openai_compatible_generator_llm_and_fallback(
    retriever: HybridRetriever,
) -> None:
    search_resp = retriever.search("NVIDIA Data Center Blackwell revenue", top_k=2, use_cache=False)

    # Without API key -> extractive fallback
    gen_no_key = OpenAICompatibleGenerator(cfg=Settings(llm_api_key=""))
    out_fallback = gen_no_key.generate(search_resp.query, search_resp)
    assert out_fallback.generator == "extractive_grounded"
    assert out_fallback.grounded_ratio == 1.0

    # With API key + mocked OpenAI-compatible HTTP response
    mock_http_resp = MagicMock()
    mock_http_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "NVIDIA Data Center revenue surged 112% to $115.2 billion driven by Blackwell GPUs [1]."
                }
            }
        ]
    }
    mock_http_resp.raise_for_status.return_value = None

    gen_llm = OpenAICompatibleGenerator(
        cfg=Settings(llm_api_key="sk-test", llm_model="gpt-4o-mini")
    )
    with patch("src.generator.httpx.post", return_value=mock_http_resp):
        out_llm = gen_llm.generate(search_resp.query, search_resp)
    assert out_llm.generator == "llm:gpt-4o-mini"
    assert out_llm.grounded_ratio == 1.0
    assert "[1]" in out_llm.answer

    # When HTTP call raises -> falls back safely to extractive grounded generator
    with patch("src.generator.httpx.post", side_effect=RuntimeError("network error")):
        out_err = gen_llm.generate(search_resp.query, search_resp)
    assert out_err.generator == "extractive_grounded"
    assert out_err.grounded_ratio == 1.0


# ---------------------------------------------------------------------------
# 7. Evaluation Harness & Benchmark Artifact Integrity
# ---------------------------------------------------------------------------


def test_compute_ir_metrics_and_latency_summary() -> None:
    perfect = compute_ir_metrics(["a", "b", "c"], {"a", "b"})
    assert perfect["hit@1"] == 1.0
    assert perfect["recall@5"] == 1.0
    assert perfect["mrr@10"] == 1.0
    assert perfect["ndcg@10"] == pytest.approx(1.0)

    rank2 = compute_ir_metrics(["x", "a", "y", "z", "b"], {"a", "b"})
    assert rank2["hit@1"] == 0.0
    assert rank2["hit@5"] == 1.0
    assert rank2["recall@5"] == 1.0
    assert rank2["mrr@10"] == pytest.approx(0.5)
    assert 0.0 < rank2["ndcg@10"] < 1.0

    summary = latency_summary([1.0, 2.0, 3.0, 4.0, 10.0])
    assert summary["p50_ms"] == 3.0
    assert summary["mean_ms"] == 4.0
    assert summary["qps"] == 250.0


def test_eval_queries_dataset_integrity() -> None:
    import json

    eval_path = PROJECT_ROOT / "benchmarks" / "eval_queries.json"
    assert eval_path.exists()
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    assert len(data) == 60
    tickers = {q["ticker"] for q in data}
    assert len(tickers) == 15
    assert all(len(q["relevant_chunk_ids"]) >= 1 for q in data)
