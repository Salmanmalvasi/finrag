"""FastAPI HTTP endpoint, middleware telemetry, cache fast-path & concurrency tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from src.app import create_app
from src.config import Settings
from src.retriever import HybridRetriever


@pytest.fixture()
def client(
    test_index_env: tuple[Settings, object],
    retriever: HybridRetriever,
) -> TestClient:
    cfg, _ = test_index_env
    retriever.cache.clear()
    app = create_app(cfg=cfg, retriever=retriever)
    with TestClient(app) as tc:
        yield tc


def test_health_and_telemetry_headers(client: TestClient) -> None:
    resp = client.get("/health", headers={"X-Request-ID": "trace-12345"})
    assert resp.status_code == 200
    assert resp.headers["x-request-id"] == "trace-12345"
    assert float(resp.headers["x-process-time-ms"]) >= 0.0

    body = resp.json()
    assert body["status"] == "ok"
    assert body["companies_indexed"] == 3
    assert body["filings_indexed"] == 3
    assert body["total_chunks"] > 0


def test_list_filings_endpoint(client: TestClient) -> None:
    resp = client.get("/v1/filings")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 3
    assert body["companies"] == ["AAPL", "JPM", "NVDA"]
    assert all("chunk_count" in f and "filing_date" in f for f in body["filings"])


def test_search_modes_filters_and_cache_fast_path(client: TestClient) -> None:
    # Cold hybrid search
    payload = {
        "query": "Apple Services revenue App Store iCloud gross margin",
        "top_k": 3,
        "mode": "hybrid",
        "index_type": "hnsw",
        "use_cache": True,
    }
    r1 = client.post("/v1/search", json=payload)
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["cache_hit"] is False
    assert b1["request_id"]
    assert b1["results"][0]["chunk"]["ticker"] == "AAPL"
    assert b1["results"][0]["citation"].startswith("AAPL 10-K")

    # Warm cache hit via async event-loop fast path
    r2 = client.post("/v1/search", json=payload)
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["cache_hit"] is True
    assert "cache_ms" in b2["timings_ms"]
    assert b2["results"][0]["chunk"]["chunk_id"] == b1["results"][0]["chunk"]["chunk_id"]

    # Cache stats should record exactly 1 miss and 1 hit (no double-counting)
    metrics = client.get("/v1/metrics").json()
    assert metrics["cache"]["misses"] == 1
    assert metrics["cache"]["hits"] == 1
    assert metrics["cache"]["hit_rate_pct"] == 50.0

    # Metadata filter pushdown
    r_filt = client.post(
        "/v1/search",
        json={
            "query": "revenue growth and margin",
            "top_k": 5,
            "mode": "hybrid",
            "index_type": "flat",
            "filters": {"ticker": "NVDA", "section": "Item 7"},
            "use_cache": False,
        },
    )
    assert r_filt.status_code == 200
    bf = r_filt.json()
    assert len(bf["results"]) >= 1
    assert all(
        item["chunk"]["ticker"] == "NVDA" and "Item 7" in item["chunk"]["section"]
        for item in bf["results"]
    )

    # Clear cache endpoint
    clear_resp = client.post("/v1/cache/clear")
    assert clear_resp.status_code == 200
    assert clear_resp.json() == {"status": "cleared"}
    assert client.get("/v1/metrics").json()["cache"]["size"] == 0


def test_query_rag_endpoint_grounded_citations(client: TestClient) -> None:
    resp = client.post(
        "/v1/query",
        json={
            "query": "What is JPMorgan CET1 capital ratio and net interest income?",
            "top_k": 3,
            "mode": "hybrid",
            "index_type": "hnsw",
            "filters": {"ticker": "JPM"},
            "use_cache": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["generator"] == "extractive_grounded"
    assert body["grounded_ratio"] == 1.0
    assert len(body["citations"]) >= 1
    assert body["citations"][0]["ticker"] == "JPM"
    assert "[1]" in body["answer"]
    assert "generate_ms" in body["timings_ms"]


def test_request_validation_errors(client: TestClient) -> None:
    # Query too short (min_length=2)
    assert client.post("/v1/search", json={"query": "a"}).status_code == 422
    # top_k out of bounds
    assert client.post("/v1/search", json={"query": "revenue", "top_k": 0}).status_code == 422
    assert client.post("/v1/search", json={"query": "revenue", "top_k": 51}).status_code == 422
    # Invalid retrieval mode
    assert (
        client.post("/v1/search", json={"query": "revenue", "mode": "invalid"}).status_code
        == 422
    )
    # Invalid FAISS index_type
    assert (
        client.post(
            "/v1/search", json={"query": "revenue", "index_type": "ivfpq"}
        ).status_code
        == 422
    )


def test_concurrent_search_and_metrics_snapshot(client: TestClient) -> None:
    queries = [
        "Apple Services gross margin growth",
        "NVIDIA Blackwell Data Center revenue",
        "JPMorgan Basel III CET1 ratio",
        "Apple supply chain Asia risks",
    ]

    def _call(idx: int) -> int:
        r = client.post(
            "/v1/search",
            json={
                "query": queries[idx % len(queries)],
                "top_k": 2,
                "mode": "hybrid",
                "use_cache": True,
            },
        )
        return r.status_code

    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(_call, range(24)))

    assert all(s == 200 for s in statuses)
    metrics = client.get("/v1/metrics").json()
    assert metrics["routes"]["/v1/search"]["requests"] >= 24
    assert metrics["cache"]["hits"] >= 16
