"""Shared pytest fixtures for fast, deterministic FinRAG unit and API tests."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pytest

from src.chunker import chunk_parsed_document
from src.config import Settings
from src.parser import parse_sec_filing
from src.retriever import HybridRetriever
from src.store import ChunkStore

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class DeterministicHashEmbedder:
    """
    Lightweight deterministic L2-normalized feature-hashing embedder for unit tests.

    Preserves lexical/semantic overlap in cosine space without downloading or
    executing neural weights, while matching the exact `Embedder` interface.
    """

    def __init__(self, dimension: int = 64) -> None:
        self.model_name = "test-hash-64d"
        self.device = "cpu"
        self.batch_size = 32
        self.dimension = dimension

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype="float32")
        for tok in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed_documents(
        self,
        documents: list[str],
        batch_size: int | None = None,
        show_progress: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        if not documents:
            return np.empty((0, self.dimension), dtype="float32")
        mat = np.vstack([self._encode_one(doc) for doc in documents])
        return np.ascontiguousarray(mat, dtype="float32")

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        vec = self._encode_one(query).reshape(1, -1)
        return np.ascontiguousarray(vec, dtype="float32")


SAMPLE_FILINGS: list[dict[str, Any]] = [
    {
        "ticker": "AAPL",
        "company": "Apple Inc.",
        "filing": "10-K",
        "quarter": "FY2026",
        "filing_date": "2026-11-03",
        "html": """
        <html>
          <head><title>Apple 10-K</title><style>.h { display:none; }</style></head>
          <body>
            <div style="display:none">us-gaap:Revenues 999999999</div>
            <p>Apple Inc. Annual Report Form 10-K Table of Contents</p>
            <p>Item 1A. Risk Factors 14</p>
            <p>Item 7. Management's Discussion and Analysis 28</p>
            <p>Overview of fiscal year operations and global consumer hardware segments.</p>
            <h2>Item 1A. Risk Factors</h2>
            <p>
              Our global supply chain relies heavily on outsourcing partners located primarily
              in Asia including China, India, and Vietnam for final assembly and custom silicon.
            </p>
            <p>
              Geopolitical tensions, export tariffs, semiconductor foundry bottlenecks, or
              regional disruptions could materially delay product shipments and compress gross margins.
              We also face intense competition across smartphone, personal computer, and wearable
              product categories while maintaining strict privacy and security guarantees for customers.
            </p>
            <h2>Item 7. Management's Discussion and Analysis</h2>
            <p>
              Services net sales increased 14 percent year over year to a record $96.2 billion,
              driven by growth in App Store transactions, iCloud subscriptions, Apple Pay volume,
              and digital advertising revenue across our active installed base of over 2.2 billion devices.
            </p>
            <p>
              Services gross margin expanded to 74.1 percent compared to 70.8 percent in the prior year,
              offsetting foreign exchange headwinds and elevated research and development spending on
              on-device Apple Intelligence foundation models.
            </p>
            <table>
              <tr><th>Segment</th><th>FY2026 Revenue</th><th>YoY Change</th></tr>
              <tr><td>Products</td><td>$294.8 billion</td><td>+2.1%</td></tr>
              <tr><td>Services</td><td>$96.2 billion</td><td>+14.0%</td></tr>
            </table>
          </body>
        </html>
        """,
    },
    {
        "ticker": "NVDA",
        "company": "NVIDIA Corporation",
        "filing": "10-K",
        "quarter": "FY2026",
        "filing_date": "2026-02-25",
        "html": """
        <html>
          <body>
            <script>console.log("ignore xbrl script");</script>
            <p>NVIDIA Corporation Annual Report Form 10-K</p>
            <p>Introductory corporate filing cover summary and share count disclosure.</p>
            <p>Fiscal year ended January 2026 accelerated computing platform overview.</p>
            <h2>Item 1A. Risk Factors</h2>
            <p>
              United States government export control regulations restrict shipments of advanced
              data center GPUs and interconnect accelerators to China and certain other jurisdictions.
            </p>
            <p>
              Additional licensing thresholds on compute performance density or interconnect bandwidth
              may force costly product redesigns, reduce addressable revenue in restricted geographies,
              and lead to inventory write-downs across Hopper and Blackwell generation architectures.
            </p>
            <h2>Item 7. Management's Discussion and Analysis</h2>
            <p>
              Data Center revenue surged 112 percent to $115.2 billion due to extraordinary enterprise
              and cloud service provider demand for Blackwell GPU clusters, NVLink rack-scale systems,
              and InfiniBand networking fabrics used to train and serve large language models.
            </p>
            <p>
              Gross margin was 75.0 percent reflecting favorable data center mix and strong software
              adoption of CUDA and NVIDIA AI Enterprise subscriptions.
            </p>
          </body>
        </html>
        """,
    },
    {
        "ticker": "JPM",
        "company": "JPMorgan Chase & Co.",
        "filing": "10-Q",
        "quarter": "Q3 2026",
        "filing_date": "2026-11-03",
        "html": """
        <html>
          <body>
            <p>JPMorgan Chase & Co. Quarterly Report Form 10-Q</p>
            <p>Consolidated financial highlights for the third quarter ended September 30 2026.</p>
            <p>Regulatory capital and liquidity summary disclosures for banking subsidiaries.</p>
            <h2>Item 2. Management's Discussion and Analysis</h2>
            <p>
              Net interest income totaled $23.4 billion in the third quarter, supported by higher
              revolving credit card loan balances and disciplined deposit rate repricing across
              Consumer and Community Banking. Provision for credit losses was $3.1 billion,
              reflecting net charge-offs in credit cards and a modest reserve build for commercial
              real estate office exposures. Common Equity Tier 1 capital ratio stood at 15.3 percent,
              well above Basel III regulatory minimum requirements.
            </p>
          </body>
        </html>
        """,
    },
]


@pytest.fixture(scope="session")
def test_index_env(tmp_path_factory: pytest.TempPathFactory) -> tuple[Settings, DeterministicHashEmbedder]:
    """Build a real temporary SQLite+FTS5 + FAISS Flat & HNSW index from synthetic SEC filings."""
    base_dir: Path = tmp_path_factory.mktemp("finrag_test")
    index_dir = base_dir / "index"
    index_dir.mkdir(parents=True, exist_ok=True)

    cfg = Settings(
        data_dir=base_dir,
        raw_dir=base_dir / "raw",
        processed_dir=base_dir / "processed",
        index_dir=index_dir,
        benchmarks_dir=base_dir / "benchmarks",
        chunk_size=120,
        chunk_overlap=25,
        min_chunk_words=15,
        hnsw_m=16,
        hnsw_ef_construction=64,
        hnsw_ef_search=32,
        cache_max_size=64,
        cache_ttl_seconds=300,
        llm_api_key="",
    )

    all_chunks = []
    seen_hashes: set[str] = set()
    for item in SAMPLE_FILINGS:
        parsed = parse_sec_filing(item["html"], form=item["filing"])
        chunks, _ = chunk_parsed_document(
            parsed,
            ticker=item["ticker"],
            company=item["company"],
            filing=item["filing"],
            quarter=item["quarter"],
            filing_date=item["filing_date"],
            source_file=f"data/raw/{item['ticker']}_{item['filing']}_{item['filing_date']}.html",
            chunk_size=cfg.chunk_size,
            overlap=cfg.chunk_overlap,
            min_words=cfg.min_chunk_words,
            seen_hashes=seen_hashes,
        )
        all_chunks.extend(chunks)

    store = ChunkStore(cfg.db_path, read_only=False)
    store.init_schema(drop_existing=True)
    store.insert_chunks(all_chunks)
    store.close()

    embedder = DeterministicHashEmbedder(dimension=64)
    vectors = embedder.embed_documents([c.contextual_text() for c in all_chunks])

    flat_index = faiss.IndexFlatIP(embedder.dimension)
    flat_index.add(vectors)
    faiss.write_index(flat_index, str(cfg.faiss_flat_path))

    hnsw_index = faiss.IndexHNSWFlat(
        embedder.dimension, cfg.hnsw_m, faiss.METRIC_INNER_PRODUCT
    )
    hnsw_index.hnsw.efConstruction = cfg.hnsw_ef_construction
    hnsw_index.hnsw.efSearch = cfg.hnsw_ef_search
    hnsw_index.add(vectors)
    faiss.write_index(hnsw_index, str(cfg.faiss_hnsw_path))

    stats = {
        "corpus": {
            "companies": 3,
            "filings": 3,
            "total_chunks": len(all_chunks),
        },
        "indexes": {
            "hnsw_m": cfg.hnsw_m,
            "hnsw_ef_search": cfg.hnsw_ef_search,
        },
    }
    cfg.stats_path.write_text(json.dumps(stats), encoding="utf-8")
    return cfg, embedder


@pytest.fixture()
def retriever(test_index_env: tuple[Settings, DeterministicHashEmbedder]) -> HybridRetriever:
    cfg, embedder = test_index_env
    ret = HybridRetriever(cfg=cfg, embedder=embedder, preload_reranker=False)
    try:
        yield ret
    finally:
        ret.close()
