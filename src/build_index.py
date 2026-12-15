"""End-to-end offline indexing pipeline: parse HTML -> chunk -> SQLite+FTS5 -> FAISS Flat & HNSW."""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.chunker import chunk_parsed_document
from src.config import PROJECT_ROOT, Settings, settings
from src.embedder import Embedder
from src.ingest import ingest_filings
from src.models import Chunk
from src.parser import parse_sec_filing
from src.store import ChunkStore

logger = logging.getLogger(__name__)


def build_all_indexes(
    cfg: Settings = settings,
    *,
    auto_ingest: bool = False,
    save_raw_embeddings: bool = True,
) -> dict[str, Any]:
    """
    Build persistent SQLite+FTS5 store and both FAISS Flat & HNSW indexes from SEC filings.

    Returns detailed telemetry saved to data/index/index_stats.json.
    """
    manifest_path = cfg.raw_dir / "manifest.json"
    if not manifest_path.exists():
        if auto_ingest:
            ingest_filings(cfg=cfg)
        else:
            raise FileNotFoundError(
                f"Manifest not found at {manifest_path}. Run `python -m src.ingest` first."
            )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    filing_entries = manifest.get("filings", [])
    if not filing_entries:
        raise ValueError("Manifest contains zero filings.")

    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    pipeline_t0 = time.perf_counter()

    # Stage 1: Parse HTML filings & deduplicated chunking
    parse_t0 = time.perf_counter()
    all_chunks: list[Chunk] = []
    seen_hashes: set[str] = set()
    total_raw_bytes = 0
    total_clean_bytes = 0
    total_words = 0
    total_pages = 0
    total_duplicates_skipped = 0
    per_filing_stats: list[dict[str, Any]] = []

    for entry in filing_entries:
        rel_path = Path(entry["local_path"])
        abs_path = rel_path if rel_path.is_absolute() else PROJECT_ROOT / rel_path
        if not abs_path.exists():
            logger.warning("Skipping missing file: %s", abs_path)
            continue

        raw_html = abs_path.read_bytes()
        parsed = parse_sec_filing(raw_html, form=entry["filing"])
        chunks, dup_skipped = chunk_parsed_document(
            parsed,
            ticker=entry["ticker"],
            company=entry["company"],
            filing=entry["filing"],
            quarter=entry["quarter"],
            filing_date=entry["filing_date"],
            source_file=entry["local_path"],
            chunk_size=cfg.chunk_size,
            overlap=cfg.chunk_overlap,
            min_words=cfg.min_chunk_words,
            seen_hashes=seen_hashes,
        )

        total_raw_bytes += parsed.raw_bytes
        total_clean_bytes += parsed.clean_bytes
        total_words += parsed.word_count
        total_pages += parsed.page_count
        total_duplicates_skipped += dup_skipped
        all_chunks.extend(chunks)

        per_filing_stats.append(
            {
                "ticker": entry["ticker"],
                "company": entry["company"],
                "filing": entry["filing"],
                "quarter": entry["quarter"],
                "filing_date": entry["filing_date"],
                "raw_mb": round(parsed.raw_bytes / (1024 * 1024), 2),
                "clean_kb": round(parsed.clean_bytes / 1024, 1),
                "reduction_pct": round(parsed.reduction_pct, 2),
                "words": parsed.word_count,
                "pages": parsed.page_count,
                "chunks": len(chunks),
                "duplicates_skipped": dup_skipped,
            }
        )
        logger.info(
            "Parsed %-4s %-4s (%s): %.2f MB -> %.1f KB (%.1f%% stripped) | %d chunks",
            entry["ticker"],
            entry["filing"],
            entry["filing_date"],
            parsed.raw_bytes / (1024 * 1024),
            parsed.clean_bytes / 1024,
            parsed.reduction_pct,
            len(chunks),
        )

    parse_chunk_seconds = time.perf_counter() - parse_t0
    if not all_chunks:
        raise RuntimeError("No chunks were extracted from the filings.")

    # Stage 2: Persist metadata + FTS5 BM25 index in SQLite
    db_t0 = time.perf_counter()
    store = ChunkStore(cfg.db_path, read_only=False)
    store.init_schema(drop_existing=True)
    inserted = store.insert_chunks(all_chunks)
    store.close()
    sqlite_build_seconds = time.perf_counter() - db_t0
    logger.info("Persisted %d chunks into SQLite+FTS5 in %.2fs", inserted, sqlite_build_seconds)

    # Stage 3: Batched dense embeddings with contextual provenance headers (L2-normalized float32)
    embedder = Embedder(
        model_name=cfg.embedding_model,
        batch_size=cfg.embedding_batch_size,
    )
    texts = [c.contextual_text() for c in all_chunks]
    logger.info(
        "Embedding %d chunks with %s on device=%s (batch_size=%d)...",
        len(texts),
        embedder.model_name,
        embedder.device,
        embedder.batch_size,
    )
    vectors, embed_seconds, embed_chunks_per_sec = embedder.embed_documents_with_stats(
        texts, show_progress=True
    )
    dim = int(vectors.shape[1])

    if save_raw_embeddings:
        np.save(cfg.embeddings_path, vectors)

    # Stage 4: Build & persist FAISS IndexFlatIP (exact cosine)
    flat_t0 = time.perf_counter()
    flat_index = faiss.IndexFlatIP(dim)
    flat_index.add(vectors)
    faiss.write_index(flat_index, str(cfg.faiss_flat_path))
    flat_build_seconds = time.perf_counter() - flat_t0

    # Stage 5: Build & persist FAISS IndexHNSWFlat (approximate cosine)
    hnsw_t0 = time.perf_counter()
    hnsw_index = faiss.IndexHNSWFlat(dim, cfg.hnsw_m, faiss.METRIC_INNER_PRODUCT)
    hnsw_index.hnsw.efConstruction = cfg.hnsw_ef_construction
    hnsw_index.hnsw.efSearch = cfg.hnsw_ef_search
    hnsw_index.add(vectors)
    faiss.write_index(hnsw_index, str(cfg.faiss_hnsw_path))
    hnsw_build_seconds = time.perf_counter() - hnsw_t0

    total_seconds = time.perf_counter() - pipeline_t0
    html_reduction_pct = (
        (1.0 - total_clean_bytes / total_raw_bytes) * 100.0 if total_raw_bytes > 0 else 0.0
    )

    stats: dict[str, Any] = {
        "built_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "corpus": {
            "companies": len({f["ticker"] for f in per_filing_stats}),
            "filings": len(per_filing_stats),
            "total_raw_bytes": total_raw_bytes,
            "total_raw_mb": round(total_raw_bytes / (1024 * 1024), 2),
            "total_clean_bytes": total_clean_bytes,
            "total_clean_mb": round(total_clean_bytes / (1024 * 1024), 2),
            "html_boilerplate_reduction_pct": round(html_reduction_pct, 2),
            "total_words": total_words,
            "approx_pages": total_pages,
            "total_chunks": len(all_chunks),
            "duplicates_skipped": total_duplicates_skipped,
            "avg_words_per_chunk": round(
                sum(c.word_count for c in all_chunks) / len(all_chunks), 1
            ),
        },
        "embedding": {
            "model": embedder.model_name,
            "device": embedder.device,
            "dimension": dim,
            "batch_size": embedder.batch_size,
            "elapsed_seconds": round(embed_seconds, 2),
            "chunks_per_second": round(embed_chunks_per_sec, 1),
        },
        "indexes": {
            "chunk_size": cfg.chunk_size,
            "chunk_overlap": cfg.chunk_overlap,
            "hnsw_m": cfg.hnsw_m,
            "hnsw_ef_construction": cfg.hnsw_ef_construction,
            "hnsw_ef_search": cfg.hnsw_ef_search,
            "parse_chunk_seconds": round(parse_chunk_seconds, 2),
            "sqlite_fts5_build_seconds": round(sqlite_build_seconds, 2),
            "faiss_flat_build_seconds": round(flat_build_seconds, 3),
            "faiss_hnsw_build_seconds": round(hnsw_build_seconds, 3),
            "total_pipeline_seconds": round(total_seconds, 2),
            "sqlite_db_mb": round(cfg.db_path.stat().st_size / (1024 * 1024), 2),
            "faiss_flat_mb": round(cfg.faiss_flat_path.stat().st_size / (1024 * 1024), 2),
            "faiss_hnsw_mb": round(cfg.faiss_hnsw_path.stat().st_size / (1024 * 1024), 2),
        },
        "filings": per_filing_stats,
    }

    cfg.stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info(
        "Index build complete in %.2fs | %d chunks | %.1f chunks/s | Flat=%.2f MB, HNSW=%.2f MB, SQLite=%.2f MB",
        total_seconds,
        len(all_chunks),
        embed_chunks_per_sec,
        stats["indexes"]["faiss_flat_mb"],
        stats["indexes"]["faiss_hnsw_mb"],
        stats["indexes"]["sqlite_db_mb"],
    )
    return stats


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(description="Build SQLite+FTS5 and FAISS indexes for FinRAG.")
    parser.add_argument(
        "--auto-ingest",
        action="store_true",
        help="Download SEC filings automatically if data/raw/manifest.json is missing.",
    )
    parser.add_argument(
        "--no-raw-embeddings",
        action="store_true",
        help="Skip saving raw embeddings.npy (saves disk space).",
    )
    args = parser.parse_args()
    build_all_indexes(
        auto_ingest=args.auto_ingest,
        save_raw_embeddings=not args.no_raw_embeddings,
    )


if __name__ == "__main__":
    main()
