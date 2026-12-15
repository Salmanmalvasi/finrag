"""Overlapping, section-aware, deduplicated text chunking for SEC filings."""

from __future__ import annotations

import hashlib
import re

from src.models import Chunk
from src.parser import ParsedDocument

_ALPHA_RE = re.compile(r"[A-Za-z]")
_SENTENCE_END_RE = re.compile(r"[.!?]$")


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    """
    Split text into overlapping word chunks (backwards-compatible utility).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
        start += step

    return chunks


def _smart_word_chunks(
    text: str,
    chunk_size: int = 220,
    overlap: int = 45,
    min_words: int = 25,
) -> list[tuple[str, int]]:
    """
    Create overlapping word chunks with soft sentence-boundary alignment.

    Returns list of (chunk_text, word_offset_in_section).
    """
    words = text.split()
    n = len(words)
    if n < min_words:
        return []

    results: list[tuple[str, int]] = []
    start = 0

    while start < n:
        target_end = min(start + chunk_size, n)
        end = target_end

        # Look slightly backward (up to 35 words) for a clean sentence boundary
        if target_end < n:
            search_floor = max(start + chunk_size // 2, target_end - 35)
            for idx in range(target_end - 1, search_floor - 1, -1):
                if _SENTENCE_END_RE.search(words[idx]):
                    end = idx + 1
                    break

        segment_words = words[start:end]
        if len(segment_words) >= min_words:
            chunk_str = " ".join(segment_words)
            # Require meaningful alphabetic content (avoid pure numeric table separators)
            alpha_ratio = len(_ALPHA_RE.findall(chunk_str)) / max(1, len(chunk_str))
            if alpha_ratio >= 0.30:
                results.append((chunk_str, start))

        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start

    return results


def _make_chunk_id(ticker: str, filing: str, filing_date: str, text: str) -> str:
    normalized = " ".join(text.lower().split())
    payload = f"{ticker}|{filing}|{filing_date}|{normalized}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def chunk_parsed_document(
    parsed: ParsedDocument,
    *,
    ticker: str,
    company: str,
    filing: str,
    quarter: str,
    filing_date: str,
    source_file: str,
    chunk_size: int = 220,
    overlap: int = 45,
    min_words: int = 25,
    words_per_page: int = 500,
    seen_hashes: set[str] | None = None,
) -> tuple[list[Chunk], int]:
    """
    Convert a ParsedDocument into deduplicated Chunk records with provenance metadata.

    Returns (chunks, duplicates_skipped).
    """
    dedup_set = seen_hashes if seen_hashes is not None else set()
    chunks: list[Chunk] = []
    duplicates_skipped = 0

    for sec in parsed.sections:
        raw_chunks = _smart_word_chunks(
            sec.text,
            chunk_size=chunk_size,
            overlap=overlap,
            min_words=min_words,
        )
        for text, word_offset in raw_chunks:
            cid = _make_chunk_id(ticker, filing, filing_date, text)
            if cid in dedup_set:
                duplicates_skipped += 1
                continue
            dedup_set.add(cid)

            page = sec.start_page + (word_offset // words_per_page)
            chunks.append(
                Chunk(
                    text=text,
                    company=company,
                    filing=filing,
                    quarter=quarter,
                    filing_date=filing_date,
                    page=page,
                    ticker=ticker,
                    section=sec.section,
                    chunk_id=cid,
                    word_count=len(text.split()),
                    char_count=len(text),
                    source_file=source_file,
                )
            )

    return chunks, duplicates_skipped


if __name__ == "__main__":
    sample_text = """
    Apple reported record revenue this quarter.
    Services revenue increased significantly.
    Management expects continued growth driven by AI investments.
    The company also expanded manufacturing capacity in Asia.
    """
    for i, chunk in enumerate(chunk_text(sample_text, chunk_size=8, overlap=2), start=1):
        print(f"Chunk {i}: {chunk}")
