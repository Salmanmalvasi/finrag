"""SQLite + FTS5 persistent store for SEC filing chunks, metadata filters, and BM25 search."""

from __future__ import annotations

import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np

from src.models import Chunk, SearchFilter

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
        "could", "did", "do", "does", "for", "from", "had", "has", "have", "how",
        "i", "if", "in", "into", "is", "it", "its", "may", "might", "more", "most",
        "much", "must", "of", "on", "or", "our", "out", "over", "should", "so",
        "some", "such", "than", "that", "the", "their", "them", "then", "there",
        "these", "they", "this", "those", "to", "under", "up", "was", "we", "were",
        "what", "when", "where", "which", "while", "who", "why", "will", "with",
        "would", "about", "explain", "describe", "tell", "me", "give", "key", "main",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def build_fts_query(query: str) -> str:
    """
    Convert a natural-language query into a safe SQLite FTS5 BM25 query.

    Uses stopword pruning and OR-joined quoted terms so BM25 IDF weights rare
    financial terms (tickers, GAAP terms, numeric years) without brittle AND failures.
    """
    raw_tokens = _TOKEN_RE.findall(query.lower())
    seen: set[str] = set()
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) < 2 and not tok.isdigit():
            continue
        if tok in _STOPWORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)

    # Fall back to raw tokens if everything was pruned
    if not tokens:
        tokens = list(dict.fromkeys(t for t in raw_tokens if t))
    if not tokens:
        return ""

    return " OR ".join(f'"{tok}"' for tok in tokens[:24])


class ChunkStore:
    """SQLite-backed chunk repository with B-tree metadata indexes, FTS5 BM25 & thread-local read pool."""

    def __init__(self, db_path: Path | str, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self._read_only = read_only
        self._lock = threading.RLock()
        self._local = threading.local()
        self._all_conns: list[sqlite3.Connection] = []

        if not read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._write_conn = self._open_connection()
        else:
            self._write_conn = None
            # Eagerly verify DB opens on construction
            self._get_conn()

    def _open_connection(self) -> sqlite3.Connection:
        uri = f"file:{self.db_path}?mode=ro" if self._read_only else str(self.db_path)
        conn = sqlite3.connect(
            uri,
            uri=self._read_only,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        if not self._read_only:
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA temp_store=MEMORY;")
        cur.execute("PRAGMA cache_size=-65536;")  # ~64 MB page cache
        cur.execute("PRAGMA mmap_size=268435456;")  # 256 MB mmap for fast reads
        cur.close()
        with self._lock:
            self._all_conns.append(conn)
        return conn

    def _get_conn(self) -> sqlite3.Connection:
        if not self._read_only:
            assert self._write_conn is not None
            return self._write_conn
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._open_connection()
            self._local.conn = conn
        return conn

    def close(self) -> None:
        with self._lock:
            for conn in self._all_conns:
                try:
                    conn.close()
                except Exception:
                    pass
            self._all_conns.clear()
            self._write_conn = None
            if hasattr(self._local, "conn"):
                delattr(self._local, "conn")

    def init_schema(self, drop_existing: bool = False) -> None:
        """Create chunks table, composite metadata indexes, and FTS5 BM25 virtual table."""
        with self._lock:
            conn = self._get_conn()
            cur = conn.cursor()
            if drop_existing:
                cur.executescript(
                    """
                    DROP TABLE IF EXISTS chunks_fts;
                    DROP TABLE IF EXISTS chunks;
                    """
                )

            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    faiss_id    INTEGER PRIMARY KEY,
                    chunk_id    TEXT NOT NULL UNIQUE,
                    ticker      TEXT NOT NULL,
                    company     TEXT NOT NULL,
                    filing      TEXT NOT NULL,
                    quarter     TEXT NOT NULL,
                    filing_date TEXT NOT NULL,
                    section     TEXT NOT NULL,
                    page        INTEGER NOT NULL,
                    word_count  INTEGER NOT NULL,
                    char_count  INTEGER NOT NULL,
                    source_file TEXT NOT NULL,
                    text        TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_ticker_filing
                    ON chunks(ticker, filing, quarter);

                CREATE INDEX IF NOT EXISTS idx_chunks_filing_date
                    ON chunks(filing, filing_date);

                CREATE INDEX IF NOT EXISTS idx_chunks_section
                    ON chunks(section);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    text,
                    section,
                    ticker,
                    company,
                    content='chunks',
                    content_rowid='faiss_id',
                    tokenize='porter unicode61'
                );
                """
            )
            conn.commit()
            cur.close()

    def insert_chunks(self, chunks: list[Chunk]) -> int:
        """Bulk insert chunks with contiguous 0..N-1 faiss_ids and rebuild FTS5 index."""
        rows = []
        for idx, ch in enumerate(chunks):
            ch.faiss_id = idx
            rows.append(
                (
                    idx,
                    ch.chunk_id,
                    ch.ticker,
                    ch.company,
                    ch.filing,
                    ch.quarter,
                    ch.filing_date,
                    ch.section,
                    ch.page,
                    ch.word_count,
                    ch.char_count,
                    ch.source_file,
                    ch.text,
                )
            )

        with self._lock:
            conn = self._get_conn()
            cur = conn.cursor()
            cur.executemany(
                """
                INSERT INTO chunks (
                    faiss_id, chunk_id, ticker, company, filing, quarter,
                    filing_date, section, page, word_count, char_count, source_file, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            # Populate external-content FTS5 index in one fast pass
            cur.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild');")
            cur.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('optimize');")
            cur.execute("ANALYZE;")
            conn.commit()
            cur.close()

        return len(rows)

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> Chunk:
        return Chunk(
            faiss_id=int(row["faiss_id"]),
            chunk_id=str(row["chunk_id"]),
            ticker=str(row["ticker"]),
            company=str(row["company"]),
            filing=str(row["filing"]),
            quarter=str(row["quarter"]),
            filing_date=str(row["filing_date"]),
            section=str(row["section"]),
            page=int(row["page"]),
            word_count=int(row["word_count"]),
            char_count=int(row["char_count"]),
            source_file=str(row["source_file"]),
            text=str(row["text"]),
        )

    @staticmethod
    def _filter_clauses(
        search_filter: SearchFilter | None, table_alias: str = ""
    ) -> tuple[list[str], list[Any]]:
        if not search_filter or search_filter.is_empty():
            return [], []
        norm = search_filter.normalized()
        prefix = f"{table_alias}." if table_alias else ""
        clauses: list[str] = []
        params: list[Any] = []
        if norm.ticker:
            clauses.append(f"{prefix}ticker = ?")
            params.append(norm.ticker)
        if norm.company:
            clauses.append(f"LOWER({prefix}company) LIKE ?")
            params.append(f"%{norm.company.lower()}%")
        if norm.filing:
            clauses.append(f"{prefix}filing = ?")
            params.append(norm.filing)
        if norm.quarter:
            clauses.append(f"UPPER({prefix}quarter) = ?")
            params.append(norm.quarter)
        if norm.section:
            clauses.append(f"LOWER({prefix}section) LIKE ?")
            params.append(f"%{norm.section.lower()}%")
        return clauses, params

    def count(self) -> int:
        row = self._get_conn().execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
        return int(row["cnt"]) if row else 0

    def get_by_faiss_ids(self, faiss_ids: list[int]) -> dict[int, Chunk]:
        """Batch point lookup by FAISS integer IDs (lock-free via thread-local read connection)."""
        if not faiss_ids:
            return {}
        placeholders = ",".join("?" for _ in faiss_ids)
        sql = f"SELECT * FROM chunks WHERE faiss_id IN ({placeholders})"
        rows = self._get_conn().execute(sql, [int(i) for i in faiss_ids]).fetchall()
        return {int(r["faiss_id"]): self._row_to_chunk(r) for r in rows}

    def get_filtered_faiss_ids(self, search_filter: SearchFilter) -> np.ndarray:
        """Return sorted int64 array of faiss_ids matching structured metadata filters."""
        clauses, params = self._filter_clauses(search_filter)
        if not clauses:
            return np.empty((0,), dtype="int64")
        sql = f"SELECT faiss_id FROM chunks WHERE {' AND '.join(clauses)}"
        rows = self._get_conn().execute(sql, params).fetchall()
        return np.fromiter((int(r[0]) for r in rows), dtype="int64", count=len(rows))

    def search_bm25(
        self,
        query: str,
        top_k: int = 20,
        search_filter: SearchFilter | None = None,
    ) -> list[tuple[Chunk, float]]:
        """
        Execute SQLite FTS5 BM25 search with optional relational metadata filtering.

        SQLite bm25() returns negative scores (more negative = better match);
        we negate it so higher score means more relevant.
        """
        fts_query = build_fts_query(query)
        if not fts_query:
            return []

        clauses, params = self._filter_clauses(search_filter, table_alias="c")
        where_extra = f" AND {' AND '.join(clauses)}" if clauses else ""

        # Weight text=1.0, section=0.6, ticker=1.5, company=1.2
        sql = f"""
            SELECT c.*, -bm25(chunks_fts, 1.0, 0.6, 1.5, 1.2) AS bm25_score
            FROM chunks_fts
            JOIN chunks c ON c.faiss_id = chunks_fts.rowid
            WHERE chunks_fts MATCH ? {where_extra}
            ORDER BY bm25_score DESC
            LIMIT ?
        """
        query_params: list[Any] = [fts_query, *params, int(top_k)]

        rows = self._get_conn().execute(sql, query_params).fetchall()
        return [(self._row_to_chunk(r), float(r["bm25_score"])) for r in rows]

    def list_filings_summary(self) -> list[dict[str, Any]]:
        """Aggregate indexed filing metadata and chunk counts."""
        sql = """
            SELECT
                ticker,
                company,
                filing,
                quarter,
                filing_date,
                COUNT(*) AS chunk_count,
                SUM(word_count) AS total_words,
                MAX(page) AS approx_pages
            FROM chunks
            GROUP BY ticker, company, filing, quarter, filing_date
            ORDER BY ticker ASC, filing_date DESC
        """
        rows = self._get_conn().execute(sql).fetchall()
        return [dict(r) for r in rows]

    def search_substring(
        self,
        terms: list[str],
        ticker: str | None = None,
        filing: str | None = None,
        limit: int = 50,
    ) -> list[Chunk]:
        """Exact SQL LIKE search helper used for pooled benchmark ground-truth auditing."""
        clauses = ["1=1"]
        params: list[Any] = []
        if ticker:
            clauses.append("ticker = ?")
            params.append(ticker.upper())
        if filing:
            clauses.append("filing = ?")
            params.append(filing.upper())
        for term in terms:
            clauses.append("LOWER(text) LIKE ?")
            params.append(f"%{term.lower()}%")

        sql = f"SELECT * FROM chunks WHERE {' AND '.join(clauses)} LIMIT ?"
        params.append(int(limit))
        rows = self._get_conn().execute(sql, params).fetchall()
        return [self._row_to_chunk(r) for r in rows]
