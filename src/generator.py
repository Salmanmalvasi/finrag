"""Grounded RAG answer generation with inline SEC citations (local extractive + optional LLM)."""

from __future__ import annotations

import logging
import re
import time
from typing import Protocol

import httpx

from src.config import Settings, settings
from src.models import Citation, RAGResponse, SearchResponse, SearchResult

logger = logging.getLogger(__name__)

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$])")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "have", "has", "had", "what", "how", "does", "did", "about", "into", "their",
        "our", "its", "will", "would", "could", "should", "which", "where", "when",
        "been", "being", "than", "also", "such", "more", "most", "over", "under",
    }
)


class BaseGenerator(Protocol):
    name: str

    def generate(self, query: str, search_response: SearchResponse) -> RAGResponse: ...


def _build_citations(results: list[SearchResult]) -> list[Citation]:
    citations: list[Citation] = []
    for idx, res in enumerate(results, start=1):
        ch = res.chunk
        excerpt = ch.text[:260].rstrip() + ("..." if len(ch.text) > 260 else "")
        citations.append(
            Citation(
                citation_id=idx,
                chunk_id=ch.chunk_id,
                label=ch.citation_label(),
                ticker=ch.ticker,
                filing=ch.filing,
                filing_date=ch.filing_date,
                section=ch.section,
                page=ch.page,
                score=res.score,
                excerpt=excerpt,
            )
        )
    return citations


def _tokenize(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS}


class ExtractiveGroundedGenerator:
    """
    Zero-API-key deterministic grounded answer synthesizer.

    Selects the highest-signal, non-redundant evidence sentences across retrieved
    SEC filing chunks and attaches verifiable inline citations [1]..[k].
    """

    name = "extractive_grounded"

    def __init__(self, max_sentences: int = 4) -> None:
        self.max_sentences = max_sentences

    def generate(self, query: str, search_response: SearchResponse) -> RAGResponse:
        t0 = time.perf_counter()
        results = search_response.results
        citations = _build_citations(results)

        if not results:
            gen_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            timings = {**search_response.timings_ms, "generate_ms": gen_ms}
            timings["total_ms"] = round(
                search_response.timings_ms.get("total_ms", 0.0) + gen_ms, 3
            )
            return RAGResponse(
                query=query,
                answer="No relevant SEC filing passages matched the query and active filters.",
                citations=[],
                mode=search_response.mode,
                index_type=search_response.index_type,
                generator=self.name,
                grounded_ratio=1.0,
                timings_ms=timings,
                cache_hit=search_response.cache_hit,
            )

        q_tokens = _tokenize(query)
        scored_sentences: list[tuple[float, int, str, set[str]]] = []

        for cit_id, res in enumerate(results, start=1):
            rank_prior = 1.0 / (1.0 + 0.25 * (cit_id - 1))
            raw_sents = _SENT_SPLIT_RE.split(res.chunk.text)
            for sent in raw_sents:
                clean_sent = " ".join(sent.split()).strip()
                word_cnt = len(clean_sent.split())
                if word_cnt < 8 or word_cnt > 85:
                    continue
                s_tokens = _tokenize(clean_sent)
                if not s_tokens:
                    continue
                overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
                has_numeric = 0.08 if re.search(r"[\$%]|\b\d{4}\b|\b\d+\.\d+", clean_sent) else 0.0
                score = (0.65 * overlap + 0.35 * rank_prior + has_numeric)
                scored_sentences.append((score, cit_id, clean_sent, s_tokens))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)

        # Greedy MMR-style deduplication so selected evidence sentences stay diverse
        selected: list[tuple[int, str]] = []
        selected_token_sets: list[set[str]] = []

        for _score, cit_id, sent, s_tokens in scored_sentences:
            if len(selected) >= self.max_sentences:
                break
            is_redundant = any(
                len(s_tokens & prev) / max(1, len(s_tokens | prev)) > 0.55
                for prev in selected_token_sets
            )
            if is_redundant:
                continue
            selected.append((cit_id, sent))
            selected_token_sets.append(s_tokens)

        if not selected:
            # Fallback to opening excerpt of top chunk
            top_text = results[0].chunk.text[:320].rstrip()
            selected = [(1, top_text + "...")]

        bullet_lines = [f"- {sent} [{cit_id}]" for cit_id, sent in selected]
        answer = "Based on the retrieved SEC filings:\n" + "\n".join(bullet_lines)

        gen_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        timings = {**search_response.timings_ms, "generate_ms": gen_ms}
        timings["total_ms"] = round(
            search_response.timings_ms.get("total_ms", 0.0) + gen_ms, 3
        )

        return RAGResponse(
            query=query,
            answer=answer,
            citations=citations,
            mode=search_response.mode,
            index_type=search_response.index_type,
            generator=self.name,
            grounded_ratio=1.0,
            timings_ms=timings,
            cache_hit=search_response.cache_hit,
        )


class OpenAICompatibleGenerator:
    """Optional LLM generator for OpenAI / Groq / OpenRouter / Ollama with extractive fallback."""

    def __init__(self, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self.fallback = ExtractiveGroundedGenerator()
        self.name = f"llm:{cfg.llm_model}" if cfg.llm_api_key else self.fallback.name

    def generate(self, query: str, search_response: SearchResponse) -> RAGResponse:
        if not self.cfg.llm_api_key or not search_response.results:
            return self.fallback.generate(query, search_response)

        t0 = time.perf_counter()
        citations = _build_citations(search_response.results)
        context_blocks = [
            f"[{c.citation_id}] ({c.label})\n{res.chunk.text}"
            for c, res in zip(citations, search_response.results)
        ]
        prompt = (
            "You are a financial filing research assistant. Answer the question using ONLY "
            "the provided SEC filing excerpts. Cite supporting excerpts inline like [1], [2]. "
            "If the excerpts do not contain the answer, state that explicitly.\n\n"
            f"Question: {query}\n\n"
            "Excerpts:\n" + "\n\n".join(context_blocks)
        )

        try:
            url = self.cfg.llm_base_url.rstrip("/") + "/chat/completions"
            resp = httpx.post(
                url,
                headers={"Authorization": f"Bearer {self.cfg.llm_api_key}"},
                json={
                    "model": self.cfg.llm_model,
                    "temperature": 0.1,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            answer = resp.json()["choices"][0]["message"]["content"].strip()
            valid_ids = {str(c.citation_id) for c in citations}
            cited = re.findall(r"\[(\d+)\]", answer)
            grounded_ratio = (
                sum(1 for c in cited if c in valid_ids) / len(cited) if cited else 0.0
            )
            gen_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            timings = {**search_response.timings_ms, "generate_ms": gen_ms}
            timings["total_ms"] = round(
                search_response.timings_ms.get("total_ms", 0.0) + gen_ms, 3
            )
            return RAGResponse(
                query=query,
                answer=answer,
                citations=citations,
                mode=search_response.mode,
                index_type=search_response.index_type,
                generator=self.name,
                grounded_ratio=round(grounded_ratio, 3),
                timings_ms=timings,
                cache_hit=search_response.cache_hit,
            )
        except Exception as exc:
            logger.warning("LLM generation failed (%s); falling back to extractive generator", exc)
            return self.fallback.generate(query, search_response)
