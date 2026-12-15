"""Batched, L2-normalized sentence-transformer embedding engine."""

from __future__ import annotations

import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.config import settings


def resolve_device(preferred: str | None = None) -> str:
    """Select best available compute device (MPS on Apple Silicon, CUDA, or CPU)."""
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Embedder:
    """Loads SentenceTransformer once and produces L2-normalized float32 embeddings."""

    def __init__(
        self,
        model_name: str = settings.embedding_model,
        device: str | None = None,
        batch_size: int = settings.embedding_batch_size,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=self.device)
        dim_fn = getattr(
            self.model,
            "get_embedding_dimension",
            self.model.get_sentence_embedding_dimension,
        )
        self.dimension: int = int(dim_fn())

    def embed_documents(
        self,
        documents: list[str],
        batch_size: int | None = None,
        show_progress: bool = False,
        normalize: bool = True,
    ) -> np.ndarray:
        """Convert a list of documents into float32 embeddings."""
        if not documents:
            return np.empty((0, self.dimension), dtype="float32")

        embeddings = self.model.encode(
            documents,
            batch_size=batch_size or self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
        return np.ascontiguousarray(embeddings, dtype="float32")

    def embed_documents_with_stats(
        self,
        documents: list[str],
        batch_size: int | None = None,
        show_progress: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """Embed documents and return (embeddings, elapsed_seconds, docs_per_second)."""
        t0 = time.perf_counter()
        vectors = self.embed_documents(
            documents,
            batch_size=batch_size,
            show_progress=show_progress,
            normalize=True,
        )
        elapsed = max(time.perf_counter() - t0, 1e-6)
        throughput = len(documents) / elapsed
        return vectors, elapsed, throughput

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """Convert a single query string into a (1, D) float32 embedding."""
        embedding = self.model.encode(
            [query],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
        return np.ascontiguousarray(embedding, dtype="float32")
