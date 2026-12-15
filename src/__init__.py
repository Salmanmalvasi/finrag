"""FinRAG: Hybrid Financial Filing Retrieval & RAG Backend."""

from __future__ import annotations

import os
import sys

# Avoid duplicate OpenMP runtime conflicts between faiss-cpu and PyTorch on macOS
# and prevent HuggingFace Rust tokenizer thread-fork warnings in ASGI/worker processes.
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
