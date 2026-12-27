"""Local embeddings with sentence-transformers (PyTorch under the hood). Free, no API calls.

bge-small-en-v1.5: 384-dim, strong on MTEB retrieval for its size, fast on CPU.
BGE models expect an instruction prefix on *queries only* (not passages).
"""
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import settings

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def get_model(name: str | None = None) -> SentenceTransformer:
    return SentenceTransformer(name or settings.embed_model, device="cpu")


def embed_passages(texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
    return get_model().encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=show_progress)


def embed_query(text: str) -> np.ndarray:
    prefix = QUERY_PREFIX if "bge" in settings.embed_model.lower() else ""
    return get_model().encode(prefix + text, normalize_embeddings=True)


def dim() -> int:
    return get_model().get_sentence_embedding_dimension()
