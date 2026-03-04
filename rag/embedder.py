"""
rag/embedder.py
Thin wrapper around OpenAI text-embedding-3-small.

Provides:
  - embed_texts(texts)  → np.ndarray of shape (N, 1536)
  - embed_query(text)   → np.ndarray of shape (1536,)
"""

from __future__ import annotations

import os
import time
from typing import Sequence

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

_MODEL = "text-embedding-3-small"
_BATCH_SIZE = 100  # stay well within token limits
_RETRY_SLEEP = 5   # seconds between retries on rate limit


def _get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY not set in environment / .env")
    return OpenAI(api_key=api_key)


def embed_texts(
    texts: Sequence[str],
    *,
    show_progress: bool = False,
) -> np.ndarray:
    """
    Embed a list of strings using text-embedding-3-small.

    Parameters
    ----------
    texts : sequence of strings to embed
    show_progress : print a progress line every batch

    Returns
    -------
    np.ndarray of shape (len(texts), 1536), float32
    """
    client = _get_client()
    all_embeddings: list[list[float]] = []

    for batch_start in range(0, len(texts), _BATCH_SIZE):
        batch = list(texts[batch_start : batch_start + _BATCH_SIZE])
        if show_progress:
            print(
                f"  Embedding batch {batch_start // _BATCH_SIZE + 1}"
                f" / {-(-len(texts) // _BATCH_SIZE)}"
                f" ({len(batch)} texts)"
            )

        for attempt in range(3):
            try:
                response = client.embeddings.create(model=_MODEL, input=batch)
                break
            except Exception as exc:
                if attempt == 2:
                    raise
                print(f"  Rate limit / error: {exc}. Retrying in {_RETRY_SLEEP}s …")
                time.sleep(_RETRY_SLEEP * (attempt + 1))

        for item in sorted(response.data, key=lambda x: x.index):
            all_embeddings.append(item.embedding)

    return np.array(all_embeddings, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    """
    Embed a single query string.

    Returns
    -------
    np.ndarray of shape (1536,), float32
    """
    return embed_texts([text])[0]
