"""
rag/retriever.py
Cosine-similarity retrieval over precomputed embeddings.

Usage:
    retriever = Retriever.from_index("data/rag_index")
    chunks = retriever.search("What is the Kuznets curve?", top_k=4)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rag.embedder import embed_query


class Retriever:
    def __init__(
        self,
        chunks: list[dict[str, Any]],
        embeddings: np.ndarray,
    ) -> None:
        """
        Parameters
        ----------
        chunks : list of chunk dicts (chunk_id, text, page, word_count)
        embeddings : float32 array of shape (N, 1536), already L2-normalised
        """
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({embeddings.shape[0]}) "
                "must have the same length"
            )
        self._chunks = chunks
        self._embeddings = embeddings  # pre-normalised at load time

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_index(cls, index_dir: str | Path) -> "Retriever":
        """Load chunks.json and embeddings.npy from a directory."""
        index_dir = Path(index_dir)
        chunks_path = index_dir / "chunks.json"
        embeddings_path = index_dir / "embeddings.npy"

        if not chunks_path.exists():
            raise FileNotFoundError(f"chunks.json not found at {chunks_path}")
        if not embeddings_path.exists():
            raise FileNotFoundError(f"embeddings.npy not found at {embeddings_path}")

        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        embeddings = np.load(str(embeddings_path)).astype(np.float32)

        # L2-normalise so dot product == cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)  # avoid div-by-zero
        embeddings = embeddings / norms

        return cls(chunks, embeddings)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """
        Return the top_k most relevant chunks for query.

        Each returned dict has the original chunk fields plus:
            - score (float) : cosine similarity ∈ [-1, 1]
            - rank  (int)   : 1-indexed rank

        Parameters
        ----------
        query  : natural-language query string
        top_k  : number of chunks to return
        """
        q_vec = embed_query(query).astype(np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm

        # Dot product with L2-normalised matrix == cosine similarity
        scores = self._embeddings @ q_vec  # shape (N,)

        top_k = min(top_k, len(self._chunks))
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            chunk = dict(self._chunks[idx])
            chunk["score"] = float(scores[idx])
            chunk["rank"] = rank
            results.append(chunk)

        return results

    def format_context(self, results: list[dict[str, Any]]) -> str:
        """
        Concatenate retrieved chunks into a context string for prompting.
        """
        parts = []
        for r in results:
            parts.append(
                f"[Chunk {r['chunk_id']} | Page {r['page']} | score={r['score']:.3f}]\n"
                f"{r['text']}"
            )
        return "\n\n---\n\n".join(parts)
