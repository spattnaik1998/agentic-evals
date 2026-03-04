"""
tools/rag_tool.py
search_paper(query) → concatenated context string from the RAG index.

The retriever is loaded once at import time (lazy singleton).
"""

from __future__ import annotations

from pathlib import Path

_INDEX_DIR = Path(__file__).parent.parent / "data" / "rag_index"
_TOP_K = 4

_retriever = None


def _get_retriever():
    global _retriever
    if _retriever is None:
        from rag.retriever import Retriever
        _retriever = Retriever.from_index(_INDEX_DIR)
    return _retriever


def search_paper(query: str) -> str:
    """
    Search the Kuznets Curve research paper for relevant passages.

    Parameters
    ----------
    query : natural-language question about the paper

    Returns
    -------
    Concatenated top-4 chunk texts with page-number metadata.
    Returns an error string if the index is not found.
    """
    try:
        retriever = _get_retriever()
    except FileNotFoundError as exc:
        return f"[RAG ERROR] Index not found. Run scripts/build_index.py first. Detail: {exc}"

    results = retriever.search(query, top_k=_TOP_K)
    return retriever.format_context(results)
