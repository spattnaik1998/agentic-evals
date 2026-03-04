"""
rag/extractor.py
Extract text from the PDF and split into overlapping word-level chunks.

Chunking strategy:
  - 300-word chunks with 50-word overlap
  - Each chunk carries its source page number (1-indexed)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF


def _tokenise(text: str) -> list[str]:
    """Split text into whitespace-delimited tokens (words)."""
    return text.split()


def extract_chunks(
    pdf_path: str | Path,
    chunk_size: int = 300,
    overlap: int = 50,
) -> list[dict[str, Any]]:
    """
    Extract overlapping word-level chunks from a PDF file.

    Parameters
    ----------
    pdf_path : path to the PDF file
    chunk_size : target number of words per chunk
    overlap : number of words shared between consecutive chunks

    Returns
    -------
    list of dicts with keys:
        - chunk_id (int, 0-indexed)
        - text (str)
        - page (int, 1-indexed page of chunk start)
        - word_count (int)
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(str(pdf_path))

    # Collect (word, page_number) pairs in reading order
    word_page_pairs: list[tuple[str, int]] = []
    for page_num, page in enumerate(doc, start=1):
        raw = page.get_text("text")
        # Collapse excessive whitespace while preserving paragraph breaks
        cleaned = re.sub(r"\n{3,}", "\n\n", raw)
        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        words = _tokenise(cleaned)
        for w in words:
            word_page_pairs.append((w, page_num))

    doc.close()

    if not word_page_pairs:
        raise ValueError("No text extracted from PDF — is it a scanned image PDF?")

    # Slide a window over word_page_pairs
    chunks: list[dict[str, Any]] = []
    step = chunk_size - overlap
    n_words = len(word_page_pairs)
    i = 0
    chunk_id = 0

    while i < n_words:
        end = min(i + chunk_size, n_words)
        window = word_page_pairs[i:end]
        words_in_chunk = [w for w, _ in window]
        start_page = window[0][1]

        chunks.append(
            {
                "chunk_id": chunk_id,
                "text": " ".join(words_in_chunk),
                "page": start_page,
                "word_count": len(words_in_chunk),
            }
        )
        chunk_id += 1

        if end == n_words:
            break
        i += step

    return chunks


def save_chunks(chunks: list[dict[str, Any]], output_path: str | Path) -> None:
    """Serialise chunks list to a JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)


def load_chunks(chunks_path: str | Path) -> list[dict[str, Any]]:
    """Load chunks from a JSON file."""
    with open(chunks_path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    import sys

    pdf = sys.argv[1] if len(sys.argv) > 1 else "Kuznets_Curve_Rethinking_Inequality.pdf"
    chunks = extract_chunks(pdf)
    print(f"Extracted {len(chunks)} chunks from {pdf}")
    print(f"First chunk preview: {chunks[0]['text'][:200]!r}")
