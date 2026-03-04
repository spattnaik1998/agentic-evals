"""
scripts/build_index.py
One-time script to build and save the RAG index.

Steps:
  1. Extract text chunks from the PDF (300-word chunks, 50-word overlap)
  2. Embed every chunk with text-embedding-3-small
  3. Save chunks.json and embeddings.npy to data/rag_index/

Usage:
    python scripts/build_index.py [--pdf PATH] [--index-dir PATH]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag.extractor import extract_chunks, save_chunks
from rag.embedder import embed_texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the RAG index from a PDF.")
    parser.add_argument(
        "--pdf",
        default="Kuznets_Curve_Rethinking_Inequality.pdf",
        help="Path to the source PDF (default: Kuznets_Curve_Rethinking_Inequality.pdf)",
    )
    parser.add_argument(
        "--index-dir",
        default="data/rag_index",
        help="Output directory for chunks.json and embeddings.npy (default: data/rag_index)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=300,
        help="Words per chunk (default: 300)",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=50,
        help="Word overlap between chunks (default: 50)",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    index_dir = Path(args.index_dir)
    chunks_path = index_dir / "chunks.json"
    embeddings_path = index_dir / "embeddings.npy"

    # ------------------------------------------------------------------ #
    # Step 1: Extract chunks
    # ------------------------------------------------------------------ #
    print(f"\n[1/3] Extracting chunks from: {pdf_path}")
    t0 = time.time()
    chunks = extract_chunks(pdf_path, chunk_size=args.chunk_size, overlap=args.overlap)
    print(
        f"      Done — {len(chunks)} chunks extracted in {time.time() - t0:.1f}s"
    )
    print(
        f"      Word count range: "
        f"{min(c['word_count'] for c in chunks)} – "
        f"{max(c['word_count'] for c in chunks)}"
    )
    print(f"      Pages covered: 1 – {max(c['page'] for c in chunks)}")

    if not (90 <= len(chunks) <= 130):
        print(
            f"  WARNING: expected ~90–110 chunks, got {len(chunks)}. "
            "Check chunking parameters."
        )

    # ------------------------------------------------------------------ #
    # Step 2: Embed chunks
    # ------------------------------------------------------------------ #
    print(f"\n[2/3] Embedding {len(chunks)} chunks with text-embedding-3-small …")
    t0 = time.time()
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts, show_progress=True)
    print(
        f"      Done — embeddings shape: {embeddings.shape} in {time.time() - t0:.1f}s"
    )

    # ------------------------------------------------------------------ #
    # Step 3: Save index
    # ------------------------------------------------------------------ #
    print(f"\n[3/3] Saving index to: {index_dir}")
    index_dir.mkdir(parents=True, exist_ok=True)
    save_chunks(chunks, chunks_path)
    np.save(str(embeddings_path), embeddings)
    print(f"      Saved chunks.json  ({chunks_path.stat().st_size / 1024:.1f} KB)")
    print(f"      Saved embeddings.npy ({embeddings_path.stat().st_size / 1024:.1f} KB)")

    print("\n✓ RAG index built successfully.")
    print(f"  Chunks : {chunks_path}")
    print(f"  Embeddings: {embeddings_path}")
    print(f"\nSanity check: first chunk text preview:")
    print(f"  {chunks[0]['text'][:150]!r}")


if __name__ == "__main__":
    main()
