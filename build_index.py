"""CLI tool to build the compact legal chunk index (and optional Gemini embeddings).

Usage:
    # 1. Build compact gzipped chunks (no API key required, Streamlit Cloud ready):
    python build_index.py

    # 2. Optional: also build compact float16 semantic embeddings via Gemini API:
    python build_index.py --embeddings
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import requests

from src.config import (
    CHUNKS_FILE,
    DATASET_DIR,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDINGS_FILE,
    get_secret,
)
from src.ingest import LegalChunk, build_all_chunks, save_chunks


def build_gemini_embeddings(
    chunks: list[LegalChunk],
    api_key: str,
    model: str = DEFAULT_EMBEDDING_MODEL,
    output_dim: int = DEFAULT_EMBEDDING_DIM,
    batch_size: int = 50,
    output_path: Path = EMBEDDINGS_FILE,
) -> Path:
    """Batch-embed chunks via Gemini REST API and store normalized float16 vectors."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

    vectors: list[list[float]] = []
    chunk_ids: list[str] = []
    total = len(chunks)

    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        req_items = [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": f"{c.title} | {c.section}\n{c.text[:1800]}"}]},
                "taskType": "RETRIEVAL_DOCUMENT",
                "outputDimensionality": output_dim,
            }
            for c in batch
        ]

        resp = requests.post(url, headers=headers, json={"requests": req_items}, timeout=60)
        if resp.status_code == 429:
            print("Rate limit hit; sleeping 10s before retrying...")
            time.sleep(10)
            resp = requests.post(url, headers=headers, json={"requests": req_items}, timeout=60)

        resp.raise_for_status()
        embeddings = resp.json().get("embeddings", [])
        if len(embeddings) != len(batch):
            raise RuntimeError(f"Expected {len(batch)} embeddings, got {len(embeddings)}")

        for chunk, emb in zip(batch, embeddings):
            vectors.append(emb["values"])
            chunk_ids.append(chunk.chunk_id)

        done = min(start + batch_size, total)
        print(f"Embedded {done}/{total} chunks...")
        time.sleep(0.1)

    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    arr = (arr / norms).astype(np.float16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        embeddings=arr,
        chunk_ids=np.asarray(chunk_ids, dtype=str),
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Better Call Advoca search index")
    parser.add_argument(
        "--embeddings",
        action="store_true",
        help="Also generate compact float16 Gemini embeddings (requires GEMINI_API_KEY)",
    )
    parser.add_argument(
        "--model",
        default=get_secret("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        help="Gemini embedding model ID",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=DEFAULT_EMBEDDING_DIM,
        help="Output embedding dimension (e.g., 768)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max chunks to embed when testing --embeddings",
    )
    args = parser.parse_args()

    print(f"Parsing legal datasets from {DATASET_DIR} ...")
    chunks, stats = build_all_chunks(dataset_dir=DATASET_DIR)

    print("\nChunks built per dataset:")
    for filename, count in stats.items():
        print(f"  {filename:<42} {count:>6}")
    print(f"\nTotal deduplicated legal chunks: {len(chunks)}")

    out_path = save_chunks(chunks, CHUNKS_FILE)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved compact chunk store: {out_path} ({size_mb:.2f} MB)")

    if args.embeddings:
        api_key = get_secret("GEMINI_API_KEY")
        if not api_key:
            raise SystemExit("GEMINI_API_KEY is required for --embeddings (set in .env).")
        target_chunks = chunks[: args.limit] if args.limit > 0 else chunks
        print(
            f"\nGenerating Gemini embeddings ({args.model}, dim={args.dim}) "
            f"for {len(target_chunks)} chunks..."
        )
        emb_path = build_gemini_embeddings(
            target_chunks,
            api_key=api_key,
            model=args.model,
            output_dim=args.dim,
        )
        emb_mb = emb_path.stat().st_size / (1024 * 1024)
        print(f"Saved compact embeddings: {emb_path} ({emb_mb:.2f} MB)")


if __name__ == "__main__":
    main()
