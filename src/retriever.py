"""Lightweight hybrid retriever for Streamlit Community Cloud (< 1 GB RAM).

Always uses pure-Python BM25 lexical search (great for IPC sections, Articles,
Act names, and case citations) and automatically fuses optional compact Gemini
float16 embeddings using Reciprocal Rank Fusion (RRF) when `data/embeddings.npz`
is present and a Gemini API key is configured.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests

from src.config import DEFAULT_EMBEDDING_DIM, DEFAULT_EMBEDDING_MODEL, EMBEDDINGS_FILE
from src.ingest import LegalChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Compact legal/English stop words to improve BM25 precision
_STOPWORDS = frozenset(
    {
        "the", "is", "are", "was", "were", "be", "been", "being", "a", "an",
        "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "with",
        "by", "from", "as", "into", "that", "this", "these", "those", "it",
        "its", "what", "which", "who", "whom", "can", "may", "shall", "will",
        "would", "should", "could", "have", "has", "had", "do", "does", "did",
        "about", "under", "any", "all", "me", "my", "our", "your", "their",
        "please", "tell", "explain", "india", "indian",
    }
)


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


@dataclass
class RetrievalResult:
    chunk: LegalChunk
    score: float
    method: str  # "BM25" | "Hybrid"


def embed_query_gemini(
    query: str,
    api_key: str,
    model: str = DEFAULT_EMBEDDING_MODEL,
    output_dim: int = DEFAULT_EMBEDDING_DIM,
    timeout: int = 15,
) -> np.ndarray | None:
    """Embed a single user query via Gemini REST API (no PyTorch dependency)."""
    if not api_key:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    payload = {
        "model": f"models/{model}",
        "content": {"parts": [{"text": query}]},
        "taskType": "RETRIEVAL_QUERY",
        "outputDimensionality": output_dim,
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code != 200:
            return None
        values = resp.json().get("embedding", {}).get("values")
        if not values:
            return None
        vec = np.asarray(values, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec
    except Exception:
        return None


class _FastBM25:
    """Compact inverted-index BM25Okapi (zero external dependencies, low RAM)."""

    def __init__(
        self,
        corpus_tokens: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus_tokens)
        self.doc_lens = np.asarray([len(t) for t in corpus_tokens], dtype=np.float32)
        self.avgdl = float(self.doc_lens.mean()) if self.corpus_size else 1.0

        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for doc_id, tokens in enumerate(corpus_tokens):
            if not tokens:
                continue
            counts = Counter(tokens)
            for term, tf in counts.items():
                postings[term].append((doc_id, tf))

        self.postings: dict[str, list[tuple[int, int]]] = dict(postings)
        self.idf: dict[str, float] = {}
        for term, plist in self.postings.items():
            df = len(plist)
            # Lucene/BM25+ smoothed non-negative IDF
            self.idf[term] = math.log(1.0 + (self.corpus_size - df + 0.5) / (df + 0.5))

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=np.float32)
        if not query_tokens or self.corpus_size == 0:
            return scores
        for term in set(query_tokens):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            k1 = self.k1
            b = self.b
            avgdl = self.avgdl
            for doc_id, tf in plist:
                dl = self.doc_lens[doc_id]
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[doc_id] += idf * (tf * (k1 + 1.0)) / denom
        return scores


class LegalRetriever:
    """BM25-first retriever with optional Gemini dense-vector hybrid fusion."""

    def __init__(
        self,
        chunks: list[LegalChunk],
        embeddings_path: Path = EMBEDDINGS_FILE,
    ) -> None:
        self.chunks = chunks
        # Boost title & section tokens slightly by repeating them once
        corpus_tokens = [
            tokenize(f"{c.title} {c.section} {c.title} {c.text}") for c in chunks
        ]
        self.bm25 = _FastBM25(corpus_tokens) if corpus_tokens else None

        self.embeddings: np.ndarray | None = None
        self.embedding_chunk_ids: list[str] = []
        self._id_to_idx: dict[str, int] = {c.chunk_id: i for i, c in enumerate(chunks)}
        self._emb_to_chunk_idx: np.ndarray | None = None

        if embeddings_path.exists() and chunks:
            try:
                data = np.load(embeddings_path, allow_pickle=False)
                emb = data["embeddings"].astype(np.float32)
                ids = [str(x) for x in data["chunk_ids"].tolist()]
                norms = np.linalg.norm(emb, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                emb /= norms

                valid_rows = []
                mapped_indices = []
                for row_i, cid in enumerate(ids):
                    if cid in self._id_to_idx:
                        valid_rows.append(row_i)
                        mapped_indices.append(self._id_to_idx[cid])

                if valid_rows:
                    self.embeddings = emb[valid_rows]
                    self._emb_to_chunk_idx = np.asarray(mapped_indices, dtype=np.int32)
                    self.embedding_chunk_ids = [ids[i] for i in valid_rows]
            except Exception:
                self.embeddings = None

    @property
    def has_semantic_index(self) -> bool:
        return self.embeddings is not None and self._emb_to_chunk_idx is not None

    @property
    def embedding_dim(self) -> int:
        if self.embeddings is not None:
            return int(self.embeddings.shape[1])
        return DEFAULT_EMBEDDING_DIM

    def search(
        self,
        query: str,
        top_k: int = 5,
        categories: list[str] | None = None,
        api_key: str = "",
        use_semantic: bool = True,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> list[RetrievalResult]:
        if not self.chunks or self.bm25 is None:
            return []

        allowed: set[int] | None = None
        if categories:
            cat_set = set(categories)
            allowed = {i for i, c in enumerate(self.chunks) if c.category in cat_set}
            if not allowed:
                return []

        # 1) BM25 ranking
        query_tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(query_tokens) if query_tokens else np.zeros(len(self.chunks))
        pool_size = min(max(top_k * 8, 40), len(self.chunks))

        if allowed is not None:
            cand_indices = np.fromiter(allowed, dtype=np.int32)
            cand_scores = bm25_scores[cand_indices]
            order = np.argsort(cand_scores)[::-1][:pool_size]
            bm25_ranked = [
                (int(cand_indices[i]), float(cand_scores[i]))
                for i in order
                if cand_scores[i] > 0
            ]
        else:
            order = np.argsort(bm25_scores)[::-1][:pool_size]
            bm25_ranked = [
                (int(i), float(bm25_scores[i])) for i in order if bm25_scores[i] > 0
            ]

        # 2) Optional Gemini dense semantic ranking + Reciprocal Rank Fusion (RRF)
        dense_ranked: list[tuple[int, float]] = []
        if use_semantic and self.has_semantic_index and api_key:
            q_vec = embed_query_gemini(
                query,
                api_key=api_key,
                model=embedding_model,
                output_dim=self.embedding_dim,
            )
            if q_vec is not None and q_vec.shape[0] == self.embedding_dim:
                sims = self.embeddings @ q_vec
                dense_order = np.argsort(sims)[::-1][:pool_size * 2]
                for row_idx in dense_order:
                    chunk_idx = int(self._emb_to_chunk_idx[row_idx])
                    if allowed is not None and chunk_idx not in allowed:
                        continue
                    dense_ranked.append((chunk_idx, float(sims[row_idx])))
                    if len(dense_ranked) >= pool_size:
                        break

        if dense_ranked:
            rrf_k = 60.0
            fused: dict[int, float] = {}
            for rank, (idx, _) in enumerate(bm25_ranked, start=1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank)
            for rank, (idx, _) in enumerate(dense_ranked, start=1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank)

            top_items = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
            return [
                RetrievalResult(chunk=self.chunks[idx], score=score, method="Hybrid")
                for idx, score in top_items
            ]

        return [
            RetrievalResult(chunk=self.chunks[idx], score=score, method="BM25")
            for idx, score in bm25_ranked[:top_k]
        ]
