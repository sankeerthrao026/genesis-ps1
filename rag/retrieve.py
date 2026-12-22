"""Hybrid retrieval: BM25 keyword search + local FastEmbed embeddings fused via RRF.

Safety and caching invariants:
- Local embedding model: configured via `EMBED_MODEL` using `fastembed` (no API key needed).
- Model weights download once into `data/fastembed_cache/` so demos run offline.
- Embeddings cache is stored as numpy `.npz` (`allow_pickle=False`) + JSON metadata.
- Cache auto-rebuilds whenever chunk text, embedding model, or format version changes.
- If local embeddings fail or are unavailable, retrieval falls back cleanly to BM25-only
  and emits a clear warning.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from rag.env import get_embed_model

DEFAULT_DATA_DIR = Path("data")
FASTEMBED_CACHE_SUBDIR = "fastembed_cache"
EMBEDDINGS_FILENAME = "embeddings.npz"
EMBED_META_FILENAME = "embeddings_meta.json"
EMBED_FORMAT_VERSION = "fastembed-v1"
DEFAULT_TOP_K = 6
RRF_K = 60

TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?%?", re.IGNORECASE)


class EmbeddingBackend(Protocol):
    """Protocol implemented by FastEmbedBackend (or mocks in tests)."""

    embed_model: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, query: str) -> list[float]:
        ...


class FastEmbedBackend:
    """Local ONNX embedding backend using fastembed (downloaded once and cached)."""

    def __init__(
        self,
        model_name: str | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        resolved = (model_name if model_name is not None else get_embed_model()) or ""
        if not resolved.strip():
            raise ValueError("EMBED_MODEL is not set; local embeddings are disabled.")
        self.embed_model = resolved.strip()
        self.cache_dir = cache_dir or (DEFAULT_DATA_DIR / FASTEMBED_CACHE_SUBDIR)
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(
                model_name=self.embed_model,
                cache_dir=str(self.cache_dir),
            )
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        return [vec.tolist() for vec in model.embed(texts)]

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        vectors = list(model.query_embed(query))
        if not vectors:
            raise ValueError("FastEmbed returned no vector for query.")
        return vectors[0].tolist()


def tokenize(text: str) -> list[str]:
    """Tokenize text while keeping numbers, decimals, and percentages intact."""
    return [tok.lower() for tok in TOKEN_RE.findall(text)]


def _chunk_corpus_text(chunk: dict[str, Any]) -> str:
    """Combine section title and body text for indexing/embedding."""
    return f"{chunk.get('section', '')}\n{chunk.get('text', '')}".strip()


def _chunks_sha256(texts: list[str]) -> str:
    """Compute a deterministic hash over all chunk texts."""
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def reciprocal_rank_fusion(
    rankings: list[list[int]],
    k: int = RRF_K,
) -> list[tuple[int, float]]:
    """Merge ranked document index lists using Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_idx in enumerate(ranking, 1):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def _apply_section_diversity(
    order: list[int],
    chunks: list[dict[str, Any]],
    top_k: int,
    max_faq: int = 1,
) -> list[int]:
    """Select top_k indices while capping FAQ chunks to max_faq (backfilling only if needed)."""
    if top_k <= 0 or not order:
        return []
    selected: list[int] = []
    deferred_faqs: list[int] = []
    faq_count = 0
    for idx in order:
        if len(selected) >= top_k:
            break
        is_faq = "faqs" in str(chunks[idx].get("section", "")).lower()
        if is_faq:
            if faq_count < max_faq:
                selected.append(idx)
                faq_count += 1
            else:
                deferred_faqs.append(idx)
        else:
            selected.append(idx)
    if len(selected) < top_k and deferred_faqs:
        selected.extend(deferred_faqs[: top_k - len(selected)])
    return selected


def _cosine_rankings(matrix: np.ndarray, query_vec: np.ndarray) -> list[int]:
    """Return document indices ranked by descending cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1)
    q_norm = np.linalg.norm(query_vec)
    if q_norm == 0.0:
        return list(range(len(matrix)))
    denom = np.where(norms == 0.0, 1.0, norms) * q_norm
    sims = (matrix @ query_vec) / denom
    order = np.argsort(-sims, kind="stable")
    return [int(i) for i in order]


class HybridRetriever:
    """BM25 + local FastEmbed retriever with disk cache and BM25-only fallback."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        data_dir: Path = DEFAULT_DATA_DIR,
    ) -> None:
        self.chunks = chunks
        self.data_dir = data_dir
        self._texts = [_chunk_corpus_text(c) for c in chunks]
        tokenized = [tokenize(t) for t in self._texts]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None
        self._corpus_hash = _chunks_sha256(self._texts)

    def _load_cached_embeddings(self, embed_model: str) -> np.ndarray | None:
        """Load cached embeddings only if model name, format version, and corpus hash match."""
        npz_path = self.data_dir / EMBEDDINGS_FILENAME
        meta_path = self.data_dir / EMBED_META_FILENAME
        if not npz_path.exists() or not meta_path.exists():
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("embed_model") != embed_model:
                return None
            if meta.get("embed_format") != EMBED_FORMAT_VERSION:
                return None
            if meta.get("corpus_sha256") != self._corpus_hash:
                return None
            if meta.get("chunk_count") != len(self.chunks):
                return None
            with np.load(npz_path, allow_pickle=False) as loaded:
                matrix = loaded["embeddings"]
            if matrix.ndim != 2 or matrix.shape[0] != len(self.chunks):
                return None
            return matrix.astype(np.float32, copy=False)
        except (OSError, ValueError, KeyError):
            return None

    def _save_cached_embeddings(self, matrix: np.ndarray, embed_model: str) -> None:
        """Save embeddings safely with numpy `.npz` (no pickle) and JSON metadata."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        npz_path = self.data_dir / EMBEDDINGS_FILENAME
        meta_path = self.data_dir / EMBED_META_FILENAME
        np.savez_compressed(npz_path, embeddings=matrix.astype(np.float32, copy=False))
        meta = {
            "embed_model": embed_model,
            "embed_format": EMBED_FORMAT_VERSION,
            "corpus_sha256": self._corpus_hash,
            "chunk_count": len(self.chunks),
            "dim": int(matrix.shape[1]) if matrix.ndim == 2 else 0,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def get_or_build_embeddings(self, backend: EmbeddingBackend) -> np.ndarray:
        """Return cached chunk embeddings or compute and cache them (one vector per chunk)."""
        cached = self._load_cached_embeddings(backend.embed_model)
        if cached is not None:
            return cached
        vectors = backend.embed_texts(self._texts)
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(self.chunks):
            raise ValueError("Embedding backend returned invalid matrix shape.")
        self._save_cached_embeddings(matrix, backend.embed_model)
        return matrix

    def search_bm25(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
        """Run keyword-only BM25 search."""
        if not self._bm25 or not self.chunks:
            return []
        q_tokens = tokenize(query)
        scores = self._bm25.get_scores(q_tokens)
        full_order = [int(i) for i in np.argsort(-scores, kind="stable")]
        order = _apply_section_diversity(full_order, self.chunks, top_k, max_faq=1)
        results = []
        for rank, idx in enumerate(order, 1):
            chunk = dict(self.chunks[idx])
            chunk["rank"] = rank
            chunk["score"] = float(scores[idx])
            chunk["mode"] = "bm25"
            results.append(chunk)
        return results

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        backend: EmbeddingBackend | None = None,
        use_embeddings: bool = True,
    ) -> dict[str, Any]:
        """Run hybrid BM25 + local embedding search with graceful BM25-only fallback.

        Returns {"results": list[dict], "mode": "hybrid"|"bm25", "warning": str|None}.
        """
        if not self._bm25 or not self.chunks:
            return {"results": [], "mode": "bm25", "warning": "No chunks indexed."}

        bm25_scores = self._bm25.get_scores(tokenize(query))
        bm25_order = [int(i) for i in np.argsort(-bm25_scores, kind="stable")]

        if not use_embeddings:
            selected = _apply_section_diversity(bm25_order, self.chunks, top_k, max_faq=1)
            results = []
            for rank, idx in enumerate(selected, 1):
                item = dict(self.chunks[idx])
                item["rank"] = rank
                item["score"] = float(bm25_scores[idx])
                item["mode"] = "bm25"
                results.append(item)
            return {"results": results, "mode": "bm25", "warning": None}

        if backend is None:
            configured_model = get_embed_model()
            if not configured_model:
                selected = _apply_section_diversity(bm25_order, self.chunks, top_k, max_faq=1)
                results = []
                for rank, idx in enumerate(selected, 1):
                    item = dict(self.chunks[idx])
                    item["rank"] = rank
                    item["score"] = float(bm25_scores[idx])
                    item["mode"] = "bm25"
                    results.append(item)
                return {
                    "results": results,
                    "mode": "bm25",
                    "warning": "EMBED_MODEL is not configured; using keyword (BM25) search only.",
                }
            embed_backend: EmbeddingBackend = FastEmbedBackend(
                model_name=configured_model,
                cache_dir=self.data_dir / FASTEMBED_CACHE_SUBDIR,
            )
        else:
            embed_backend = backend
        try:
            doc_matrix = self.get_or_build_embeddings(embed_backend)
            q_vec = np.asarray(embed_backend.embed_query(query), dtype=np.float32)
            vec_order = _cosine_rankings(doc_matrix, q_vec)
        except Exception as exc:
            warning = f"Local embeddings unavailable; fell back to keyword (BM25) search: {exc}"
            selected = _apply_section_diversity(bm25_order, self.chunks, top_k, max_faq=1)
            results = []
            for rank, idx in enumerate(selected, 1):
                item = dict(self.chunks[idx])
                item["rank"] = rank
                item["score"] = float(bm25_scores[idx])
                item["mode"] = "bm25"
                results.append(item)
            return {"results": results, "mode": "bm25", "warning": warning}

        fused = reciprocal_rank_fusion([bm25_order, vec_order], k=RRF_K)
        fused_scores = {idx: score for idx, score in fused}
        fused_order = [idx for idx, _ in fused]
        selected = _apply_section_diversity(fused_order, self.chunks, top_k, max_faq=1)
        results = []
        for rank, idx in enumerate(selected, 1):
            item = dict(self.chunks[idx])
            item["rank"] = rank
            item["score"] = float(fused_scores[idx])
            item["mode"] = "hybrid"
            results.append(item)
        return {"results": results, "mode": "hybrid", "warning": None}
