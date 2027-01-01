"""
backend/pipeline/embedder.py
------------------------------
384-dimensional embeddings with zero-cost deployment options:
  1. Hugging Face Inference Router (free HF_API_TOKEN) — exact all-MiniLM-L6-v2
  2. Google Gemini Embedding API (free GEMINI_API_KEY) — outputDimensionality=384
  3. Optional local SentenceTransformer (only when requirements-ml.txt is installed)
  4. Improved deterministic word + bigram hashed vectors (zero deps, zero keys)

All paths return L2-normalized 384-dim float32 arrays compatible with pgvector vector(384).
"""
import hashlib
import logging
import re
import time
from typing import List, Optional

import httpx
import numpy as np

from config import settings
from services.circuit_breaker import CircuitBreakerOpenError, get_breaker

logger = logging.getLogger(__name__)

# ── Lazy singleton local model ────────────────────────────────────────────────
_model = None
_model_checked = False
_hf_disabled_until: float = 0.0
MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "for", "on", "with", "at", "by", "from", "as", "and", "or", "but",
    "that", "this", "it", "its", "their", "they", "them", "has", "have", "had",
}


def _normalize(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def _fit_dim(vec: np.ndarray, dim: int = EMBEDDING_DIM) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size > dim:
        arr = arr[:dim]
    elif arr.size < dim:
        arr = np.pad(arr, (0, dim - arr.size))
    return _normalize(arr)


def _get_model():
    global _model, _model_checked
    if _model_checked:
        return _model
    _model_checked = True
    logger.info("[Embedder] Loading optional local %s…", MODEL_NAME)
    try:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME, device="cpu")
        logger.info("[Embedder] %s loaded", MODEL_NAME)
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning("[Embedder] Local model unavailable (%s)", exc)
        _model = False
    return _model


def _hf_embed_batch(texts: List[str]) -> Optional[np.ndarray]:
    """Free Hugging Face Inference Router (all-MiniLM-L6-v2, 384-dim)."""
    global _hf_disabled_until
    token = (settings.hf_api_token or "").strip()
    if not token or not texts or time.monotonic() < _hf_disabled_until:
        return None
    breaker = get_breaker("hf_embeddings", fail_max=3, reset_timeout=60)
    if breaker.is_open:
        return None

    url = (
        f"https://router.huggingface.co/hf-inference/models/"
        f"{settings.hf_embedding_model}/pipeline/feature-extraction"
    )
    try:
        with httpx.Client(timeout=settings.http_request_timeout_seconds) as client:
            resp = client.post(
                url,
                headers={"Authorization": f"Bearer {token}"},
                json={"inputs": [t[:1000] for t in texts]},
            )
            if resp.status_code in (401, 402, 403):
                _hf_disabled_until = time.monotonic() + 3600.0
                breaker.record_failure()
                logger.warning(
                    "[Embedder] HF Inference returned HTTP %s (paid credits/auth required) — disabling for 1h",
                    resp.status_code,
                )
                return None
            resp.raise_for_status()
            data = resp.json()
        # Handle either [[...], ...] or token-level [[[...], ...], ...] by mean-pooling
        rows = []
        for item in data:
            arr = np.asarray(item, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr.mean(axis=0)
            rows.append(_fit_dim(arr))
        if len(rows) != len(texts):
            raise ValueError(f"Expected {len(texts)} embeddings, got {len(rows)}")
        breaker.record_success()
        return np.stack(rows)
    except Exception as exc:
        breaker.record_failure()
        logger.warning("[Embedder] HF Inference API failed (%s) — falling back", exc)
        return None


def _gemini_embed_batch(texts: List[str]) -> Optional[np.ndarray]:
    """Free Gemini API batchEmbedContents with outputDimensionality=384."""
    key = (settings.gemini_api_key or "").strip()
    if not key or not texts:
        return None
    breaker = get_breaker("gemini_embeddings", fail_max=3, reset_timeout=60)
    if breaker.is_open:
        return None

    model = settings.gemini_embedding_model.strip() or "gemini-embedding-001"
    model_path = model if model.startswith("models/") else f"models/{model}"
    url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:batchEmbedContents"
    requests_payload = [
        {
            "model": model_path,
            "content": {"parts": [{"text": t[:1000]}]},
            "outputDimensionality": EMBEDDING_DIM,
        }
        for t in texts
    ]
    try:
        with httpx.Client(timeout=settings.http_request_timeout_seconds) as client:
            resp = client.post(
                url,
                params={"key": key},
                json={"requests": requests_payload},
            )
            resp.raise_for_status()
            embeddings = resp.json().get("embeddings") or []
        rows = [_fit_dim(e.get("values") or []) for e in embeddings]
        if len(rows) != len(texts):
            raise ValueError(f"Expected {len(texts)} Gemini embeddings, got {len(rows)}")
        breaker.record_success()
        return np.stack(rows)
    except Exception as exc:
        breaker.record_failure()
        logger.warning("[Embedder] Gemini Embedding API failed (%s) — falling back", exc)
        return None


def _resolve_order() -> List[str]:
    choice = (settings.embedding_provider or "auto").strip().lower()
    if choice == "hf":
        return ["hf", "hashed"]
    if choice == "gemini":
        return ["gemini", "hashed"]
    if choice == "local":
        return ["local", "hashed"]
    if choice == "hashed":
        return ["hashed"]
    return ["gemini", "local", "hf", "hashed"]


# ── Core functions ────────────────────────────────────────────────────────────

def embed(text: str) -> np.ndarray:
    """Encode a single string → 384-dimensional normalized float32 array."""
    batch = embed_batch([text])
    return batch[0]


def embed_batch(texts: List[str]) -> np.ndarray:
    """Encode multiple strings using the first available zero-cost provider."""
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    for provider in _resolve_order():
        if provider == "hf":
            result = _hf_embed_batch(texts)
            if result is not None:
                return result
        elif provider == "gemini":
            result = _gemini_embed_batch(texts)
            if result is not None:
                return result
        elif provider == "local":
            model = _get_model()
            if model:
                return model.encode(
                    texts,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    batch_size=32,
                )

    return np.stack([_hashed_vector(text) for text in texts])


def _hashed_vector(text: str) -> np.ndarray:
    """Deterministic 384-dim normalized vector using filtered tokens + bigrams."""
    vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    tokens = [t for t in raw_tokens if t not in _STOPWORDS and len(t) > 1]
    if not tokens:
        tokens = raw_tokens

    def _add_feature(feature: str, weight: float = 1.0):
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % vector.size
        sign = -1.0 if digest[4] & 1 else 1.0
        vector[index] += sign * weight

    for i, token in enumerate(tokens):
        _add_feature(f"w:{token}", 1.0)
        if len(token) >= 5:
            _add_feature(f"p:{token[:4]}", 0.35)
        if i + 1 < len(tokens):
            _add_feature(f"b:{token}_{tokens[i + 1]}", 0.6)

    return _normalize(vector)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Cosine similarity between two normalised embedding vectors.
    Since embeddings are L2-normalised, dot product == cosine similarity.
    """
    return float(np.dot(a, b))


def similarity(text_a: str, text_b: str) -> float:
    """Convenience: embed two strings and return their cosine similarity."""
    emb_a = embed(text_a)
    emb_b = embed(text_b)
    return cosine_similarity(emb_a, emb_b)


def rank_evidence(claim_embedding: np.ndarray, evidence_list: list) -> list:
    """
    Sort evidence items by semantic similarity to the claim.
    Each item must have a 'snippet' and optionally 'title' field.

    Returns the same list, sorted descending by similarity (most relevant first).
    """
    if not evidence_list:
        return evidence_list

    # Batch-encode all snippets
    snippets = [
        f"{e.title}. {e.snippet}" if hasattr(e, "title") else str(e)
        for e in evidence_list
    ]
    snippet_embs = embed_batch(snippets)

    # Compute similarities
    scores = [cosine_similarity(claim_embedding, emb) for emb in snippet_embs]

    # Attach semantic similarity score to each evidence item
    for ev, score in zip(evidence_list, scores):
        ev.semantic_similarity = round(float(score), 4)

    # Sort by semantic similarity descending
    return sorted(evidence_list, key=lambda e: getattr(e, "semantic_similarity", 0), reverse=True)


def embedding_to_list(emb: np.ndarray) -> List[float]:
    """Convert numpy array to Python list for JSON/DB serialisation."""
    return emb.tolist()
