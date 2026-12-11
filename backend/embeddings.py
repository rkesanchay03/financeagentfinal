"""Embedding service supporting GPU/CPU SentenceTransformer and Gemini REST with Redis caching."""

import hashlib
import logging
import os
from typing import Optional

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TORCH", "1")

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from backend.cache import get_cache
from backend.config import get_settings

logger = logging.getLogger("finsight.embeddings")

_local_models: dict[str, object] = {}


def _get_local_model(model_name: str):
    """Lazy-load and cache SentenceTransformer model on CUDA if available."""
    if model_name not in _local_models:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading local embedding model %s on %s", model_name, device)
        _local_models[model_name] = SentenceTransformer(model_name, device=device)
    return _local_models[model_name]


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((requests.exceptions.Timeout, requests.exceptions.ConnectionError)),
)
def _embed_gemini_batch(texts: list[str], model: str, api_key: str, timeout: float) -> list[list[float]]:
    url = f"https://generativelanguage.googleapis.com/v1beta/{model}:batchEmbedContents?key={api_key}"
    payload = {
        "requests": [{"model": model, "content": {"parts": [{"text": t}]}} for t in texts]
    }
    resp = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=timeout)
    resp.raise_for_status()
    return [item["values"] for item in resp.json().get("embeddings", [])]


def _cache_key(provider: str, model_name: str, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"emb:{provider}:{model_name}:{digest}"


def embed_texts(
    texts: list[str],
    provider: Optional[str] = None,
    is_query: bool = False,
    use_cache: bool = True,
) -> list[list[float]]:
    """Compute embeddings with Redis caching for both local and Gemini providers."""
    if not texts:
        return []

    settings = get_settings()
    prov = (provider or settings.embedding_provider).lower()
    model_name = settings.local_embedding_model if prov == "local" else settings.gemini_embedding_model
    cache = get_cache() if use_cache else None

    # BGE v1.5 recommends a short query instruction for retrieval queries
    prepared = [
        f"Represent this sentence for searching relevant passages: {t}"
        if (is_query and prov == "local" and "bge" in model_name.lower())
        else t
        for t in texts
    ]

    results: list[Optional[list[float]]] = [None] * len(prepared)
    miss_indices: list[int] = []
    miss_texts: list[str] = []

    if cache is not None:
        for idx, text in enumerate(prepared):
            cached = cache.get_json(_cache_key(prov, model_name, text))
            if cached is not None:
                results[idx] = cached
            else:
                miss_indices.append(idx)
                miss_texts.append(text)
    else:
        miss_indices = list(range(len(prepared)))
        miss_texts = prepared

    if miss_texts:
        if prov == "local":
            model = _get_local_model(model_name)
            vecs = model.encode(
                miss_texts,
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            computed = [v.tolist() for v in vecs]
        elif prov == "gemini":
            api_key = os.environ.get("GEMINI_API_KEY") or settings.gemini_api_key
            if not api_key:
                raise ValueError("GEMINI_API_KEY is required when embedding_provider='gemini'")
            computed = []
            for i in range(0, len(miss_texts), 100):
                computed.extend(
                    _embed_gemini_batch(
                        miss_texts[i : i + 100],
                        model=model_name,
                        api_key=api_key,
                        timeout=settings.http_timeout_seconds,
                    )
                )
        else:
            raise ValueError(f"Unsupported embedding provider: {prov}")

        for idx, vec in zip(miss_indices, computed):
            results[idx] = vec
            if cache is not None:
                cache.set_json(
                    _cache_key(prov, model_name, prepared[idx]),
                    vec,
                    ttl_seconds=settings.embedding_cache_ttl_seconds,
                )

    return [r for r in results if r is not None]


def embed_query(query: str, provider: Optional[str] = None, use_cache: bool = True) -> list[float]:
    """Embed a single retrieval query."""
    return embed_texts([query], provider=provider, is_query=True, use_cache=use_cache)[0]
