from __future__ import annotations

import os
from typing import Any

import requests

DEFAULT_EMBEDDING_URL = os.environ.get("QWEN_EMBEDDING_URL", "http://103.204.53.106:11434/api/embeddings")
DEFAULT_EMBEDDING_MODEL = os.environ.get("QWEN_EMBEDDING_MODEL", "qwen3-embedding:8b")


def _post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(url, json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise RuntimeError("Embedding endpoint returned an unexpected payload")
    return data


def get_embedding(text: str, *, model: str | None = None, url: str | None = None) -> list[float]:
    text = str(text or "").strip()
    if not text:
        return []
    payload = {
        "model": model or DEFAULT_EMBEDDING_MODEL,
        "prompt": text,
    }
    result = _post(url or DEFAULT_EMBEDDING_URL, payload)
    embedding = result.get("embedding") or []
    if not isinstance(embedding, list):
        return []
    return [float(value) for value in embedding]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
