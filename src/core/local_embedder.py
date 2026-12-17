"""Official local Param 2 embedding adapter (bharatgenai/Param2-Embedding-1.4B).

Uses ONLY the official Hugging Face model card loading and `model.encode()` interface:
- AutoTokenizer.from_pretrained("bharatgenai/Param2-Embedding-1.4B", trust_remote_code=True)
- AutoModel.from_pretrained("bharatgenai/Param2-Embedding-1.4B", trust_remote_code=True, dtype=torch.bfloat16)
- No custom pooling; embeds all clauses consistently as document passages.
- Reuses the exact same disk cache (`cache/vectors.npy`, `cache/index.json`) and
  `model_calls.jsonl` schema with `source="local_official_weights"`.
"""

from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch

from src.core.embedder import (
    INDEX_PATH,
    VECTORS_PATH,
    EmbedderError,
    _append_audit_log,
    _atomic_write_json,
    _atomic_write_npy,
    _load_dotenv_safe,
    _load_index,
    _validate_and_normalize,
    make_cache_key,
    sha256_text,
)

OFFICIAL_LOCAL_MODEL_ID = "bharatgenai/Param2-Embedding-1.4B"

_MODEL_SINGLETON: tuple[Any, Any] | None = None


def _get_hf_token() -> str | None:
    _load_dotenv_safe()
    tok = os.environ.get("HF_TOKEN", "").strip()
    return tok or None


def load_local_param2() -> tuple[Any, Any]:
    """Load official bharatgenai/Param2-Embedding-1.4B onto CUDA GPU in bfloat16."""
    global _MODEL_SINGLETON
    if _MODEL_SINGLETON is not None:
        return _MODEL_SINGLETON

    if not torch.cuda.is_available():
        raise EmbedderError("CUDA GPU is not available for local bharatgenai/Param2-Embedding-1.4B inference.")

    from transformers import AutoModel, AutoTokenizer

    token = _get_hf_token()
    tok = AutoTokenizer.from_pretrained(
        OFFICIAL_LOCAL_MODEL_ID,
        trust_remote_code=True,
        token=token,
    )
    model = AutoModel.from_pretrained(
        OFFICIAL_LOCAL_MODEL_ID,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        token=token,
    ).to("cuda").eval()

    _MODEL_SINGLETON = (tok, model)
    return _MODEL_SINGLETON


def embed_local(
    texts: list[str],
    purpose: str,
    dimensions: int | None = None,
    *,
    batch_size: int = 16,
) -> np.ndarray:
    """Embed texts using local official Param2-Embedding-1.4B with disk caching and checkpointing."""
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        raise ValueError("`texts` must be a non-empty list of strings.")

    model_id = OFFICIAL_LOCAL_MODEL_ID
    text_hashes = [sha256_text(t) for t in texts]
    cache_keys = [make_cache_key(model_id, t, dimensions) for t in texts]

    index = _load_index()
    entries: dict[str, Any] = index.get("entries", {})
    vectors_matrix: np.ndarray | None = None
    if VECTORS_PATH.is_file():
        vectors_matrix = np.load(VECTORS_PATH, allow_pickle=False)

    results: list[np.ndarray | None] = [None] * len(texts)
    miss_indices: list[int] = []

    for i, key in enumerate(cache_keys):
        meta = entries.get(key)
        if meta is not None and vectors_matrix is not None:
            row_idx = int(meta["row"])
            if 0 <= row_idx < len(vectors_matrix):
                results[i] = _validate_and_normalize(vectors_matrix[row_idx], dimensions)
                continue
        miss_indices.append(i)

    if not miss_indices:
        _append_audit_log(
            {
                "request_id": str(uuid.uuid4()),
                "purpose": purpose,
                "text_count": len(texts),
                "text_hashes": text_hashes,
                "dimensions": dimensions or (int(results[0].shape[0]) if results[0] is not None else None),
                "utc_timestamp": datetime.now(timezone.utc).isoformat(),
                "source": "cache",
                "model_id": model_id,
                "latency_ms": 0.0,
                "success": True,
                "http_status": None,
            }
        )
        return np.vstack([r for r in results if r is not None]).astype(np.float32)

    tok, model = load_local_param2()

    for start in range(0, len(miss_indices), batch_size):
        batch_idxs = miss_indices[start : start + batch_size]
        batch_texts = [texts[i] for i in batch_idxs]
        batch_hashes = [text_hashes[i] for i in batch_idxs]
        batch_keys = [cache_keys[i] for i in batch_idxs]

        req_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        with torch.no_grad():
            raw_vecs = model.encode(batch_texts, tok)
        if hasattr(raw_vecs, "detach"):
            raw_np = raw_vecs.detach().float().cpu().numpy()
        else:
            raw_np = np.asarray(raw_vecs, dtype=np.float32)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if raw_np.shape[0] != len(batch_texts):
            raise EmbedderError(
                f"Local encode count mismatch: expected {len(batch_texts)}, got {raw_np.shape[0]}"
            )

        batch_vecs: list[np.ndarray] = []
        for row in raw_np:
            vec = row[:dimensions] if dimensions is not None else row
            batch_vecs.append(_validate_and_normalize(vec, dimensions))

        new_block = np.vstack(batch_vecs).astype(np.float32)
        if vectors_matrix is None:
            start_row = 0
            vectors_matrix = new_block
        else:
            start_row = len(vectors_matrix)
            vectors_matrix = np.vstack([vectors_matrix, new_block]).astype(np.float32)

        for offset, (orig_idx, key, thash, vec) in enumerate(
            zip(batch_idxs, batch_keys, batch_hashes, batch_vecs)
        ):
            results[orig_idx] = vec
            entries[key] = {
                "row": start_row + offset,
                "text_hash": thash,
                "model_id": model_id,
                "dimensions": int(vec.shape[0]),
                "inference_source": "local_official_weights",
            }

        index["model_id"] = model_id
        index["inference_source"] = "local_official_weights"
        index["dimensions"] = int(batch_vecs[0].shape[0])
        index["entries"] = entries

        _atomic_write_npy(VECTORS_PATH, vectors_matrix)
        _atomic_write_json(INDEX_PATH, index)
        _append_audit_log(
            {
                "request_id": req_id,
                "purpose": purpose,
                "text_count": len(batch_texts),
                "text_hashes": batch_hashes,
                "dimensions": int(batch_vecs[0].shape[0]),
                "utc_timestamp": datetime.now(timezone.utc).isoformat(),
                "source": "local_official_weights",
                "model_id": model_id,
                "latency_ms": latency_ms,
                "success": True,
                "http_status": None,
            }
        )

    return np.vstack([r for r in results if r is not None]).astype(np.float32)
