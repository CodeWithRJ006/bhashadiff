"""Central Param 2 embedding client with disk caching, atomic checkpointing,
IST cutoff enforcement, and audit logging.

Hard rules:
- Never log, print, or expose API keys, headers, or raw input texts in logs.
- Never guess endpoint URLs, model IDs, headers, or payload fields.
- Enforce the 17:58 IST cutoff on 2026-12-17 before starting any live API call.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import requests

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_CUTOFF_IST = datetime(2026, 12, 17, 17, 58, 0, tzinfo=IST)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "cache"
INDEX_PATH = CACHE_DIR / "index.json"
VECTORS_PATH = CACHE_DIR / "vectors.npy"
AUDIT_LOG_PATH = PROJECT_ROOT / "model_calls.jsonl"


class EmbedderError(Exception):
    """Base error for Param 2 embedder."""


class ApiCutoffError(EmbedderError):
    """Raised when current IST time is at or past the API access cutoff."""


class ConfigIncompleteError(EmbedderError):
    """Raised when required API configuration variables are missing."""

    def __init__(self, missing_vars: list[str]) -> None:
        self.missing_vars = missing_vars
        super().__init__(
            f"Incomplete Param 2 API configuration. Missing env vars: {', '.join(missing_vars)}"
        )


def _load_dotenv_safe(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env into os.environ without overwriting or printing."""
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_cache_key(
    model_id: str,
    text: str,
    dimensions: int | None,
    extra_params: dict[str, Any] | None = None,
) -> str:
    payload = {
        "model": model_id,
        "text": text,
        "dimensions": dimensions,
        "params": extra_params or {},
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _replace_with_retry(src: Path, dst: Path, attempts: int = 8) -> None:
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.15 * (i + 1))


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    _replace_with_retry(tmp_path, path)


def _atomic_write_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "wb") as f:
        np.save(f, arr.astype(np.float32, copy=False))
        f.flush()
        os.fsync(f.fileno())
    _replace_with_retry(tmp_path, path)


def _append_audit_log(record: dict[str, Any]) -> None:
    AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _load_index() -> dict[str, Any]:
    if not INDEX_PATH.is_file():
        return {"model_id": None, "dimensions": None, "entries": {}}
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


def _validate_and_normalize(vec: list[float] | np.ndarray, expected_dim: int | None) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1:
        raise EmbedderError(f"Expected 1D embedding vector, got shape {arr.shape}")
    if expected_dim is not None and arr.shape[0] != expected_dim:
        raise EmbedderError(f"Expected dimension {expected_dim}, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise EmbedderError("Embedding vector contains NaN or Inf")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise EmbedderError("Embedding vector has zero norm")
    return (arr / norm).astype(np.float32)


def check_cutoff(now_ist: datetime | None = None) -> None:
    """Enforce the 17:58 IST API access cutoff unless explicitly extended."""
    if os.environ.get("PARAM_API_EXTENDED", "").lower() in {"1", "true", "yes"}:
        return
    current = now_ist or datetime.now(IST)
    if current >= DEFAULT_CUTOFF_IST:
        raise ApiCutoffError(
            f"API access cutoff reached ({current.isoformat()} >= {DEFAULT_CUTOFF_IST.isoformat()}). "
            "No new live API requests may be started."
        )


def get_api_config() -> dict[str, str]:
    """Read required Param 2 API configuration from environment without guessing."""
    _load_dotenv_safe()
    required = ["PARAM_API_KEY", "PARAM_API_ENDPOINT", "PARAM_MODEL_ID"]
    missing = [name for name in required if not os.environ.get(name, "").strip()]
    if missing:
        raise ConfigIncompleteError(missing)
    return {
        "api_key": os.environ["PARAM_API_KEY"].strip(),
        "endpoint": os.environ["PARAM_API_ENDPOINT"].strip(),
        "model_id": os.environ["PARAM_MODEL_ID"].strip(),
    }


def embed(
    texts: list[str],
    purpose: str,
    dimensions: int | None = None,
    *,
    batch_size: int = 16,
    timeout_sec: float = 30.0,
) -> np.ndarray:
    """Embed texts via Param 2 with disk caching, sequential batching, and audit logging.

    Returns an (N, D) float32 L2-normalized numpy array aligned to `texts`.
    """
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        raise ValueError("`texts` must be a non-empty list of strings.")
    if batch_size < 1 or batch_size > 32:
        raise ValueError("`batch_size` must be between 1 and 32 for safe sequential batching.")

    _load_dotenv_safe()
    model_id = os.environ.get("PARAM_MODEL_ID", "").strip() or "UNCONFIGURED_PARAM_MODEL"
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
                vec = _validate_and_normalize(vectors_matrix[row_idx], dimensions)
                results[i] = vec
                continue
        miss_indices.append(i)

    # Log cache hit if all resolved from disk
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
                "latency_ms": 0.0,
                "success": True,
                "http_status": None,
            }
        )
        return np.vstack([r for r in results if r is not None]).astype(np.float32)

    # Live API needed for cache misses: enforce cutoff and config first
    check_cutoff()
    cfg = get_api_config()

    for start in range(0, len(miss_indices), batch_size):
        check_cutoff()
        batch_idxs = miss_indices[start : start + batch_size]
        batch_texts = [texts[i] for i in batch_idxs]
        batch_hashes = [text_hashes[i] for i in batch_idxs]
        batch_keys = [cache_keys[i] for i in batch_idxs]

        payload: dict[str, Any] = {
            "model": cfg["model_id"],
            "input": batch_texts,
        }
        if dimensions is not None:
            payload["dimensions"] = dimensions

        headers = {
            "Authorization": f"Bearer {cfg['api_key']}",
            "Content-Type": "application/json",
        }

        req_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        last_status: int | None = None
        last_exc: Exception | None = None
        resp_json: dict[str, Any] | None = None

        for attempt in range(3):  # initial + at most 2 retries
            try:
                resp = requests.post(
                    cfg["endpoint"],
                    headers=headers,
                    json=payload,
                    timeout=timeout_sec,
                )
                last_status = resp.status_code
                if resp.status_code == 200:
                    resp_json = resp.json()
                    break
                if resp.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else (2.0 ** attempt)
                    time.sleep(min(delay, 10.0))
                    continue
                raise EmbedderError(f"HTTP {resp.status_code} from Param 2 endpoint")
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(2.0 ** attempt)
                    continue
                raise EmbedderError(f"Network error after retries: {type(exc).__name__}") from exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if resp_json is None:
            _append_audit_log(
                {
                    "request_id": req_id,
                    "purpose": purpose,
                    "text_count": len(batch_texts),
                    "text_hashes": batch_hashes,
                    "dimensions": dimensions,
                    "utc_timestamp": datetime.now(timezone.utc).isoformat(),
                    "source": "live",
                    "latency_ms": latency_ms,
                    "success": False,
                    "http_status": last_status,
                }
            )
            raise EmbedderError("Param 2 request failed") from last_exc

        data_items = sorted(resp_json.get("data", []), key=lambda item: item.get("index", 0))
        if len(data_items) != len(batch_texts):
            raise EmbedderError(
                f"Response count mismatch: expected {len(batch_texts)}, got {len(data_items)}"
            )

        batch_vecs: list[np.ndarray] = []
        for item in data_items:
            vec = _validate_and_normalize(item["embedding"], dimensions)
            batch_vecs.append(vec)

        # Atomic checkpoint after EVERY successful batch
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
                "model_id": cfg["model_id"],
                "dimensions": int(vec.shape[0]),
            }

        index["model_id"] = cfg["model_id"]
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
                "source": "live",
                "latency_ms": latency_ms,
                "success": True,
                "http_status": last_status,
            }
        )

    return np.vstack([r for r in results if r is not None]).astype(np.float32)
