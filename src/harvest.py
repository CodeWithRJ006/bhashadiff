"""Phase 1 dataset preparation, Param 2 harvest, cache integrity check, and offline sanity eval.

Follows all Phase 1 hard rules:
- Never fabricates embeddings, API responses, or benchmark metrics.
- Enforces the 17:58 IST cutoff and incomplete-config checks via `src.core.embedder`.
- Preserves any previously cached vectors atomically.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.embedder import (
    AUDIT_LOG_PATH,
    CACHE_DIR,
    INDEX_PATH,
    VECTORS_PATH,
    ApiCutoffError,
    ConfigIncompleteError,
    EmbedderError,
    embed,
    make_cache_key,
    sha256_text,
)

IST = ZoneInfo("Asia/Kolkata")
DATA_DIR = PROJECT_ROOT / "data"
PARALLEL_PATH = DATA_DIR / "parallel_en_hi_te.jsonl"
SOURCES_PATH = DATA_DIR / "sources.json"


def prepare_in22_dataset() -> dict[str, Any]:
    """Load mteb/IN22-Gen, validate EN/HI/TE triples, and persist JSONL + sources.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("mteb/IN22-Gen", split="test")

    total_rows = len(ds)
    valid_records: list[dict[str, Any]] = []
    missing_or_malformed = 0

    for idx, row in enumerate(ds):
        en = row.get("eng_Latn")
        hi = row.get("hin_Deva")
        te = row.get("tel_Telu")
        if (
            not isinstance(en, str)
            or not isinstance(hi, str)
            or not isinstance(te, str)
            or not en.strip()
            or not hi.strip()
            or not te.strip()
        ):
            missing_or_malformed += 1
            continue

        valid_records.append(
            {
                "id": f"in22_gen_test_{idx:04d}",
                "row_index": idx,
                "eng_Latn": en.strip(),
                "hin_Deva": hi.strip(),
                "tel_Telu": te.strip(),
                "dataset": "mteb/IN22-Gen",
                "split": "test",
                "licence": "CC-BY-4.0",
                "languages": ["eng_Latn", "hin_Deva", "tel_Telu"],
            }
        )

    tmp_jsonl = PARALLEL_PATH.with_suffix(".jsonl.tmp")
    with open(tmp_jsonl, "w", encoding="utf-8") as f:
        for rec in valid_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_jsonl.replace(PARALLEL_PATH)

    sources_meta = {
        "primary_dataset": {
            "name": "mteb/IN22-Gen",
            "url": "https://huggingface.co/datasets/mteb/IN22-Gen",
            "split": "test",
            "licence": "CC-BY-4.0",
            "total_rows_inspected": total_rows,
            "valid_en_hi_te_triples": len(valid_records),
            "missing_or_malformed_rows": missing_or_malformed,
            "columns_available": list(ds.column_names),
            "selected_languages": ["eng_Latn", "hin_Deva", "tel_Telu"],
            "prepared_utc": datetime.now(timezone.utc).isoformat(),
        },
        "diagnostics": {
            "negation_pairs": "data/negation_pairs.json (authored_by_coding_assistant_unverified for HI/TE)",
            "value_pairs": "data/value_pairs.json (authored_by_coding_assistant_unverified for HI/TE)",
        },
    }
    SOURCES_PATH.write_text(json.dumps(sources_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return sources_meta["primary_dataset"]


def ensure_cache_skeleton() -> None:
    """Ensure cache/, cache/index.json, and model_calls.jsonl exist."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not INDEX_PATH.is_file():
        INDEX_PATH.write_text(
            json.dumps({"model_id": None, "dimensions": None, "entries": {}}, indent=2),
            encoding="utf-8",
        )
    if not AUDIT_LOG_PATH.is_file():
        AUDIT_LOG_PATH.write_text("", encoding="utf-8")


def harvest_priority_a(max_triples: int = 1024, batch_size: int = 16, use_local: bool = False) -> dict[str, Any]:
    """Attempt Priority A embedding harvest for EN, HI, TE parallel triples."""
    ensure_cache_skeleton()
    records = [json.loads(line) for line in PARALLEL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    subset = records[:max_triples]

    embed_fn = embed
    if use_local:
        from src.core.local_embedder import embed_local
        embed_fn = embed_local

    status: dict[str, Any] = {
        "inference_source": "local_official_weights" if use_local else "event_api",
        "attempted_triples": len(subset),
        "en_cached": 0,
        "hi_cached": 0,
        "te_cached": 0,
        "halted_reason": None,
    }

    lang_map = [("eng_Latn", "en"), ("hin_Deva", "hi"), ("tel_Telu", "te")]
    for col, short in lang_map:
        texts = [r[col] for r in subset]
        try:
            vecs = embed_fn(texts, purpose=f"harvest_in22_{short}", dimensions=None, batch_size=batch_size)
            out_npy = CACHE_DIR / f"embeddings_{short}.npy"
            tmp_npy = out_npy.with_name(out_npy.name + ".tmp")
            with open(tmp_npy, "wb") as f:
                np.save(f, vecs.astype(np.float32, copy=False))
            tmp_npy.replace(out_npy)
            status[f"{short}_cached"] = int(vecs.shape[0])
        except Exception as exc:
            status["halted_reason"] = f"{type(exc).__name__}: {exc}"
            break

    # Embed diagnostic pairs only after core IN22-Gen harvest completes
    if status["halted_reason"] is None:
        diag_texts: list[str] = []
        for diag_file in ("negation_pairs.json", "value_pairs.json"):
            dp = DATA_DIR / diag_file
            if dp.is_file():
                djson = json.loads(dp.read_text(encoding="utf-8"))
                for pair in djson.get("pairs", []):
                    for k in ("en_a", "en_b", "hi_a", "hi_b", "te_a", "te_b"):
                        if k in pair and isinstance(pair[k], str) and pair[k].strip():
                            diag_texts.append(pair[k].strip())
        if diag_texts:
            embed_fn(diag_texts, purpose="harvest_diagnostics", dimensions=None, batch_size=batch_size)
            status["diagnostics_cached"] = len(diag_texts)

    return status


def verify_cache_integrity() -> dict[str, Any]:
    """Verify cache/index.json and saved vectors without network access."""
    if not INDEX_PATH.is_file():
        return {"ok": False, "reason": "cache/index.json missing", "total_entries": 0}

    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    entries = index.get("entries", {})
    if not entries:
        return {
            "ok": True,
            "total_entries": 0,
            "note": "Cache is empty (0 vectors stored).",
        }

    if not VECTORS_PATH.is_file():
        return {"ok": False, "reason": "cache/vectors.npy missing despite non-empty index", "total_entries": len(entries)}

    vecs = np.load(VECTORS_PATH, allow_pickle=False)
    expected_dim = index.get("dimensions")
    seen_hashes: dict[str, str] = {}

    for key, meta in entries.items():
        row = int(meta["row"])
        if row < 0 or row >= len(vecs):
            return {"ok": False, "reason": f"Out-of-bounds row {row} for key {key}"}
        v = vecs[row]
        if expected_dim is not None and v.shape[0] != expected_dim:
            return {"ok": False, "reason": f"Dimension mismatch at row {row}: {v.shape[0]} != {expected_dim}"}
        if not np.all(np.isfinite(v)):
            return {"ok": False, "reason": f"Non-finite values at row {row}"}
        norm = float(np.linalg.norm(v))
        if abs(norm - 1.0) > 1e-3:
            return {"ok": False, "reason": f"Non-unit norm {norm:.6f} at row {row}"}
        thash = meta.get("text_hash", "")
        if key in seen_hashes and seen_hashes[key] != thash:
            return {"ok": False, "reason": f"Duplicate cache key {key} with differing text_hash"}
        seen_hashes[key] = thash

    return {
        "ok": True,
        "total_entries": len(entries),
        "vector_shape": list(vecs.shape),
        "dimensions": expected_dim,
    }


def run_offline_sanity_eval(max_queries: int = 200) -> dict[str, Any]:
    """Run offline EN->HI and EN->TE retrieval evaluation on cached vectors only."""
    en_path = CACHE_DIR / "embeddings_en.npy"
    hi_path = CACHE_DIR / "embeddings_hi.npy"
    te_path = CACHE_DIR / "embeddings_te.npy"

    if not (en_path.is_file() and hi_path.is_file() and te_path.is_file()):
        return {
            "status": "skipped_no_cached_vectors",
            "queries": 0,
            "en_to_hi": None,
            "en_to_te": None,
        }

    en_vecs = np.load(en_path, allow_pickle=False)
    hi_vecs = np.load(hi_path, allow_pickle=False)
    te_vecs = np.load(te_path, allow_pickle=False)

    n = min(max_queries, len(en_vecs), len(hi_vecs), len(te_vecs))
    if n == 0:
        return {"status": "skipped_zero_vectors", "queries": 0, "en_to_hi": None, "en_to_te": None}

    def eval_direction(q: np.ndarray, c: np.ndarray) -> dict[str, Any]:
        sims = q[:n] @ c[:n].T
        ranks = np.argsort(-sims, axis=1)
        r1 = 0
        r5 = 0
        mrr_sum = 0.0
        for i in range(n):
            pos = int(np.where(ranks[i] == i)[0][0]) + 1
            if pos == 1:
                r1 += 1
            if pos <= 5:
                r5 += 1
            mrr_sum += 1.0 / pos
        return {
            "queries": n,
            "candidate_pool": n,
            "recall_at_1": round(r1 / n, 4),
            "recall_at_5": round(r5 / n, 4),
            "mrr": round(mrr_sum / n, 4),
        }

    return {
        "status": "completed",
        "queries": n,
        "en_to_hi": eval_direction(en_vecs, hi_vecs),
        "en_to_te": eval_direction(en_vecs, te_vecs),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="Use local official Param2-Embedding-1.4B weights")
    parser.add_argument("--max-triples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    prep = prepare_in22_dataset()
    print("DATASET_PREP:", json.dumps(prep, indent=2))
    harvest_status = harvest_priority_a(max_triples=args.max_triples, batch_size=args.batch_size, use_local=args.local)
    print("HARVEST_STATUS:", json.dumps(harvest_status, indent=2))
    integrity = verify_cache_integrity()
    print("CACHE_INTEGRITY:", json.dumps(integrity, indent=2))
    sanity = run_offline_sanity_eval()
    print("SANITY_EVAL:", json.dumps(sanity, indent=2))
