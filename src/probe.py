"""Initial Param 2 API probe (5 parallel EN-HI-TE triples).

Respects the 17:58 IST cutoff and incomplete-config guards in `src.core.embedder`.
Never fabricates probe results.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.embedder import ApiCutoffError, ConfigIncompleteError, EmbedderError, embed

PARALLEL_PATH = PROJECT_ROOT / "data" / "parallel_en_hi_te.jsonl"
PROBE_RESULTS_PATH = PROJECT_ROOT / "data" / "probe_results.json"


def load_first_triples(n: int = 5) -> list[dict]:
    if not PARALLEL_PATH.is_file():
        raise FileNotFoundError(f"Missing {PARALLEL_PATH}. Run harvest dataset preparation first.")
    rows: list[dict] = []
    with open(PARALLEL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return rows


def run_probe(use_local: bool = False) -> dict:
    triples = load_first_triples(5)
    texts = []
    for row in triples:
        texts.extend([row["eng_Latn"], row["hin_Deva"], row["tel_Telu"]])

    embed_fn = embed
    source_label = "event_api"
    if use_local:
        from src.core.local_embedder import embed_local
        embed_fn = embed_local
        source_label = "local_official_weights"

    report: dict = {
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "inference_source": source_label,
        "triple_ids": [r["id"] for r in triples],
        "text_count": len(texts),
        "default_probe": None,
        "dimensions_256_probe": None,
    }

    try:
        t0 = time.perf_counter()
        vecs = embed_fn(texts, purpose="initial_probe_default", dimensions=None, batch_size=len(texts))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        norms = np.linalg.norm(vecs, axis=1)
        en_vecs = vecs[0::3]
        hi_vecs = vecs[1::3]
        te_vecs = vecs[2::3]
        en_hi_diag = np.diag(en_vecs @ hi_vecs.T)
        en_te_diag = np.diag(en_vecs @ te_vecs.T)
        report["default_probe"] = {
            "status": "success",
            "shape": list(vecs.shape),
            "expected_default_dim": 2048,
            "dim_matches_2048": int(vecs.shape[1]) == 2048,
            "min_norm": float(norms.min()),
            "max_norm": float(norms.max()),
            "en_hi_mean_diag_cos": round(float(en_hi_diag.mean()), 4),
            "en_te_mean_diag_cos": round(float(en_te_diag.mean()), 4),
            "latency_ms": latency_ms,
            "batching_succeeded": True,
        }
    except Exception as exc:
        report["default_probe"] = {
            "status": "blocked_or_failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        PROBE_RESULTS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report

    # Attempt dimensions=256 once only if default succeeded
    try:
        t0 = time.perf_counter()
        vecs_256 = embed_fn(texts[:3], purpose="initial_probe_dim256", dimensions=256, batch_size=3)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        report["dimensions_256_probe"] = {
            "status": "supported",
            "shape": list(vecs_256.shape),
            "latency_ms": latency_ms,
        }
    except Exception as exc:
        report["dimensions_256_probe"] = {
            "status": "rejected_or_blocked",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

    PROBE_RESULTS_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    use_local = "--local" in sys.argv
    result = run_probe(use_local=use_local)
    print(json.dumps(result, indent=2, ensure_ascii=False))
