"""Threshold calibration on the 200-sample development partition ONLY.

Never touches the 824-sample held-out test partition.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.core.aligner import DEFAULT_THRESHOLDS, compute_similarity_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "cache"
EVAL_DIR = PROJECT_ROOT / "evaluation"
THRESHOLDS_PATH = EVAL_DIR / "thresholds.json"
SPLITS_PATH = EVAL_DIR / "splits.json"
PARALLEL_PATH = PROJECT_ROOT / "data" / "parallel_en_hi_te.jsonl"


def _load_dev_pairs() -> list[tuple[np.ndarray, np.ndarray]]:
    en_p = CACHE_DIR / "embeddings_en.npy"
    hi_p = CACHE_DIR / "embeddings_hi.npy"
    te_p = CACHE_DIR / "embeddings_te.npy"
    if not (en_p.is_file() and hi_p.is_file() and SPLITS_PATH.is_file() and PARALLEL_PATH.is_file()):
        return []

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    dev_ids = set(splits.get("dev_ids", []))
    rows = [json.loads(l) for l in PARALLEL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_idx = [i for i, r in enumerate(rows) if r["id"] in dev_ids]

    en = np.load(en_p, allow_pickle=False)
    hi = np.load(hi_p, allow_pickle=False)
    n_avail = min(len(en), len(hi))
    dev_idx = [i for i in dev_idx if i < n_avail]
    if not dev_idx:
        return []

    pairs = [(en[dev_idx].astype(np.float32), hi[dev_idx].astype(np.float32))]
    if te_p.is_file():
        te = np.load(te_p, allow_pickle=False)
        te_idx = [i for i in dev_idx if i < len(te)]
        if te_idx:
            pairs.append((en[te_idx].astype(np.float32), te[te_idx].astype(np.float32)))
    return pairs


def calibrate_thresholds(
    dev_source_vecs: np.ndarray | None = None,
    dev_target_vecs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Tune match/low-similarity thresholds on dev parallel vectors without touching test."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    if dev_source_vecs is not None and dev_target_vecs is not None:
        pair_mats = [(dev_source_vecs, dev_target_vecs)] if len(dev_source_vecs) > 0 else []
    else:
        pair_mats = _load_dev_pairs()

    if not pair_mats:
        payload = {
            "calibration_status": "uncalibrated_default_pending_param2_cache",
            "reason": "0 cached Param 2 development vectors available; no threshold sweep executed.",
            "dev_pairs_used": 0,
            "thresholds": DEFAULT_THRESHOLDS,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
        }
        THRESHOLDS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    pos_list = []
    neg_list = []
    for src_v, tgt_v in pair_mats:
        sim = compute_similarity_matrix(src_v, tgt_v)
        n = sim.shape[0]
        pos_list.append(np.diag(sim))
        mask = ~np.eye(n, dtype=bool)
        neg_list.append(np.max(np.where(mask, sim, -1.0), axis=1))

    pos_scores = np.concatenate(pos_list)
    neg_scores = np.concatenate(neg_list)
    n_total = len(pos_scores)

    best_f1 = -1.0
    best_th = DEFAULT_THRESHOLDS["match_threshold"]
    for th in np.linspace(0.30, 0.90, 61):
        tp = int(np.sum(pos_scores >= th))
        fp = int(np.sum(neg_scores >= th))
        fn = int(np.sum(pos_scores < th))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(round(float(th), 4))

    low_th = float(round(max(0.25, best_th - 0.15), 4))
    tuned = {
        "match_threshold": best_th,
        "low_similarity_threshold": low_th,
        "ambiguity_margin": DEFAULT_THRESHOLDS["ambiguity_margin"],
    }
    payload = {
        "calibration_status": "calibrated_on_dev_partition",
        "dev_pairs_used": int(n_total),
        "dev_best_f1": round(best_f1, 4),
        "dev_pos_mean_sim": round(float(np.mean(pos_scores)), 4),
        "dev_neg_max_mean_sim": round(float(np.mean(neg_scores)), 4),
        "thresholds": tuned,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    THRESHOLDS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = calibrate_thresholds()
    print(json.dumps(result, indent=2))
