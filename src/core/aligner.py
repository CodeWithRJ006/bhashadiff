"""Frozen cosine mutual-nearest-neighbour clause alignment engine.

Frozen configuration:
- ALIGN_MODE = "cosine"
- Uses mutual-nearest-neighbour matching on L2-normalized Param 2 embeddings.
- No Needleman-Wunsch, no dynamic-programming alignment, no additional AI models.
- Similarity scores are NOT calibrated probabilities of translation correctness.
- Unmatched clauses are candidate discrepancies, NEVER proven legal omissions.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

ALIGN_MODE = "cosine"

VALID_STATUSES = (
    "MATCH_CANDIDATE",
    "AMBIGUOUS_MATCH",
    "LOW_SIMILARITY",
    "NO_CONFIDENT_COUNTERPART",
    "POSSIBLE_ORDER_ANOMALY",
)

DEFAULT_THRESHOLDS: dict[str, float] = {
    "match_threshold": 0.55,
    "low_similarity_threshold": 0.35,
    "ambiguity_margin": 0.04,
}


@dataclass
class ClauseMatch:
    source_index: int
    source_text: str
    target_index: int | None
    target_text: str | None
    cosine_similarity: float
    second_best_similarity: float
    margin: float
    is_mutual_nearest: bool
    status: str
    suspicion_rank_score: float  # 1 - best_similarity (ranking heuristic only, not probability)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ensure_l2_normalized(vectors: np.ndarray) -> np.ndarray:
    """Validate finite vectors and L2-normalize rows to unit norm."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D vector matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector matrix contains NaN or Inf")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Vector matrix contains zero-norm row")
    return (arr / norms).astype(np.float32)


def compute_similarity_matrix(source_vecs: np.ndarray, target_vecs: np.ndarray) -> np.ndarray:
    """Compute S = A @ B.T over L2-normalized embedding matrices."""
    a = ensure_l2_normalized(source_vecs)
    b = ensure_l2_normalized(target_vecs)
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Dimension mismatch: source {a.shape[1]} != target {b.shape[1]}")
    return (a @ b.T).astype(np.float32)


def align_clauses(
    source_texts: list[str],
    target_texts: list[str],
    source_vecs: np.ndarray,
    target_vecs: np.ndarray,
    thresholds: dict[str, float] | None = None,
    *,
    is_sequence: bool = False,
) -> dict[str, Any]:
    """Perform mutual-nearest-neighbour cosine matching between source and target clauses."""
    if len(source_texts) != len(source_vecs):
        raise ValueError("source_texts and source_vecs length mismatch")
    if len(target_texts) != len(target_vecs):
        raise ValueError("target_texts and target_vecs length mismatch")

    cfg = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    match_th = float(cfg["match_threshold"])
    low_th = float(cfg["low_similarity_threshold"])
    amb_margin = float(cfg["ambiguity_margin"])

    sim_matrix = compute_similarity_matrix(source_vecs, target_vecs)
    n_src, n_tgt = sim_matrix.shape

    row_best_idx = np.argmax(sim_matrix, axis=1)
    col_best_idx = np.argmax(sim_matrix, axis=0)

    matches: list[ClauseMatch] = []
    matched_target_indices: set[int] = set()
    prev_mutual_target_idx = -1

    for i in range(n_src):
        row_sims = sim_matrix[i]
        best_j = int(row_best_idx[i])
        best_sim = float(row_sims[best_j])

        if n_tgt > 1:
            sorted_sims = np.sort(row_sims)[::-1]
            second_sim = float(sorted_sims[1])
        else:
            second_sim = 0.0
        margin = best_sim - second_sim
        is_mutual = int(col_best_idx[best_j]) == i

        if best_sim < low_th or not is_mutual:
            if best_sim < low_th:
                status = "NO_CONFIDENT_COUNTERPART" if not is_mutual else "LOW_SIMILARITY"
            else:
                status = "NO_CONFIDENT_COUNTERPART"
            assigned_j: int | None = best_j if is_mutual else None
            assigned_text: str | None = target_texts[best_j] if is_mutual else None
        elif best_sim < match_th:
            status = "LOW_SIMILARITY"
            assigned_j = best_j
            assigned_text = target_texts[best_j]
        elif n_tgt > 1 and margin < amb_margin:
            status = "AMBIGUOUS_MATCH"
            assigned_j = best_j
            assigned_text = target_texts[best_j]
        else:
            status = "MATCH_CANDIDATE"
            assigned_j = best_j
            assigned_text = target_texts[best_j]

        if is_mutual and status in {"MATCH_CANDIDATE", "AMBIGUOUS_MATCH", "LOW_SIMILARITY"}:
            matched_target_indices.add(best_j)
            if is_sequence and best_j < prev_mutual_target_idx and status == "MATCH_CANDIDATE":
                status = "POSSIBLE_ORDER_ANOMALY"
            if best_j > prev_mutual_target_idx:
                prev_mutual_target_idx = best_j

        matches.append(
            ClauseMatch(
                source_index=i,
                source_text=source_texts[i],
                target_index=assigned_j,
                target_text=assigned_text,
                cosine_similarity=round(best_sim, 6),
                second_best_similarity=round(second_sim, 6),
                margin=round(margin, 6),
                is_mutual_nearest=is_mutual,
                status=status,
                suspicion_rank_score=round(1.0 - best_sim, 6),
            )
        )

    unmatched_targets = [
        {
            "target_index": j,
            "target_text": target_texts[j],
            "best_source_index": int(col_best_idx[j]),
            "best_cosine_similarity": round(float(sim_matrix[int(col_best_idx[j]), j]), 6),
            "note": "Candidate addition / unmatched target clause (not a proven legal insertion).",
        }
        for j in range(n_tgt)
        if j not in matched_target_indices
    ]

    return {
        "align_mode": ALIGN_MODE,
        "thresholds_used": cfg,
        "disclaimer": (
            "These are candidate discrepancies, not verified translation errors. "
            "Cosine similarity is not a probability of correct translation, and "
            "suspicion_rank_score (1 - best_similarity) is a ranking heuristic only."
        ),
        "similarity_matrix": sim_matrix.tolist(),
        "matches": [m.to_dict() for m in matches],
        "unmatched_target_candidates": unmatched_targets,
    }
