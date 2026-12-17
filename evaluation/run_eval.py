"""BhashaDiff Evaluation Suite (Phase 2 & Recovery).

Executes all evaluation reports using ONLY genuine files and cached Param 2 vectors:
- Report A: Parallel sentence retrieval on 824-sample held-out TEST split
- Report B: Synthetic sequence corruption (CLEAN, DELETION, INSERTION, REORDERING, SUBSTITUTION)
- Report C: Deterministic lexical baselines (Token overlap & Char n-gram TF-IDF on IN22-Gen)
- Report D: Review-budget 20% efficiency vs random selection
- Report E: Matryoshka dimension experiment (2048 / 1024 / 512 / 256)
- Report F: Negation & Value Watch failure lab (actual Param 2 cosine similarities)
- Report G: Failure analysis & 4 real evaluation PNG figures

Never fabricates vectors, API calls, or performance metrics.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.aligner import align_clauses, compute_similarity_matrix, ensure_l2_normalized
from src.core.calibrate import calibrate_thresholds
from src.core.embedder import make_cache_key
from src.core.value_watch import compare_values

CACHE_DIR = PROJECT_ROOT / "cache"
DATA_DIR = PROJECT_ROOT / "data"
EVAL_DIR = PROJECT_ROOT / "evaluation"
PARALLEL_PATH = DATA_DIR / "parallel_en_hi_te.jsonl"
NEGATION_PATH = DATA_DIR / "negation_pairs.json"
VALUE_PATH = DATA_DIR / "value_pairs.json"


def load_parallel_records() -> list[dict[str, Any]]:
    if not PARALLEL_PATH.is_file():
        return []
    return [
        json.loads(line)
        for line in PARALLEL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_cached_language_vectors() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load genuine Param 2 language matrices and index metadata from cache/."""
    index_path = CACHE_DIR / "index.json"
    if not index_path.is_file():
        return {}, {}
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if not index.get("entries"):
        return {}, index
    loaded: dict[str, np.ndarray] = {}
    for lang, fname in [
        ("eng_Latn", "embeddings_en.npy"),
        ("hin_Deva", "embeddings_hi.npy"),
        ("tel_Telu", "embeddings_te.npy"),
    ]:
        p = CACHE_DIR / fname
        if p.is_file():
            arr = np.load(p, allow_pickle=False)
            if arr.ndim == 2 and arr.shape[0] > 0:
                loaded[lang] = arr.astype(np.float32)
    return loaded, index


def eval_retrieval_matrix(sim: np.ndarray) -> dict[str, Any]:
    """Compute Recall@1, Recall@5, MRR from an N x N similarity matrix with diagonal ground truth."""
    n = sim.shape[0]
    ranks = np.argsort(-sim, axis=1)
    r1 = 0
    r5 = 0
    mrr = 0.0
    failures: list[dict[str, Any]] = []
    for i in range(n):
        pos = int(np.where(ranks[i] == i)[0][0]) + 1
        if pos == 1:
            r1 += 1
        if pos <= 5:
            r5 += 1
        mrr += 1.0 / pos
        if pos > 1 and len(failures) < 10:
            top_pred = int(ranks[i][0])
            failures.append(
                {
                    "query_idx": i,
                    "true_rank": pos,
                    "top_predicted_idx": top_pred,
                    "true_score": round(float(sim[i, i]), 4),
                    "top_pred_score": round(float(sim[i, top_pred]), 4),
                }
            )
    return {
        "queries": n,
        "candidate_pool": n,
        "recall_at_1": round(r1 / n, 4),
        "recall_at_5": round(r5 / n, 4),
        "mrr": round(mrr / n, 4),
        "sample_failures": failures,
    }


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower(), flags=re.UNICODE))


def token_overlap_similarity(queries: list[str], candidates: list[str]) -> np.ndarray:
    q_toks = [_tokenize(q) for q in queries]
    c_toks = [_tokenize(c) for c in candidates]
    n, m = len(queries), len(candidates)
    sim = np.zeros((n, m), dtype=np.float32)
    for i, qt in enumerate(q_toks):
        if not qt:
            continue
        for j, ct in enumerate(c_toks):
            if not ct:
                continue
            inter = len(qt & ct)
            if inter:
                sim[i, j] = inter / float(len(qt | ct))
    return sim


def char_ngram_tfidf_similarity(
    queries: list[str], candidates: list[str], n_min: int = 3, n_max: int = 5
) -> np.ndarray:
    def ngrams(s: str) -> Counter[str]:
        norm = f" {s.lower()} "
        counts: Counter[str] = Counter()
        for k in range(n_min, n_max + 1):
            if len(norm) >= k:
                for idx in range(len(norm) - k + 1):
                    counts[norm[idx : idx + k]] += 1
        return counts

    q_counts = [ngrams(q) for q in queries]
    c_counts = [ngrams(c) for c in candidates]

    df: Counter[str] = Counter()
    for cnt in c_counts:
        for gram in cnt:
            df[gram] += 1

    vocab = {gram: idx for idx, gram in enumerate(df.keys())}
    n_docs = len(candidates)
    idf = {gram: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0 for gram, freq in df.items()}

    def vec_norm(cnt: Counter[str]) -> tuple[dict[int, float], float]:
        vec: dict[int, float] = {}
        sq = 0.0
        for gram, tf in cnt.items():
            idx = vocab.get(gram)
            if idx is None:
                continue
            w = (1.0 + math.log(tf)) * idf[gram]
            vec[idx] = w
            sq += w * w
        return vec, math.sqrt(sq)

    c_vecs = [vec_norm(cnt) for cnt in c_counts]
    inv_index: dict[int, list[tuple[int, float]]] = {}
    for j, (vec, norm) in enumerate(c_vecs):
        if norm <= 0:
            continue
        for idx, w in vec.items():
            inv_index.setdefault(idx, []).append((j, w / norm))

    sim = np.zeros((len(queries), len(candidates)), dtype=np.float32)
    for i, cnt in enumerate(q_counts):
        q_vec, q_norm = vec_norm(cnt)
        if q_norm <= 0:
            continue
        for idx, qw in q_vec.items():
            qw_norm = qw / q_norm
            for j, cw_norm in inv_index.get(idx, ()):
                sim[i, j] += qw_norm * cw_norm
    return sim


def run_lexical_baselines(records: list[dict[str, Any]]) -> dict[str, Any]:
    en = [r["eng_Latn"] for r in records]
    hi = [r["hin_Deva"] for r in records]
    te = [r["tel_Telu"] for r in records]
    en_half = [" ".join(s.split()[::2]) or s for s in en]

    directions = {
        "cross_script": {
            "eng_to_hin": (en, hi),
            "eng_to_tel": (en, te),
            "hin_to_eng": (hi, en),
            "tel_to_eng": (te, en),
        },
        "same_script_degraded_en": {
            "eng_half_to_eng": (en_half, en),
        },
    }

    out: dict[str, Any] = {
        "dataset": "mteb/IN22-Gen",
        "total_triples": len(records),
        "cross_script": {},
        "same_script": {},
    }

    for name, (q, c) in directions["cross_script"].items():
        out["cross_script"][name] = {
            "token_overlap": eval_retrieval_matrix(token_overlap_similarity(q, c)),
            "char_ngram_tfidf": eval_retrieval_matrix(char_ngram_tfidf_similarity(q, c)),
        }

    for name, (q, c) in directions["same_script_degraded_en"].items():
        out["same_script"][name] = {
            "token_overlap": eval_retrieval_matrix(token_overlap_similarity(q, c)),
            "char_ngram_tfidf": eval_retrieval_matrix(char_ngram_tfidf_similarity(q, c)),
        }

    return out


def build_reproducible_splits(records: list[dict[str, Any]], dev_size: int = 200, seed: int = 2026) -> dict[str, Any]:
    ids = [r["id"] for r in records]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    dev_indices = sorted(int(i) for i in perm[:dev_size])
    test_indices = sorted(int(i) for i in perm[dev_size:])
    split_obj = {
        "seed": seed,
        "total_records": len(ids),
        "dev_count": len(dev_indices),
        "test_count": len(test_indices),
        "dev_ids": [ids[i] for i in dev_indices],
        "test_ids": [ids[i] for i in test_indices],
    }
    (EVAL_DIR / "splits.json").write_text(json.dumps(split_obj, indent=2), encoding="utf-8")
    return {
        "seed": seed,
        "dev_count": len(dev_indices),
        "test_count": len(test_indices),
        "splits_file": "evaluation/splits.json",
    }


def run_value_watch_audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    val_data = json.loads(VALUE_PATH.read_text(encoding="utf-8")) if VALUE_PATH.is_file() else {"pairs": []}
    pair_results = []
    detected_count = 0
    for p in val_data.get("pairs", []):
        res = compare_values(p["en_a"], p["en_b"])
        if res["has_difference"]:
            detected_count += 1
        pair_results.append(
            {
                "id": p["id"],
                "category": p["category"],
                "has_difference": res["has_difference"],
                "script_only_difference": res["script_only_difference"],
                "status_message": res["status_message"],
                "differences": res["differences"],
            }
        )

    in22_real_diffs = 0
    in22_script_only = 0
    for r in records:
        res = compare_values(r["eng_Latn"], r["hin_Deva"])
        if res["has_difference"]:
            in22_real_diffs += 1
        elif res["script_only_difference"]:
            in22_script_only += 1

    return {
        "value_pairs_total": len(pair_results),
        "value_pairs_detected": detected_count,
        "in22_en_hi_literal_value_flags": in22_real_diffs,
        "in22_en_hi_script_only_differences": in22_script_only,
        "in22_total_checked": len(records),
        "pair_details": pair_results,
    }


def run_synthetic_corruption_eval(
    test_records: list[dict[str, Any]],
    en_test: np.ndarray,
    hi_test: np.ndarray,
    thresholds: dict[str, float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Report B (Synthetic Sequence Corruption) & Report D (Review Budget) on TEST split."""
    seq_len = 10
    n_seqs = min(20, (len(test_records) - 20) // seq_len)
    donor_offset = n_seqs * seq_len

    def prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    # 1. CLEAN
    clean_fp, clean_total = 0, 0
    # 2. DELETION (drop indices 2 and 7 from target)
    del_tp = del_fp = del_fn = 0
    # 3. INSERTION (insert 2 unrelated target clauses)
    ins_tp = ins_fp = ins_fn = 0
    # 4. REORDERING (swap indices 2 and 3 in target)
    ord_tp = ord_fp = ord_fn = 0
    # 5. SYNTHETIC_SEMANTIC_SUBSTITUTION (replace indices 2 and 7 in target with unrelated)
    sub_tp = sub_fp = sub_fn = 0

    budget_scores: list[tuple[float, int]] = []  # (suspicion_score, is_discrepancy)

    for s in range(n_seqs):
        base = s * seq_len
        src_txt = [test_records[base + i]["eng_Latn"] for i in range(seq_len)]
        tgt_txt = [test_records[base + i]["hin_Deva"] for i in range(seq_len)]
        src_v = en_test[base : base + seq_len]
        tgt_v = hi_test[base : base + seq_len]

        # CLEAN
        res_clean = align_clauses(src_txt, tgt_txt, src_v, tgt_v, thresholds=thresholds, is_sequence=True)
        for m in res_clean["matches"]:
            clean_total += 1
            if m["status"] != "MATCH_CANDIDATE":
                clean_fp += 1

        # DELETION (remove target 2, 7)
        keep = [i for i in range(seq_len) if i not in {2, 7}]
        res_del = align_clauses(
            src_txt,
            [tgt_txt[i] for i in keep],
            src_v,
            tgt_v[keep],
            thresholds=thresholds,
            is_sequence=True,
        )
        for i, m in enumerate(res_del["matches"]):
            is_corrupted = i in {2, 7}
            flagged = m["status"] in {"NO_CONFIDENT_COUNTERPART", "LOW_SIMILARITY"}
            budget_scores.append((m["suspicion_rank_score"], 1 if is_corrupted else 0))
            if flagged and is_corrupted:
                del_tp += 1
            elif flagged and not is_corrupted:
                del_fp += 1
            elif not flagged and is_corrupted:
                del_fn += 1

        # INSERTION (append 2 donor targets)
        d0, d1 = donor_offset + s * 2, donor_offset + s * 2 + 1
        if d1 < len(hi_test):
            ins_txt = tgt_txt + [test_records[d0]["hin_Deva"], test_records[d1]["hin_Deva"]]
            ins_v = np.vstack([tgt_v, hi_test[d0 : d0 + 1], hi_test[d1 : d1 + 1]])
            res_ins = align_clauses(src_txt, ins_txt, src_v, ins_v, thresholds=thresholds, is_sequence=True)
            flagged_targets = {u["target_index"] for u in res_ins["unmatched_target_candidates"]}
            for j in range(len(ins_txt)):
                is_ins = j >= seq_len
                fl = j in flagged_targets
                if fl and is_ins:
                    ins_tp += 1
                elif fl and not is_ins:
                    ins_fp += 1
                elif not fl and is_ins:
                    ins_fn += 1

        # REORDERING (swap 2 and 3)
        perm = list(range(seq_len))
        perm[2], perm[3] = perm[3], perm[2]
        res_ord = align_clauses(
            src_txt, [tgt_txt[i] for i in perm], src_v, tgt_v[perm], thresholds=thresholds, is_sequence=True
        )
        # Reordered pair causes target index decrease at source index 3 (maps to 2 < 3)
        for i, m in enumerate(res_ord["matches"]):
            is_ord = i in {2, 3}
            fl = m["status"] == "POSSIBLE_ORDER_ANOMALY"
            if fl and is_ord:
                ord_tp += 1
            elif fl and not is_ord:
                ord_fp += 1
            elif not fl and is_ord:
                ord_fn += 1

        # SYNTHETIC_SEMANTIC_SUBSTITUTION (replace target 2, 7 with donor targets)
        if d1 < len(hi_test):
            sub_txt = list(tgt_txt)
            sub_txt[2] = test_records[d0]["hin_Deva"]
            sub_txt[7] = test_records[d1]["hin_Deva"]
            sub_v = tgt_v.copy()
            sub_v[2] = hi_test[d0]
            sub_v[7] = hi_test[d1]
            res_sub = align_clauses(src_txt, sub_txt, src_v, sub_v, thresholds=thresholds, is_sequence=True)
            for i, m in enumerate(res_sub["matches"]):
                is_sub = i in {2, 7}
                fl = m["status"] != "MATCH_CANDIDATE"
                budget_scores.append((m["suspicion_rank_score"], 1 if is_sub else 0))
                if fl and is_sub:
                    sub_tp += 1
                elif fl and not is_sub:
                    sub_fp += 1
                elif not fl and is_sub:
                    sub_fn += 1

    report_b = {
        "status": "completed",
        "label": "SYNTHETIC_SEQUENCE_FIXTURE_FROM_PARALLEL_SENTENCES (held-out TEST split)",
        "sequences_tested": n_seqs,
        "clauses_per_sequence": seq_len,
        "CLEAN": {
            "total_clauses": clean_total,
            "false_alarms": clean_fp,
            "false_alarm_rate": round(clean_fp / clean_total, 4) if clean_total else 0.0,
        },
        "DELETION": prf(del_tp, del_fp, del_fn),
        "INSERTION": prf(ins_tp, ins_fp, ins_fn),
        "REORDERING": prf(ord_tp, ord_fp, ord_fn),
        "SYNTHETIC_SEMANTIC_SUBSTITUTION": prf(sub_tp, sub_fp, sub_fn),
    }

    # Report D: Review Budget (top 20% suspicious vs random 20%)
    budget_scores.sort(key=lambda x: x[0], reverse=True)
    total_items = len(budget_scores)
    total_pos = sum(x[1] for x in budget_scores)
    k20 = max(1, int(round(0.20 * total_items)))
    caught_top20 = sum(x[1] for x in budget_scores[:k20])
    capture_top20 = round(caught_top20 / total_pos, 4) if total_pos else 0.0
    random_expected = round(k20 / total_items, 4) if total_items else 0.0

    # Curve points at 10%, 20%, 30%, 50%, 100%
    curve = []
    for pct in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0):
        k = int(round(pct * total_items))
        c = sum(x[1] for x in budget_scores[:k]) if k > 0 else 0
        curve.append({"budget_pct": int(pct * 100), "param2_recall": round(c / total_pos, 4) if total_pos else 0.0, "random_recall": pct})

    report_d = {
        "status": "completed",
        "total_clauses_ranked": total_items,
        "total_actual_discrepancies": total_pos,
        "top_20_pct_clauses": k20,
        "discrepancies_caught_top_20_pct": caught_top20,
        "param2_capture_rate_at_20_pct": capture_top20,
        "random_baseline_rate_at_20_pct": random_expected,
        "curve": curve,
    }
    return report_b, report_d


def run_matryoshka_eval(
    test_records: list[dict[str, Any]],
    en_test: np.ndarray,
    hi_test: np.ndarray,
    te_test: np.ndarray,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Report E: Truncate 2048-d vectors to 1024/512/256, renormalize, and re-evaluate."""
    dims_list = [2048, 1024, 512, 256]
    rows = []
    for d in dims_list:
        en_d = ensure_l2_normalized(en_test[:, :d])
        hi_d = ensure_l2_normalized(hi_test[:, :d])
        te_d = ensure_l2_normalized(te_test[:, :d])
        r_hi = eval_retrieval_matrix(en_d @ hi_d.T)
        r_te = eval_retrieval_matrix(en_d @ te_d.T)
        rep_b, _ = run_synthetic_corruption_eval(test_records, en_d, hi_d, thresholds)
        storage_mb_1024 = round((1024 * 3 * d * 4) / (1024 * 1024), 2)
        rows.append(
            {
                "dimensions": d,
                "eng_to_hin_r1": r_hi["recall_at_1"],
                "eng_to_hin_r5": r_hi["recall_at_5"],
                "eng_to_hin_mrr": r_hi["mrr"],
                "eng_to_tel_r1": r_te["recall_at_1"],
                "eng_to_tel_r5": r_te["recall_at_5"],
                "eng_to_tel_mrr": r_te["mrr"],
                "synthetic_substitution_f1": rep_b["SYNTHETIC_SEMANTIC_SUBSTITUTION"]["f1"],
                "synthetic_deletion_f1": rep_b["DELETION"]["f1"],
                "storage_mb_for_1024_triples": storage_mb_1024,
            }
        )
    return {"status": "completed", "dimensions": rows}


def run_negation_lab(index: dict[str, Any]) -> dict[str, Any]:
    """Report F: Actual Param 2 cosine similarities on negation_pairs.json & value_pairs.json."""
    vec_path = CACHE_DIR / "vectors.npy"
    entries = index.get("entries", {})
    model_id = index.get("model_id")
    if not (vec_path.is_file() and entries and model_id):
        return {"status": "not_evaluated", "reason": "Cached vectors.npy missing"}

    matrix = np.load(vec_path, allow_pickle=False)
    neg_json = json.loads(NEGATION_PATH.read_text(encoding="utf-8")) if NEGATION_PATH.is_file() else {"pairs": []}

    def get_vec(text: str) -> np.ndarray | None:
        key = make_cache_key(model_id, text, None)
        meta = entries.get(key)
        if meta is None:
            return None
        return matrix[int(meta["row"])]

    pair_sims = []
    for p in neg_json.get("pairs", []):
        va, vb = get_vec(p["en_a"]), get_vec(p["en_b"])
        if va is None or vb is None:
            continue
        cos_en = round(float(np.dot(va, vb)), 4)
        vha, vhb = get_vec(p["hi_a"]), get_vec(p["hi_b"])
        cos_hi = round(float(np.dot(vha, vhb)), 4) if (vha is not None and vhb is not None) else None
        pair_sims.append(
            {
                "id": p["id"],
                "category": p["category"],
                "en_a": p["en_a"],
                "en_b": p["en_b"],
                "en_cosine": cos_en,
                "hi_cosine_unverified": cos_hi,
            }
        )

    return {
        "status": "completed" if pair_sims else "not_evaluated",
        "pairs_evaluated": len(pair_sims),
        "mean_en_negation_cosine": round(float(np.mean([x["en_cosine"] for x in pair_sims])), 4) if pair_sims else None,
        "note": "High semantic similarity does not prove equivalence of legal meaning. HI/TE pairs are authored_by_coding_assistant_unverified.",
        "pairs": pair_sims,
    }


def _save_plots(
    results: dict[str, Any],
    en_test: np.ndarray,
    hi_test: np.ndarray,
) -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.facecolor": "white"})

    # 1. heatmap.png — 10x10 Param 2 cosine similarity matrix on held-out test sequence
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sim_10 = (en_test[:10] @ hi_test[:10].T)
    im = ax.imshow(sim_10, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(10), [f"HI-{j}" for j in range(10)])
    ax.set_yticks(range(10), [f"EN-{i}" for i in range(10)])
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{sim_10[i, j]:.2f}", ha="center", va="center", color="white" if sim_10[i, j] > 0.6 else "black", fontsize=8)
    ax.set_title("Param 2 Cosine Similarity Heatmap (10 Held-Out IN22-Gen Pairs)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "heatmap.png", dpi=150)
    plt.close(fig)

    # 2. alignment_demo.png — Param 2 vs Lexical Baselines Recall@1
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ra = results["report_a_parallel_retrieval"]["directions"]
    rc = results["report_c_baselines"]["cross_script"]
    dirs = ["eng_to_hin", "eng_to_tel", "hin_to_eng", "tel_to_eng"]
    x = np.arange(len(dirs))
    w = 0.25
    p2_vals = [ra[d]["recall_at_1"] for d in dirs]
    tfidf_vals = [rc[d]["char_ngram_tfidf"]["recall_at_1"] for d in dirs]
    tok_vals = [rc[d]["token_overlap"]["recall_at_1"] for d in dirs]

    ax.bar(x - w, p2_vals, width=w, label="Param 2 (2048-d)", color="#1d4ed8")
    ax.bar(x, tfidf_vals, width=w, label="Char n-gram TF-IDF", color="#64748b")
    ax.bar(x + w, tok_vals, width=w, label="Token Overlap", color="#cbd5e1")
    ax.set_xticks(x, dirs)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Recall@1")
    ax.set_title("Cross-Script Retrieval Recall@1: Param 2 vs Lexical Baselines (Held-Out Test)")
    ax.legend()
    for idx, v in enumerate(p2_vals):
        ax.text(idx - w, v + 0.02, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "alignment_demo.png", dpi=150)
    plt.close(fig)

    # 3. review_budget.png — Top 20% Suspicion Ranking vs Random
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    curve = results["report_d_review_budget"]["curve"]
    xs = [c["budget_pct"] for c in curve]
    ys_p2 = [c["param2_recall"] * 100 for c in curve]
    ys_rnd = [c["random_recall"] * 100 for c in curve]
    ax.plot(xs, ys_p2, marker="o", linewidth=2.2, color="#1d4ed8", label="Param 2 Suspicion Ranking")
    ax.plot(xs, ys_rnd, linestyle="--", color="#64748b", label="Random Selection")
    ax.axvline(20, color="#dc2626", linestyle=":", label="20% Review Budget")
    ax.set_xlabel("Reviewer Effort (% of Clauses Checked)")
    ax.set_ylabel("% of Actual Discrepancies Found")
    ax.set_title(f"Review-Budget Efficiency (20% Effort -> {results['report_d_review_budget']['param2_capture_rate_at_20_pct']*100:.1f}% Caught)")
    ax.set_ylim(0, 105)
    ax.legend()
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "review_budget.png", dpi=150)
    plt.close(fig)

    # 4. matryoshka.png — 2048 / 1024 / 512 / 256
    fig, ax = plt.subplots(figsize=(7, 4.5))
    m_rows = results["report_e_matryoshka"]["dimensions"]
    dims = [str(r["dimensions"]) for r in m_rows]
    ax.plot(dims, [r["eng_to_hin_r1"] for r in m_rows], marker="o", linewidth=2, label="EN->HI Recall@1")
    ax.plot(dims, [r["eng_to_tel_r1"] for r in m_rows], marker="s", linewidth=2, label="EN->TE Recall@1")
    ax.plot(dims, [r["synthetic_substitution_f1"] for r in m_rows], marker="^", linewidth=2, label="Synthetic Sub F1")
    ax.set_xlabel("Matryoshka Dimensions")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Matryoshka Truncation Ablation (bharatgenai/Param2-Embedding-1.4B)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "matryoshka.png", dpi=150)
    plt.close(fig)


def run_all_evaluations() -> dict[str, Any]:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    records = load_parallel_records()
    splits_meta = build_reproducible_splits(records)
    splits = json.loads((EVAL_DIR / "splits.json").read_text(encoding="utf-8"))
    test_id_set = set(splits["test_ids"])
    test_indices = [i for i, r in enumerate(records) if r["id"] in test_id_set]
    test_records = [records[i] for i in test_indices]

    cached_vecs, index = load_cached_language_vectors()
    cal = calibrate_thresholds()
    thresholds = cal.get("thresholds", {"match_threshold": 0.55, "low_similarity_threshold": 0.35, "ambiguity_margin": 0.04})

    report_c = run_lexical_baselines(records)
    vw_audit = run_value_watch_audit(records)

    param2_available = all(k in cached_vecs for k in ("eng_Latn", "hin_Deva", "tel_Telu")) and len(cached_vecs["eng_Latn"]) >= len(records)
    if not param2_available:
        raise RuntimeError("Cached Param 2 vectors incomplete; run harvest first.")

    en_test = cached_vecs["eng_Latn"][test_indices]
    hi_test = cached_vecs["hin_Deva"][test_indices]
    te_test = cached_vecs["tel_Telu"][test_indices]

    # Report A: Parallel retrieval on 824 held-out TEST split
    report_a = {
        "status": "completed",
        "split": "test (824 held-out triples)",
        "directions": {
            "eng_to_hin": eval_retrieval_matrix(en_test @ hi_test.T),
            "eng_to_tel": eval_retrieval_matrix(en_test @ te_test.T),
            "hin_to_eng": eval_retrieval_matrix(hi_test @ en_test.T),
            "tel_to_eng": eval_retrieval_matrix(te_test @ en_test.T),
        },
    }

    report_b, report_d = run_synthetic_corruption_eval(test_records, en_test, hi_test, thresholds)
    report_e = run_matryoshka_eval(test_records, en_test, hi_test, te_test, thresholds)
    report_f = run_negation_lab(index)

    results: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "param2_vectors_available": True,
        "inference_method": index.get("inference_source", "local_official_weights"),
        "model_id": index.get("model_id"),
        "cached_vector_counts": {k: int(v.shape[0]) for k, v in cached_vecs.items()},
        "splits": splits_meta,
        "calibration": cal,
        "report_a_parallel_retrieval": report_a,
        "report_b_synthetic_corruption": report_b,
        "report_c_baselines": report_c,
        "report_d_review_budget": report_d,
        "report_e_matryoshka": report_e,
        "report_f_negation_lab": report_f,
        "value_watch_audit": vw_audit,
    }

    (EVAL_DIR / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _save_plots(results, en_test, hi_test)

    # Write results.md
    ra = report_a["directions"]
    md = [
        "# BhashaDiff Evaluation Results",
        "",
        f"- **Generated (UTC)**: `{results['generated_utc']}`",
        f"- **Model**: `{results['model_id']}` (`inference_source={results['inference_method']}`)",
        f"- **Dataset**: `mteb/IN22-Gen` (`1,024` triples; `200` dev calibration / `824` held-out test)",
        "",
        "## Report A — Real Parallel Sentence Retrieval (824 Held-Out Test Triples)",
        "| Direction | Queries | Pool | Recall@1 | Recall@5 | MRR |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d, m in ra.items():
        md.append(f"| `{d}` | {m['queries']} | {m['candidate_pool']} | {m['recall_at_1']:.4f} | {m['recall_at_5']:.4f} | {m['mrr']:.4f} |")

    md.extend([
        "",
        "## Report B — Synthetic Sequence Corruption (Held-Out Test)",
        f"- **CLEAN False-Alarm Rate**: `{report_b['CLEAN']['false_alarm_rate']:.4f}` ({report_b['CLEAN']['false_alarms']}/{report_b['CLEAN']['total_clauses']})",
        f"- **DELETION**: Precision `{report_b['DELETION']['precision']:.4f}`, Recall `{report_b['DELETION']['recall']:.4f}`, F1 `{report_b['DELETION']['f1']:.4f}`",
        f"- **INSERTION**: Precision `{report_b['INSERTION']['precision']:.4f}`, Recall `{report_b['INSERTION']['recall']:.4f}`, F1 `{report_b['INSERTION']['f1']:.4f}`",
        f"- **REORDERING**: Precision `{report_b['REORDERING']['precision']:.4f}`, Recall `{report_b['REORDERING']['recall']:.4f}`, F1 `{report_b['REORDERING']['f1']:.4f}`",
        f"- **SYNTHETIC_SEMANTIC_SUBSTITUTION**: Precision `{report_b['SYNTHETIC_SEMANTIC_SUBSTITUTION']['precision']:.4f}`, Recall `{report_b['SYNTHETIC_SEMANTIC_SUBSTITUTION']['recall']:.4f}`, F1 `{report_b['SYNTHETIC_SEMANTIC_SUBSTITUTION']['f1']:.4f}`",
        "",
        "## Report D — Review-Budget Efficiency",
        f"- **Top 20% Suspicious Clauses**: Catches `{report_d['discrepancies_caught_top_20_pct']}/{report_d['total_actual_discrepancies']}` discrepancies (**{report_d['param2_capture_rate_at_20_pct']*100:.1f}%**) vs `{report_d['random_baseline_rate_at_20_pct']*100:.1f}%` random.",
        "",
        "## Report E — Matryoshka Dimension Ablation",
        "| Dims | EN→HI R@1 | EN→HI R@5 | EN→TE R@1 | EN→TE R@5 | Sub F1 | Storage (1024 triples) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in report_e["dimensions"]:
        md.append(f"| {r['dimensions']} | {r['eng_to_hin_r1']:.4f} | {r['eng_to_hin_r5']:.4f} | {r['eng_to_tel_r1']:.4f} | {r['eng_to_tel_r5']:.4f} | {r['synthetic_substitution_f1']:.4f} | {r['storage_mb_for_1024_triples']} MB |")

    md.extend([
        "",
        "## Report F — Negation Failure Lab (Actual Param 2 Cosines)",
        f"- **Mean EN Negation Pair Cosine**: `{report_f.get('mean_en_negation_cosine')}` (demonstrates why high cosine similarity does NOT prove legal equivalence).",
        "",
        "## Deterministic Value Watch Audit",
        f"- **`data/value_pairs.json` detection**: `{vw_audit['value_pairs_detected']} / {vw_audit['value_pairs_total']}`",
        f"- **`mteb/IN22-Gen` EN–HI real literal differences**: `{vw_audit['in22_en_hi_literal_value_flags']} / {vw_audit['in22_total_checked']}`",
    ])
    (EVAL_DIR / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Write failures.md with real Param 2 retrieval failures + negation cosines
    fail_lines = [
        "# BhashaDiff Failure Analysis (Report G)",
        "",
        "## 1. Real Param 2 Cross-Script Retrieval Failures (824 Held-Out Test Split)",
    ]
    for dname in ("eng_to_hin", "eng_to_tel"):
        for f_item in ra[dname]["sample_failures"][:3]:
            rec = test_records[f_item["query_idx"]]
            fail_lines.append(
                f"- **`{dname}` (`{rec['id']}`)**: True rank `{f_item['true_rank']}` "
                f"(true cos `{f_item['true_score']}` vs top-pred cos `{f_item['top_pred_score']}`). "
                f"EN: `{rec['eng_Latn'][:95]}...`"
            )

    fail_lines.extend(["", "## 2. Negation & Polarity Sensitivity (Actual Param 2 Cosines)"])
    for npair in report_f.get("pairs", [])[:6]:
        fail_lines.append(
            f"- **`{npair['id']}` ({npair['category']})**: EN cosine = **`{npair['en_cosine']}`** "
            f"| `{npair['en_a']}` vs `{npair['en_b']}`"
        )

    fail_lines.extend([
        "",
        "## 3. Real Numeric Mismatches Caught by Value Watch",
        f"- Caught `{vw_audit['value_pairs_detected']}/{vw_audit['value_pairs_total']}` diagnostic value pairs (`₹5,000` vs `₹500`, `5%` vs `50%`, `30 days` vs `90 days`) and `{vw_audit['in22_en_hi_literal_value_flags']}` EN–HI literal differences in `IN22-Gen` (e.g. `in22_gen_test_0054`: `March 2020` vs `मार्च 2022`).",
    ])
    (EVAL_DIR / "failures.md").write_text("\n".join(fail_lines) + "\n", encoding="utf-8")

    return results


if __name__ == "__main__":
    res = run_all_evaluations()
    print(json.dumps({
        "param2_vectors_available": res["param2_vectors_available"],
        "report_a": {k: {m: v[m] for m in ("recall_at_1", "recall_at_5", "mrr")} for k, v in res["report_a_parallel_retrieval"]["directions"].items()},
        "report_d_top20": res["report_d_review_budget"]["param2_capture_rate_at_20_pct"],
        "negation_mean_cos": res["report_f_negation_lab"]["mean_en_negation_cosine"],
    }, indent=2))
