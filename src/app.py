"""BhashaDiff — Offline-first Multilingual Document Audit Instrument (Streamlit).

Three-tab research & audit UI:
1. DIFF STUDIO  — Side-by-side clause inspection, Param 2 cosine alignment (when cached),
                  deterministic Value Watch chips, and CSV reviewer export.
2. EVALUATION   — Measured evaluation metrics loaded directly from evaluation/results.json.
3. MODEL AUDIT  — Live vs cached Param 2 call audit from model_calls.jsonl & cache/index.json.

Hard rules:
- Never calls live APIs, never uses another embedding model or LLM.
- Never fabricates similarity scores or evaluation metrics when cached vectors are absent.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.aligner import ALIGN_MODE, align_clauses
from src.core.embedder import make_cache_key
from src.core.splitter import LANG_LABELS, detect_language, split_clauses
from src.core.value_watch import compare_values

CACHE_DIR = PROJECT_ROOT / "cache"
DATA_DIR = PROJECT_ROOT / "data"
EVAL_DIR = PROJECT_ROOT / "evaluation"


st.set_page_config(
    page_title="BhashaDiff — Multilingual Audit Instrument",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1280px; }
    .audit-banner {
        background: #f8fafc; color: #0f172a; border: 1px solid #cbd5e1; border-left: 4px solid #1e293b;
        padding: 0.75rem 1rem; border-radius: 4px; margin-bottom: 1rem; font-size: 0.92rem;
    }
    .vw-alert {
        display: inline-block; background: #fef3c7; color: #92400e;
        border: 1px solid #f59e0b; padding: 0.15rem 0.5rem; border-radius: 4px;
        font-size: 0.8rem; font-weight: 600;
    }
    .vw-ok {
        display: inline-block; background: #f1f5f9; color: #475569;
        border: 1px solid #cbd5e1; padding: 0.15rem 0.5rem; border-radius: 4px;
        font-size: 0.8rem;
    }
    .status-badge {
        display: inline-block; padding: 0.15rem 0.5rem; border-radius: 4px;
        font-size: 0.78rem; font-weight: 600; font-family: monospace;
    }
    .badge-warn { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
    .badge-muted { background: #e2e8f0; color: #334155; border: 1px solid #cbd5e1; }
    .badge-ok { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_json(path_str: str) -> dict[str, Any]:
    p = Path(path_str)
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data
def load_jsonl(path_str: str) -> list[dict[str, Any]]:
    p = Path(path_str)
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def get_cached_vectors_for_texts(texts: list[str], index: dict[str, Any]) -> tuple[np.ndarray | None, list[int]]:
    """Lookup cached Param 2 vectors strictly from disk without calling any API."""
    entries = index.get("entries", {})
    model_id = index.get("model_id")
    dims = index.get("dimensions")
    vec_path = CACHE_DIR / "vectors.npy"
    if not entries or not model_id or not vec_path.is_file():
        return None, list(range(len(texts)))

    matrix = np.load(vec_path, allow_pickle=False)
    vecs = []
    missing = []
    for i, t in enumerate(texts):
        meta = entries.get(make_cache_key(model_id, t, None)) or entries.get(make_cache_key(model_id, t, dims))
        if meta is None:
            missing.append(i)
        else:
            vecs.append(matrix[int(meta["row"])])
    if missing:
        return None, missing
    return np.vstack(vecs).astype(np.float32), []


def build_fixtures() -> dict[str, dict[str, Any]]:
    """Build offline sample fixtures strictly from genuine local data files."""
    fixtures: dict[str, dict[str, Any]] = {}
    demos = load_json(str(DATA_DIR / "demo_scenarios.json"))
    for sc in demos.get("scenarios", []):
        fixtures[sc["title"]] = {
            "label": f"{sc['label']} ({sc['translation_status']})",
            "is_sequence": bool(sc.get("is_sequence", True)),
            "demo_en": sc["en_clauses"],
            "demo_hi": sc["hi_clauses"],
        }
    multi = load_jsonl(str(DATA_DIR / "multilingual_in22_sample.jsonl"))
    if multi:
        fixtures["12-Language IN22-Gen Sequence (Rows 0–9)"] = {
            "label": "SYNTHETIC_SEQUENCE_FIXTURE_FROM_PARALLEL_SENTENCES (12 languages, mteb/IN22-Gen CC-BY-4.0)",
            "is_sequence": True,
            "rows": multi[:10],
            "supports_12_langs": True,
        }
    parallel = load_jsonl(str(DATA_DIR / "parallel_en_hi_te.jsonl"))
    if parallel:
        sample = parallel[:5]
        fixtures["IN22-Gen Synthetic Sequence (Rows 0–4)"] = {
            "label": "SYNTHETIC_SEQUENCE_FIXTURE_FROM_PARALLEL_SENTENCES (mteb/IN22-Gen CC-BY-4.0)",
            "is_sequence": True,
            "rows": sample,
        }
        fixtures["IN22-Gen Synthetic Sequence (Rows 5–9)"] = {
            "label": "SYNTHETIC_SEQUENCE_FIXTURE_FROM_PARALLEL_SENTENCES (mteb/IN22-Gen CC-BY-4.0)",
            "is_sequence": True,
            "rows": parallel[5:10],
        }

    val_data = load_json(str(DATA_DIR / "value_pairs.json"))
    if val_data.get("pairs"):
        fixtures["Value Watch Diagnostic Fixture (EN vs Corrupted EN / HI / TE)"] = {
            "label": "DIAGNOSTIC_VALUE_PAIRS (HI/TE authored_by_coding_assistant_unverified)",
            "is_sequence": False,
            "value_pairs": val_data["pairs"],
        }

    neg_data = load_json(str(DATA_DIR / "negation_pairs.json"))
    if neg_data.get("pairs"):
        fixtures["Negation Diagnostic Fixture (12 Polarity Pairs)"] = {
            "label": "DIAGNOSTIC_NEGATION_PAIRS (HI/TE authored_by_coding_assistant_unverified)",
            "is_sequence": False,
            "negation_pairs": neg_data["pairs"],
        }
    return fixtures


def render_header() -> None:
    st.title("BhashaDiff")
    st.caption(
        f"Offline Multilingual Document Audit Instrument · Frozen mode: `ALIGN_MODE={ALIGN_MODE}` · "
        "Param 2 Embedding Audit Workflow"
    )
    st.markdown(
        '<div class="audit-banner">'
        "<strong>Audit Notice:</strong> These are candidate discrepancies, not verified translation errors. "
        "Cosine similarity is not a probability of correct translation, and high cosine similarity does not verify negation or legal equivalence. "
        "Value Watch is deterministic and never alters alignment scores."
        "</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource
def _cached_local_embedder():
    from src.core.local_embedder import embed_local, load_local_param2
    load_local_param2()
    return embed_local


def render_diff_studio(index: dict[str, Any], thresholds: dict[str, Any]) -> None:
    st.subheader("Diff Studio")
    fixtures = build_fixtures()

    mode = st.radio(
        "Input Source",
        ["Preloaded Offline Fixture", "Custom / Uploaded Document"],
        horizontal=True,
    )

    if mode == "Preloaded Offline Fixture":
        fixture_name = st.selectbox("Preloaded Offline Fixture", list(fixtures.keys()))
        fixture_meta = fixtures.get(fixture_name, {})
        if "demo_en" in fixture_meta:
            avail_langs = ["eng_Latn", "hin_Deva"]
        elif fixture_meta.get("supports_12_langs"):
            avail_langs = list(LANG_LABELS.keys())
        else:
            avail_langs = ["eng_Latn", "hin_Deva", "tel_Telu"]
        col1, col2 = st.columns(2)
        with col1:
            src_lang = st.selectbox("Original Language", avail_langs, format_func=lambda k: LANG_LABELS[k], index=0)
        with col2:
            tgt_options = [k for k in avail_langs if k != src_lang]
            tgt_lang = st.selectbox("Translated Language", tgt_options, format_func=lambda k: LANG_LABELS[k], index=0)
    else:
        fixture_name = "Custom_Document"
        fixture_meta = {"is_sequence": False}
        src_lang = "auto"
        tgt_lang = "auto"

    src_clauses: list[str] = []
    tgt_clauses: list[str] = []

    if mode == "Preloaded Offline Fixture":
        st.caption(f"Fixture provenance: `{fixture_meta.get('label', 'N/A')}`")
        if "demo_en" in fixture_meta:
            src_clauses = fixture_meta["demo_en"] if src_lang == "eng_Latn" else fixture_meta["demo_hi"]
            tgt_clauses = fixture_meta["demo_hi"] if tgt_lang == "hin_Deva" else fixture_meta["demo_en"]
        elif "rows" in fixture_meta:
            src_clauses = [r[src_lang] for r in fixture_meta["rows"]]
            tgt_clauses = [r[tgt_lang] for r in fixture_meta["rows"]]
        elif "value_pairs" in fixture_meta:
            src_key = f"{src_lang[:2]}_a"
            tgt_key = f"{tgt_lang[:2]}_b"
            src_clauses = [p[src_key] for p in fixture_meta["value_pairs"]]
            tgt_clauses = [p[tgt_key] for p in fixture_meta["value_pairs"]]
        elif "negation_pairs" in fixture_meta:
            src_key = f"{src_lang[:2]}_a"
            tgt_key = f"{tgt_lang[:2]}_b"
            src_clauses = [p[src_key] for p in fixture_meta["negation_pairs"]]
            tgt_clauses = [p[tgt_key] for p in fixture_meta["negation_pairs"]]
    else:
        u1, u2 = st.columns(2)
        with u1:
            up_src = st.file_uploader("Upload Original Text (.txt)", type=["txt"], key="up_src")
            raw_src = up_src.read().decode("utf-8", errors="replace") if up_src else st.text_area("Or paste original text (auto-detects language)", height=120)
            src_lang, src_label = detect_language(raw_src)
            if raw_src.strip():
                st.caption(f"Auto-detected Original Language: **{src_label}**")
        with u2:
            up_tgt = st.file_uploader("Upload Translated Text (.txt)", type=["txt"], key="up_tgt")
            raw_tgt = up_tgt.read().decode("utf-8", errors="replace") if up_tgt else st.text_area("Or paste translated text (auto-detects language)", height=120)
            tgt_lang, tgt_label = detect_language(raw_tgt)
            if raw_tgt.strip():
                st.caption(f"Auto-detected Translated Language: **{tgt_label}**")
        src_clauses = split_clauses(raw_src, src_lang)
        tgt_clauses = split_clauses(raw_tgt, tgt_lang)

    if not src_clauses or not tgt_clauses:
        st.info("Provide or select both source and target clauses to inspect.")
        return

    src_vecs, src_missing = get_cached_vectors_for_texts(src_clauses, index)
    tgt_vecs, tgt_missing = get_cached_vectors_for_texts(tgt_clauses, index)

    enable_local_gpu = st.session_state.get("enable_local_gpu", False)
    if (src_vecs is None or tgt_vecs is None) and enable_local_gpu:
        try:
            with st.spinner("Embedding uncached clauses locally with Param2-Embedding-1.4B on GPU..."):
                embed_fn = _cached_local_embedder()
                src_vecs = embed_fn(src_clauses, purpose="ui_custom_src", batch_size=16)
                tgt_vecs = embed_fn(tgt_clauses, purpose="ui_custom_tgt", batch_size=16)
                src_missing, tgt_missing = [], []
                load_json.clear()
                load_jsonl.clear()
        except Exception as exc:
            st.error(f"Local Param 2 GPU inference failed: {type(exc).__name__}: {exc}")

    has_embeddings = src_vecs is not None and tgt_vecs is not None

    if not has_embeddings:
        st.warning(
            "Matching Param 2 vectors were not found in `cache/` "
            f"(source cache misses: {len(src_missing)}/{len(src_clauses)}, target cache misses: {len(tgt_missing)}/{len(tgt_clauses)}). "
            "Enable **Local Param 2 GPU Inference** in the sidebar (if running locally with GPU weights) or select a Preloaded Offline Fixture. "
            "Deterministic clause segmentation, Value Watch, and human review logging remain active."
        )
        alignment_result = None
    else:
        th = thresholds.get("thresholds")
        alignment_result = align_clauses(
            src_clauses,
            tgt_clauses,
            src_vecs,
            tgt_vecs,
            thresholds=th,
            is_sequence=bool(fixture_meta.get("is_sequence", False)),
        )

    # Interactive heatmap if embeddings exist
    if alignment_result is not None:
        st.markdown("#### Similarity Matrix Heatmap (`S = A @ B.T`)")
        sim_df = pd.DataFrame(
            alignment_result["similarity_matrix"],
            index=[f"S{i}" for i in range(len(src_clauses))],
            columns=[f"T{j}" for j in range(len(tgt_clauses))],
        )
        st.dataframe(sim_df.style.background_gradient(cmap="Blues", vmin=0.0, vmax=1.0).format("{:.4f}"), use_container_width=True)

    st.markdown("#### Clause-by-Clause Comparison & Value Watch")
    review_rows = []
    n_rows = max(len(src_clauses), len(tgt_clauses))
    for i in range(n_rows):
        s_txt = src_clauses[i] if i < len(src_clauses) else "—"
        if alignment_result is not None and i < len(alignment_result["matches"]):
            m = alignment_result["matches"][i]
            t_txt = m["target_text"] or "—"
            sim_str = f"{m['cosine_similarity']:.4f}"
            status_str = m["status"]
        else:
            t_txt = tgt_clauses[i] if i < len(tgt_clauses) else "—"
            sim_str = "Not evaluated"
            status_str = "NO_CACHED_EMBEDDING"

        vw = compare_values(s_txt, t_txt) if (s_txt != "—" and t_txt != "—") else {"has_difference": False, "status_message": "N/A", "differences": []}

        with st.container(border=True):
            c_left, c_mid, c_right = st.columns([4, 4, 3])
            with c_left:
                st.markdown(f"**Source Clause #{i + 1}**")
                st.write(s_txt)
            with c_mid:
                st.markdown(f"**Target Counterpart**")
                st.write(t_txt)
            with c_right:
                st.markdown(f"**Cosine**: `{sim_str}`")
                st.markdown(f'<span class="status-badge badge-muted">{status_str}</span>', unsafe_allow_html=True)
                if vw["has_difference"]:
                    st.markdown(f'<div style="margin-top:6px"><span class="vw-alert">{vw["status_message"]}</span></div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div style="margin-top:6px"><span class="vw-ok">Value Watch: OK</span></div>', unsafe_allow_html=True)
                decision = st.selectbox(
                    "Reviewer Decision",
                    ["Pending", "Confirm issue", "False alarm", "Needs expert review"],
                    key=f"rev_{fixture_name}_{src_lang}_{tgt_lang}_{i}",
                )

        review_rows.append(
            {
                "clause_index": i + 1,
                "source_lang": src_lang,
                "target_lang": tgt_lang,
                "source_text": s_txt,
                "target_text": t_txt,
                "cosine_similarity": sim_str,
                "match_status": status_str,
                "value_watch": vw["status_message"],
                "reviewer_decision": decision,
            }
        )

    if alignment_result and alignment_result.get("unmatched_target_candidates"):
        st.markdown("#### Candidate Unmatched Target Clauses")
        for cand in alignment_result["unmatched_target_candidates"]:
            st.write(f"- Target #{cand['target_index'] + 1} (best cosine `{cand['best_cosine_similarity']:.4f}`): {cand['target_text']}")

    export_df = pd.DataFrame(review_rows)
    st.download_button(
        "Export Reviewer Decisions (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="bhashadiff_review_decisions.csv",
        mime="text/csv",
    )


def render_evaluation_tab(results: dict[str, Any], thresholds: dict[str, Any]) -> None:
    st.subheader("Evaluation Suite")
    if not results:
        st.warning("`evaluation/results.json` not found. Run `python evaluation/run_eval.py`.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dataset Triples (IN22-Gen)", results.get("report_c_baselines", {}).get("total_triples", 0))
    m2.metric("Param 2 Vectors Available", "Yes" if results.get("param2_vectors_available") else "0 (Not evaluated)")
    vw = results.get("value_watch_audit", {})
    m3.metric("Value Watch Diagnostic", f"{vw.get('value_pairs_detected', 0)} / {vw.get('value_pairs_total', 0)}")
    m4.metric("Calibration Status", thresholds.get("calibration_status", "Not evaluated"))

    st.markdown("### Param 2 Embedding Reports (A, B, D, E, F)")
    ra = results.get("report_a_parallel_retrieval", {})
    if ra.get("status") == "completed":
        st.markdown("#### Report A — Cross-Language Retrieval (824 Held-Out Test Triples)")
        ra_rows = [
            {
                "Direction": d,
                "Queries": m["queries"],
                "Pool": m["candidate_pool"],
                "Recall@1": m["recall_at_1"],
                "Recall@5": m["recall_at_5"],
                "MRR": m["mrr"],
            }
            for d, m in ra.get("directions", {}).items()
        ]
        st.dataframe(pd.DataFrame(ra_rows), use_container_width=True, hide_index=True)

        rb = results.get("report_b_synthetic_corruption", {})
        if rb.get("status") == "completed":
            st.markdown("#### Report B — Synthetic Sequence Corruption")
            rb_rows = [
                {"Corruption": k, "Precision": rb[k]["precision"], "Recall": rb[k]["recall"], "F1": rb[k]["f1"]}
                for k in ("DELETION", "INSERTION", "REORDERING", "SYNTHETIC_SEMANTIC_SUBSTITUTION")
                if k in rb
            ]
            st.dataframe(pd.DataFrame(rb_rows), use_container_width=True, hide_index=True)
            st.caption(f"CLEAN false-alarm rate: `{rb['CLEAN']['false_alarm_rate']:.4f}` ({rb['CLEAN']['false_alarms']}/{rb['CLEAN']['total_clauses']})")

        rd = results.get("report_d_review_budget", {})
        if rd.get("status") == "completed":
            st.markdown(
                f"#### Report D — Review-Budget (Top 20%): "
                f"`{rd['param2_capture_rate_at_20_pct']*100:.1f}%` discrepancies caught vs `{rd['random_baseline_rate_at_20_pct']*100:.1f}%` random"
            )

        re_rep = results.get("report_e_matryoshka", {})
        if re_rep.get("status") == "completed":
            st.markdown("#### Report E — Matryoshka Dimension Comparison")
            st.dataframe(pd.DataFrame(re_rep["dimensions"]), use_container_width=True, hide_index=True)

        rf = results.get("report_f_negation_lab", {})
        if rf.get("status") == "completed":
            st.markdown(f"#### Report F — Negation Failure Lab (Mean EN Cosine: `{rf.get('mean_en_negation_cosine')}`)")
            st.caption(rf.get("note", ""))
            st.dataframe(pd.DataFrame(rf["pairs"]), use_container_width=True, hide_index=True)

        multi_eval = load_json(str(EVAL_DIR / "multilingual_12lang.json"))
        if multi_eval.get("metrics"):
            st.markdown(f"#### 12-Language Cross-Lingual Retrieval (N = {multi_eval.get('n_rows', 100)} IN22-Gen Sample)")
            m_rows = [
                {"Direction": k, "Queries": v["queries"], "Recall@1": v["recall_at_1"], "Recall@5": v["recall_at_5"], "MRR": v["mrr"]}
                for k, v in multi_eval["metrics"].items()
            ]
            st.dataframe(pd.DataFrame(m_rows), use_container_width=True, hide_index=True)
    else:
        param2_rows = [
            {"Report": "A — Parallel Retrieval (EN↔HI, EN↔TE)", "Status": ra.get("status", "not_evaluated"), "Details": ra.get("reason", "")},
            {"Report": "B — Synthetic Sequence Corruption", "Status": results["report_b_synthetic_corruption"]["status"], "Details": results["report_b_synthetic_corruption"]["reason"]},
            {"Report": "D — 20% Review-Budget Analysis", "Status": results["report_d_review_budget"]["status"], "Details": results["report_d_review_budget"]["reason"]},
            {"Report": "E — Matryoshka (2048/1024/512/256)", "Status": results["report_e_matryoshka"]["status"], "Details": results["report_e_matryoshka"]["reason"]},
            {"Report": "F — Negation Failure Lab", "Status": results["report_f_negation_lab"]["status"], "Details": results["report_f_negation_lab"]["reason"]},
        ]
        st.table(pd.DataFrame(param2_rows))

    st.markdown("### Report C — Deterministic Lexical Baselines (Actual Measured Results)")
    baseline_rows = []
    cs = results.get("report_c_baselines", {}).get("cross_script", {})
    for direction, methods in cs.items():
        for mkey, mlabel in [("token_overlap", "Token Overlap"), ("char_ngram_tfidf", "Char n-gram TF-IDF")]:
            m = methods[mkey]
            baseline_rows.append(
                {
                    "Script Regime": "Cross-script",
                    "Direction": direction,
                    "Method": mlabel,
                    "Queries": m["queries"],
                    "Recall@1": m["recall_at_1"],
                    "Recall@5": m["recall_at_5"],
                    "MRR": m["mrr"],
                }
            )
    ss = results.get("report_c_baselines", {}).get("same_script", {})
    for direction, methods in ss.items():
        for mkey, mlabel in [("token_overlap", "Token Overlap"), ("char_ngram_tfidf", "Char n-gram TF-IDF")]:
            m = methods[mkey]
            baseline_rows.append(
                {
                    "Script Regime": "Same-script (50% token drop)",
                    "Direction": direction,
                    "Method": mlabel,
                    "Queries": m["queries"],
                    "Recall@1": m["recall_at_1"],
                    "Recall@5": m["recall_at_5"],
                    "MRR": m["mrr"],
                }
            )
    st.dataframe(pd.DataFrame(baseline_rows), use_container_width=True, hide_index=True)

    st.markdown("### Generated Evaluation Figures")
    img_cols = st.columns(2)
    imgs = [
        ("heatmap.png", "Cross-Script Baselines / Heatmap"),
        ("alignment_demo.png", "Deterministic Components vs Cross-Script Failure"),
        ("review_budget.png", "Review-Budget Status"),
        ("matryoshka.png", "Matryoshka Ablation Status"),
    ]
    for idx, (fname, caption) in enumerate(imgs):
        p = EVAL_DIR / fname
        with img_cols[idx % 2]:
            if p.is_file():
                st.image(str(p), caption=caption, use_container_width=True)

    failures_path = EVAL_DIR / "failures.md"
    if failures_path.is_file():
        with st.expander("Report G — Failure Analysis (failures.md)", expanded=True):
            st.markdown(failures_path.read_text(encoding="utf-8"))


def render_model_audit_tab(index: dict[str, Any]) -> None:
    st.subheader("Model & Cache Audit")
    calls = load_jsonl(str(PROJECT_ROOT / "model_calls.jsonl"))
    probe = load_json(str(DATA_DIR / "probe_results.json"))
    sources = load_json(str(DATA_DIR / "sources.json"))

    live_calls = [c for c in calls if c.get("source") == "live"]
    local_calls = [c for c in calls if c.get("source") == "local_official_weights"]
    cache_hits = [c for c in calls if c.get("source") == "cache"]
    live_success = [c for c in live_calls if c.get("success") is True]
    live_failed = [c for c in live_calls if c.get("success") is False]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Identifier", index.get("model_id") or "Not configured")
    c2.metric("Event API Requests", len(live_calls))
    c3.metric("Local Official Weight Batches", len(local_calls))
    c4.metric("Total Cached Vectors", len(index.get("entries", {})))

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Cache Hits", len(cache_hits))
    c6.metric("Live Successful / Failed", f"{len(live_success)} / {len(live_failed)}")
    c7.metric("Embedding Dimensions", index.get("dimensions") or "N/A")
    c8.metric("Inference Source", index.get("inference_source") or "N/A")

    st.markdown("### Initial API Probe Status (`data/probe_results.json`)")
    st.json(probe)

    st.markdown("### Dataset Attribution & Licences (`data/sources.json`)")
    st.json(sources)

    st.markdown("### Audit Log (`model_calls.jsonl`)")
    if calls:
        st.dataframe(pd.DataFrame(calls), use_container_width=True)
    else:
        st.info("`model_calls.jsonl` contains 0 call records (no live Param 2 API calls were executed before the 17:58 IST cutoff).")


def main() -> None:
    has_local_gpu_deps = (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )
    with st.sidebar:
        st.markdown("### Inference Settings")
        if has_local_gpu_deps:
            st.checkbox(
                "Enable Local Param 2 GPU Inference (requires local weights)",
                value=False,
                key="enable_local_gpu",
                help="Opt-in: embeds custom/uploaded clauses on your local CUDA GPU via bharatgenai/Param2-Embedding-1.4B and persists to cache/.",
            )
        else:
            st.checkbox(
                "Enable Local Param 2 GPU Inference (requires local weights)",
                value=False,
                disabled=True,
                key="enable_local_gpu",
            )
            st.info(
                "Local GPU inference requires local weights & requirements-local.txt; "
                "cloud demo runs offline from the 4,096-vector Param 2 cache."
            )

    render_header()
    index = load_json(str(CACHE_DIR / "index.json"))
    thresholds = load_json(str(EVAL_DIR / "thresholds.json"))
    results = load_json(str(EVAL_DIR / "results.json"))

    tab1, tab2, tab3 = st.tabs(["DIFF STUDIO", "EVALUATION", "MODEL AUDIT"])
    with tab1:
        render_diff_studio(index, thresholds)
    with tab2:
        render_evaluation_tab(results, thresholds)
    with tab3:
        render_model_audit_tab(index)


if __name__ == "__main__":
    main()
