# BhashaDiff — Final Compliance & Verification Audit

## 1. Inference & Cache Verification
- **Model**: `bharatgenai/Param2-Embedding-1.4B` (`Apache-2.0`)
- **Inference Source**: `local_official_weights` (RTX 4060 Laptop GPU, `bfloat16`, official `AutoTokenizer` + `AutoModel` + `model.encode()`, executed after the `18:00 IST` Event API window).
- **Event API Calls**: `0` live calls (`18:00 IST` cutoff respected).
- **Model Calls (`model_calls.jsonl`)**: `154` total records (`138` `local_official_weights` batches = `4,096` unique texts embedded in `52,049.59 ms`; `16` `cache` hit records = `238` texts; `0` Event API calls).
- **Cached Vectors**: `4,096 × 2048` float32 L2-normalised (`cache/vectors.npy`: `31.73 MB`; `embeddings_en/hi/te.npy`: `8 MB` each; 9 additional language `.npy` files: `0.78 MB` each; `cache/index.json`: `1.26 MB`).
- **Coverage**: **12 languages** (`eng_Latn` + 11 Indian languages), **7 curated demo scenarios** (`data/demo_scenarios.json`), **90** diagnostic sentences (`negation_pairs.json` + `value_pairs.json`).

## 2. Measured Evaluation Highlights (824 Held-Out Test Triples)
- **Report A Retrieval (824 test triples)**: `eng_to_hin` R@1 `1.0000` / MRR `1.0000`; `eng_to_tel` R@1 `0.9988` / MRR `0.9994`; `hin_to_eng` R@1 `1.0000`; `tel_to_eng` R@1 `1.0000`.
- **12-Language Retrieval (100-sample `evaluation/multilingual_12lang.json`)**: `0.99–1.00` Recall@1 and `1.00` Recall@5 across all 11 Indian languages.
- **Report B Synthetic Corruption**: `CLEAN` false-alarm `0.0100`; `DELETION` F1 `0.9877`; `INSERTION` F1 `1.0000`; `REORDERING` F1 `0.6667`; `SUBSTITUTION` F1 `0.9877`.
- **Report D 20% Review Budget**: `95.0%` (`76/80`) discrepancies caught vs `20.0%` random.
- **Report E Matryoshka**: `512-d` achieves `1.0000` R@1 on both EN→HI and EN→TE at `6.0 MB` (4× storage reduction).
- **Report F Negation Mean Cosine**: `0.9056` (confirms semantic similarity ≠ legal equivalence).
- **Value Watch**: `3 / 3` diagnostic pairs detected; `30 / 1,024` real EN–HI literal differences in `IN22-Gen`.

## 3. Compliance, Deployment & Tests
- **Tests (`pytest -v`)**: **13 / 13 passed** (including `test_detect_language_12_scripts` and `test_streamlit_apptest_offline`).
- **Streamlit Cloud Readiness**: `requirements.txt` contains lightweight runtime dependencies only (`streamlit`, `numpy`, `pandas`, `matplotlib`, `requests`); `local_embedder.py` is lazy-imported only when the opt-in sidebar GPU checkbox is enabled.
- **Security**: `.env` is ignored via `.gitignore` (`git check-ignore -v .env`) and untracked (`git ls-files .env` empty); `.env.example` contains placeholder variable names only; zero credentials in tracked files or Git history.
