# BhashaDiff — Multilingual Clause Audit & Discrepancy Triage Instrument

> **BharatGen Embeddathon 2026** · Offline-first audit workflow powered by **BharatGen Param 2 Embedding (`bharatgenai/Param2-Embedding-1.4B`)**, `ALIGN_MODE=cosine`, and deterministic literal verification (**Value Watch**).

---

## 1. Abstract
BhashaDiff is an offline-first multilingual document-audit instrument designed to assist human reviewers inspecting translated English, Hindi, and Telugu texts for candidate omissions, additions, ordering anomalies, and literal value discrepancies (currencies, percentages, dates, and numbers). Rather than inventing a new sentence-alignment algorithm, BhashaDiff combines established mutual-nearest-neighbour cosine matching over L2-normalised Param 2 embeddings with a deterministic **Value Watch** checker and a three-tab human-review interface (**Diff Studio**, **Evaluation**, **Model Audit**).

> **Inference Source Disclosure**: After the Event API window closed at `18:00 IST` on 17 December 2026, all **4,096** cached 2048-d vectors (`1,024` EN + `1,024` HI + `1,024` TE from `mteb/IN22-Gen`, `900` across 9 additional Indian languages, `90` diagnostic sentences, and `34` curated demo clauses) were generated using the official Apache-2.0 `bharatgenai/Param2-Embedding-1.4B` weights locally (`source="local_official_weights"`) on an `NVIDIA GeForce RTX 4060 Laptop GPU` (`bfloat16`, official `AutoTokenizer` + `AutoModel` + `model.encode()`). All vectors are committed in `cache/` so the Streamlit app runs 100% offline.

---

## 2. Diff Studio Screenshots (Live Offline Cache)

![Diff Studio — Scenario 2 Candidate Omission & Heatmap](extra/screenshots/diff_studio_hero.png)

![Diff Studio — Scenario 4 Value Watch 5000 vs 500](extra/screenshots/value_watch.png)

## 3. Evaluation Visuals (Generated from Real Param 2 Evaluations)

![Param 2 Cosine Similarity Heatmap](evaluation/heatmap.png)

![Cross-Script Retrieval: Param 2 vs Lexical Baselines](evaluation/alignment_demo.png)

![Review-Budget Efficiency](evaluation/review_budget.png)

![Matryoshka Truncation Ablation](evaluation/matryoshka.png)

---

## 3. Technical Architecture
```text
src/
├── core/
│   ├── embedder.py       # Event API client, SHA256 cache, IST cutoff, atomic checkpoints
│   ├── local_embedder.py # Official local bharatgenai/Param2-Embedding-1.4B GPU adapter
│   ├── splitter.py       # Deterministic EN/HI/TE clause splitter
│   ├── aligner.py        # Frozen ALIGN_MODE=cosine mutual-nearest-neighbour matcher
│   ├── calibrate.py      # 200-sample DEV-only threshold calibration -> thresholds.json
│   └── value_watch.py    # Deterministic Unicode-normalised literal checker
├── probe.py              # 5-triple capability probe -> data/probe_results.json
├── harvest.py            # IN22-Gen + diagnostic harvest, integrity check, sanity eval
└── app.py                # 3-tab Streamlit UI (DIFF STUDIO, EVALUATION, MODEL AUDIT)
cache/                    # Pre-cached 2048-d Param 2 float32 L2-normalised vectors (offline)
evaluation/               # results.json, results.md, failures.md, splits.json, thresholds.json, 4 PNGs
```

---

## 4. Model-Call Audit Table (`model_calls.jsonl` & Repo Call Sites)

All Param 2 calls across the repository (`src/probe.py`, `src/harvest.py`, `src/harvest_multilingual.py`, `src/harvest_demos.py`, `src/core/embedder.py`, `src/core/local_embedder.py`, and the opt-in sidebar GPU toggle in `src/app.py`) route through the central cache and audit logger (`model_calls.jsonl`):

| Purpose / Call Site | Calls | Texts | Source | Latency |
| --- | ---: | ---: | --- | ---: |
| `initial_probe_default` (`src/probe.py`) | 1 | 15 | `local_official_weights` | 875.01 ms |
| `harvest_in22_en/hi/te` (`src/harvest.py`) | 96 | 3,057 | `local_official_weights` | 33,681.77 ms |
| `harvest_diagnostics` (`src/harvest.py`) | 3 | 90 | `local_official_weights` | 293.97 ms |
| `harvest_in22_<9_langs>_100` (`src/harvest_multilingual.py`) | 38 | 1,100 | `local_official_weights` (36) + `cache` (2) | 16,387.47 ms |
| `harvest_demo_scenarios` (`src/harvest_demos.py`) | 2 | 34 | `local_official_weights` | 811.37 ms |
| `verify_demo_en/hi` (`src/harvest_demos.py`) | 14 | 38 | `cache` | 0.00 ms |
| `src/core/embedder.py` (Event API) | 0 | 0 | `live` (18:00 IST cutoff respected) | 0.00 ms |
| `src/app.py` opt-in GPU toggle (default OFF) | 0 | 0 | `local_official_weights` (lazy-imported) | 0.00 ms |
| **Total (`model_calls.jsonl`)** | **154 log records** | **4,334** | **138 embedding batches + 16 cache hits** | **52,049.59 ms** |

- **Unique Cached Vectors**: `4,096 × 2048` float32 L2-normalised (`cache/vectors.npy`: `31.73 MB`; `cache/index.json`: `1.26 MB`).

---

## 5. Dataset Sources & Licensing
- **Primary Corpus**: [`mteb/IN22-Gen`](https://huggingface.co/datasets/mteb/IN22-Gen) (`test` split, **1,024** aligned rows, **0** missing/malformed for `eng_Latn`, `hin_Deva`, `tel_Telu`; Licence: **CC-BY-4.0**). Split reproducibly (`seed=2026`, `evaluation/splits.json`) into **200** dev calibration triples and **824** held-out test triples.
- **Diagnostic Sets**: [data/negation_pairs.json](data/negation_pairs.json) (12 pairs) and [data/value_pairs.json](data/value_pairs.json) (3 pairs). Hindi and Telugu diagnostic translations are marked `authored_by_coding_assistant_unverified`.

---

## 6. Evaluation Results (824 Held-Out Test Triples)

### Report A — Real Parallel-Sentence Retrieval (`bharatgenai/Param2-Embedding-1.4B`, 2048-d)
| Direction | Queries | Candidate Pool | Recall@1 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eng_to_hin` | 824 | 824 | **1.0000** | **1.0000** | **1.0000** |
| `eng_to_tel` | 824 | 824 | **0.9988** | **1.0000** | **0.9994** |
| `hin_to_eng` | 824 | 824 | **1.0000** | **1.0000** | **1.0000** |
| `tel_to_eng` | 824 | 824 | **1.0000** | **1.0000** | **1.0000** |

### Report B — Synthetic Sequence Corruption (`SYNTHETIC_SEQUENCE_FIXTURE_FROM_PARALLEL_SENTENCES`)
Calibrated on the 200-sample DEV split only (`match_threshold=0.79`, `low_similarity_threshold=0.64`, `dev_best_f1=0.9937`). *Note: synthetic corruptions are easy fixtures (deleted or substituted sentences from unrelated topics are trivially unmatched) and are not proof of real-world translator-error detection:*
- **CLEAN False-Alarm Rate**: `0.0100` (`2 / 200` clauses)
- **DELETION**: Precision `0.9756`, Recall `1.0000`, **F1 `0.9877`**
- **INSERTION**: Precision `1.0000`, Recall `1.0000`, **F1 `1.0000`**
- **REORDERING**: Precision `1.0000`, Recall `0.5000`, **F1 `0.6667`** *(monotonic inversion flags the out-of-order clause conservatively rather than both swapped clauses, yielding 1.0000 precision and 0.5000 recall)*
- **SYNTHETIC_SEMANTIC_SUBSTITUTION**: Precision `0.9756`, Recall `1.0000`, **F1 `0.9877`**

### Report C — Deterministic Lexical Baselines (N = 1,024 Full Corpus)
*Note: Report C lexical baselines were computed on the full `1,024`-triple pool, whereas Report A Param 2 was evaluated on the `824`-triple held-out test split (same-pool comparison not re-run for lexical baselines). Moreover, public parallel-sentence benchmarks like IN22-Gen are near-saturated and should not be treated as proof of real-world document accuracy.*
| Script Regime | Direction | Method | Recall@1 | Recall@5 | MRR |
| --- | --- | --- | ---: | ---: | ---: |
| Cross-script | `eng_to_hin` | Token Overlap | 0.1953 | 0.2588 | 0.2252 |
| Cross-script | `eng_to_hin` | Char n-gram TF-IDF | 0.2197 | 0.2910 | 0.2548 |
| Cross-script | `eng_to_tel` | Token Overlap | 0.1709 | 0.2197 | 0.1977 |
| Cross-script | `eng_to_tel` | Char n-gram TF-IDF | 0.2139 | 0.2852 | 0.2470 |
| Cross-script | `hin_to_eng` | Token Overlap | 0.2021 | 0.2598 | 0.2302 |
| Cross-script | `hin_to_eng` | Char n-gram TF-IDF | 0.2148 | 0.2881 | 0.2501 |
| Cross-script | `tel_to_eng` | Token Overlap | 0.1787 | 0.2207 | 0.2017 |
| Cross-script | `tel_to_eng` | Char n-gram TF-IDF | 0.2090 | 0.2822 | 0.2448 |
| Same-script (50% drop) | `eng_half_to_eng` | Token Overlap | 1.0000 | 1.0000 | 1.0000 |
| Same-script (50% drop) | `eng_half_to_eng` | Char n-gram TF-IDF | 0.9980 | 1.0000 | 0.9988 |

### Report D — Review-Budget Efficiency
- Inspecting the **top 20%** most suspicious clauses (`1 - best_similarity`) catches **76 / 80 discrepancies (95.0%)** compared to **20.0%** for random selection.

### Report E — Matryoshka Dimension Ablation
| Dimensions | EN→HI R@1 | EN→HI R@5 | EN→TE R@1 | EN→TE R@5 | Sub F1 | Storage (1,024 triples) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 1.0000 | 1.0000 | 0.9988 | 1.0000 | 0.9877 | 24.0 MB |
| 1024 | 1.0000 | 1.0000 | 0.9988 | 1.0000 | 0.9877 | 12.0 MB |
| 512 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9877 | 6.0 MB |
| 256 | 0.9988 | 1.0000 | 0.9976 | 1.0000 | 0.9877 | 3.0 MB |

### Report F & G — Negation Failure Lab & Value Watch
- **Mean English Negation Pair Cosine**: **`0.9056`** (e.g., `eligible` vs `not eligible`: `0.8640`; `before` vs `after`: `0.9498`) — demonstrating why high cosine similarity does not prove legal equivalence.
- **Value Watch**: Detected **3 / 3** diagnostic value pairs (`₹5,000` vs `₹500`, `5%` vs `50%`, `30 days` vs `90 days`) and **30 / 1,024** real EN–HI literal differences in `mteb/IN22-Gen` after Unicode digit, ordinal, and EN/HI/TE month normalisation.

### 12-Language Cross-Lingual Coverage & Script Detection (`N = 100` IN22-Gen Pool)
BhashaDiff uses deterministic **Unicode script-block detection** (`detect_language` in [splitter.py](src/core/splitter.py)) with simple lexical cues to distinguish Devanagari Hindi vs Marathi — **Unicode detects script, not language**, so shared-script variants remain heuristic. Pre-cached Param 2 embeddings cover **12 languages** (`eng_Latn` plus 11 Indian languages: `hin_Deva`, `tel_Telu`, `tam_Taml`, `mar_Deva`, `ben_Beng`, `kan_Knda`, `guj_Gujr`, `mal_Mlym`, `pan_Guru`, `ory_Orya`, `urd_Arab`). On this **100-row candidate pool** (`evaluation/multilingual_12lang.json`, an easier pool than the 824-row test split), Param 2 achieves **0.99–1.00 Recall@1** and **1.00 Recall@5** across all 11 Indian languages.

### Demo Scenario Verification (`SYNTHETIC_DEMO_SCENARIO`, `authored_unverified_demo`)
Full clause-by-clause results are in [evaluation/demo_scenarios_report.md](evaluation/demo_scenarios_report.md):

| Scenario | Outcome Summary (Param 2 + Value Watch) |
| --- | --- |
| 1. Clean Translation | 3/3 `MATCH_CANDIDATE` (`0.9657–0.9720`), Value Watch OK |
| 2. Candidate Omission | Missing appeal clause flagged `NO_CONFIDENT_COUNTERPART` (`0.7892`) |
| 3. Candidate Addition | Phantom ₹2,000 fee flagged in `unmatched_target_candidates` (`0.8220`) |
| 4. Value Watch (`5000` vs `500`) | `MATCH_CANDIDATE` (`0.9777`) + `Literal difference detected — requires human verification.` |
| 5. Negation Failure Trap | High cosine **`0.9205`** (`MATCH_CANDIDATE`), illustrating why similarity ≠ legal equivalence |
| 6. Reordered Clauses | Out-of-order clause flagged `POSSIBLE_ORDER_ANOMALY` (`0.9759`) |
| 7. Unrelated Documents | `NO_CONFIDENT_COUNTERPART` (`0.4002`) / `LOW_SIMILARITY` (`0.4421`) + unmatched target |

---

## 7. Responsible-Use Statement & Offline Usage
BhashaDiff is a **human-in-the-loop triage aid**. Outputs are candidate discrepancies requiring qualified bilingual/legal verification, never automated legal judgements.

```bash
# Lightweight offline Streamlit Cloud / CPU install:
pip install -r requirements.txt
streamlit run src/app.py

# Optional local GPU inference & full test/harvest environment:
pip install -r requirements-local.txt
pytest -v
```
