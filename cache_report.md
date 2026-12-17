# BhashaDiff — Phase 1: Param 2 API Cache Harvest Report

## 1. Cutoff Time & Harvest Time
- **API Access Cutoff (Rule)**: `2026-12-17T17:58:00+05:30` (hard stop at `17:58 IST`; API window ends `18:00 IST`).
- **Observed IST Time at Execution**: `2026-12-17T18:02:07+05:30` (checked via Python `zoneinfo.ZoneInfo("Asia/Kolkata")`).
- **Live Harvest Status**: **Blocked / Not Started** — current IST time was already past the `17:58 IST` cutoff, and no organiser extension was present.

## 2. Param 2 Model Identifier & Configuration Status
- **Configured Model Identifier**: **Not configured** (`PARAM_MODEL_ID` missing from `.env` / environment).
- **Missing Configuration Variables**:
  - `PARAM_API_ENDPOINT`
  - `PARAM_MODEL_ID`
- `PARAM_API_KEY` is present in `.env` (value not logged or displayed).

## 3. API Request Counts
- **Actual Successful Live API Requests**: `0`
- **Failed Live API Requests**: `0` (blocked pre-flight by `ApiCutoffError` before any network request was issued)
- **Cache Hits**: `0`

## 4. Total Live API Latency
- `0.0 ms` (no live API requests were executed)

## 5. Parallel Dataset Downloaded
- **Source**: `mteb/IN22-Gen` (`test` split)
- **Total Rows Inspected**: `1,024`
- **Valid Aligned EN–HI–TE Triples**: `1,024`
- **Missing or Malformed Rows**: `0`
- **Saved File**: `data/parallel_en_hi_te.jsonl`

## 6. Vectors Generated Per Language
- **English (`eng_Latn`)**: `0`
- **Hindi (`hin_Deva`)**: `0`
- **Telugu (`tel_Telu`)**: `0`

## 7. Vector Dimensions
- **Actual Cached Vector Dimensions**: `N/A` (0 vectors cached; probe did not execute due to `17:58 IST` cutoff)

## 8. API Capability Probe (`src/probe.py`)
- **Status**: `blocked_or_failed` (`ApiCutoffError`: `2026-12-17T18:02:08+05:30 >= 2026-12-17T17:58:00+05:30`)
- **Output File**: `data/probe_results.json`
- **256-dimension Probe**: Not attempted (default probe did not run).

## 9. Offline Sanity Evaluation — English-to-Hindi
- **Status**: Skipped (`0` cached vectors available).
- **Recall@1**: `N/A`
- **Recall@5**: `N/A`
- **MRR**: `N/A`

## 10. Offline Sanity Evaluation — English-to-Telugu
- **Status**: Skipped (`0` cached vectors available).
- **Recall@1**: `N/A`
- **Recall@5**: `N/A`
- **MRR**: `N/A`

## 11. Dataset Licence and Attribution
- **Dataset**: `mteb/IN22-Gen` (<https://huggingface.co/datasets/mteb/IN22-Gen>)
- **Split**: `test` (`1,024` rows, 23 language columns)
- **Licence**: `CC-BY-4.0`
- **Attribution File**: `data/sources.json`

## 12. File Verification Status
| Artifact | Status |
| --- | --- |
| `cache/` | Present |
| `cache/index.json` | Present (0 entries) |
| `model_calls.jsonl` | Present (0 records) |
| `data/parallel_en_hi_te.jsonl` | Present (1,024 valid triples) |
| `data/sources.json` | Present |
| `data/negation_pairs.json` | Present (12 pairs; HI/TE marked `authored_by_coding_assistant_unverified`) |
| `data/value_pairs.json` | Present (3 pairs; HI/TE marked `authored_by_coding_assistant_unverified`) |
| `data/probe_results.json` | Present (records cutoff block) |
| `cache_report.md` | Present |

## 13. Skipped Optional Data & Blocked Operations
- **Live Param 2 Embeddings (Priority A, B, C)**: Not executed because the IST clock (`18:02 IST`) was past the `17:58 IST` cutoff and `PARAM_API_ENDPOINT` / `PARAM_MODEL_ID` were not configured.
- **Offline Retrieval Metrics**: Skipped because 0 vectors are cached.
- **Diagnostic Text Preparation**: `data/negation_pairs.json` (12 pairs) and `data/value_pairs.json` (3 pairs) were prepared offline with `authored_by_coding_assistant_unverified` labels for HI/TE.
