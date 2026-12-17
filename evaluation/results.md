# BhashaDiff Evaluation Results

- **Generated (UTC)**: `2026-12-17T13:49:17.415980+00:00`
- **Model**: `bharatgenai/Param2-Embedding-1.4B` (`inference_source=local_official_weights`)
- **Dataset**: `mteb/IN22-Gen` (`1,024` triples; `200` dev calibration / `824` held-out test)

## Report A — Real Parallel Sentence Retrieval (824 Held-Out Test Triples)
| Direction | Queries | Pool | Recall@1 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eng_to_hin` | 824 | 824 | 1.0000 | 1.0000 | 1.0000 |
| `eng_to_tel` | 824 | 824 | 0.9988 | 1.0000 | 0.9994 |
| `hin_to_eng` | 824 | 824 | 1.0000 | 1.0000 | 1.0000 |
| `tel_to_eng` | 824 | 824 | 1.0000 | 1.0000 | 1.0000 |

## Report B — Synthetic Sequence Corruption (Held-Out Test)
- **CLEAN False-Alarm Rate**: `0.0100` (2/200)
- **DELETION**: Precision `0.9756`, Recall `1.0000`, F1 `0.9877`
- **INSERTION**: Precision `1.0000`, Recall `1.0000`, F1 `1.0000`
- **REORDERING**: Precision `1.0000`, Recall `0.5000`, F1 `0.6667`
- **SYNTHETIC_SEMANTIC_SUBSTITUTION**: Precision `0.9756`, Recall `1.0000`, F1 `0.9877`

## Report D — Review-Budget Efficiency
- **Top 20% Suspicious Clauses**: Catches `76/80` discrepancies (**95.0%**) vs `20.0%` random.

## Report E — Matryoshka Dimension Ablation
| Dims | EN→HI R@1 | EN→HI R@5 | EN→TE R@1 | EN→TE R@5 | Sub F1 | Storage (1024 triples) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 1.0000 | 1.0000 | 0.9988 | 1.0000 | 0.9877 | 24.0 MB |
| 1024 | 1.0000 | 1.0000 | 0.9988 | 1.0000 | 0.9877 | 12.0 MB |
| 512 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9877 | 6.0 MB |
| 256 | 0.9988 | 1.0000 | 0.9976 | 1.0000 | 0.9877 | 3.0 MB |

## Report F — Negation Failure Lab (Actual Param 2 Cosines)
- **Mean EN Negation Pair Cosine**: `0.9056` (demonstrates why high cosine similarity does NOT prove legal equivalence).

## Deterministic Value Watch Audit
- **`data/value_pairs.json` detection**: `3 / 3`
- **`mteb/IN22-Gen` EN–HI real literal differences**: `30 / 1024`
