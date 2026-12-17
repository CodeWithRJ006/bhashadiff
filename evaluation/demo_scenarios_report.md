# BhashaDiff — 7 Curated Demo Scenarios Verification Report

> **Label**: `SYNTHETIC_DEMO_SCENARIO` · `translation_status: authored_unverified_demo` · Model: `bharatgenai/Param2-Embedding-1.4B` (`local_official_weights`)

## Scenario 1 — Clean Translation (`demo_01_clean`)
| Source # | Target # | Cosine | Status | Value Watch |
| ---: | --- | ---: | --- | --- |
| 1 | 1 | 0.9720 | `MATCH_CANDIDATE` | No literal value difference detected. |
| 2 | 2 | 0.9657 | `MATCH_CANDIDATE` | No literal value difference detected. |
| 3 | 3 | 0.9718 | `MATCH_CANDIDATE` | No literal value difference detected. |

## Scenario 2 — Candidate Omission (Missing Appeal Clause) (`demo_02_omission`)
| Source # | Target # | Cosine | Status | Value Watch |
| ---: | --- | ---: | --- | --- |
| 1 | 1 | 0.9787 | `MATCH_CANDIDATE` | No literal value difference detected. |
| 2 | 2 | 0.9601 | `MATCH_CANDIDATE` | No literal value difference detected. |
| 3 | — | 0.7892 | `NO_CONFIDENT_COUNTERPART` | N/A |
| 4 | 3 | 0.9833 | `MATCH_CANDIDATE` | No literal value difference detected. |

## Scenario 3 — Candidate Addition (Phantom ₹2,000 Fee) (`demo_03_addition`)
| Source # | Target # | Cosine | Status | Value Watch |
| ---: | --- | ---: | --- | --- |
| 1 | 1 | 0.9716 | `MATCH_CANDIDATE` | No literal value difference detected. |
| 2 | 2 | 0.9601 | `MATCH_CANDIDATE` | No literal value difference detected. |
| 3 | 4 | 0.9833 | `MATCH_CANDIDATE` | No literal value difference detected. |
- **Candidate Addition (Target #3)**: best cos `0.8220` — `आवेदन स्वीकृत होने के बाद आवेदक को 2000 रुपये का अतिरिक्त शुल्क देना होगा।`

## Scenario 4 — Value Watch (5000 vs 500 Discrepancy) (`demo_04_value_watch`)
| Source # | Target # | Cosine | Status | Value Watch |
| ---: | --- | ---: | --- | --- |
| 1 | 1 | 0.9777 | `MATCH_CANDIDATE` | Literal difference detected — requires human verification. |
| 2 | 2 | 0.9625 | `MATCH_CANDIDATE` | No literal value difference detected. |
| 3 | 3 | 0.9773 | `MATCH_CANDIDATE` | No literal value difference detected. |

## Scenario 5 — Negation Failure Trap (`demo_05_negation`)
| Source # | Target # | Cosine | Status | Value Watch |
| ---: | --- | ---: | --- | --- |
| 1 | 1 | 0.9205 | `MATCH_CANDIDATE` | No literal value difference detected. |

## Scenario 6 — Reordered Clauses (Order Anomaly) (`demo_06_reordered`)
| Source # | Target # | Cosine | Status | Value Watch |
| ---: | --- | ---: | --- | --- |
| 1 | 2 | 0.9744 | `MATCH_CANDIDATE` | No literal value difference detected. |
| 2 | 3 | 0.9615 | `MATCH_CANDIDATE` | No literal value difference detected. |
| 3 | 1 | 0.9759 | `POSSIBLE_ORDER_ANOMALY` | No literal value difference detected. |

## Scenario 7 — Unrelated Documents (Abstention) (`demo_07_unrelated`)
| Source # | Target # | Cosine | Status | Value Watch |
| ---: | --- | ---: | --- | --- |
| 1 | — | 0.4002 | `NO_CONFIDENT_COUNTERPART` | N/A |
| 2 | 1 | 0.4421 | `LOW_SIMILARITY` | Literal difference detected — requires human verification. |
- **Candidate Addition (Target #2)**: best cos `0.4140` — `चयनित उम्मीदवारों को ईमेल द्वारा सूचित किया जाएगा।`
