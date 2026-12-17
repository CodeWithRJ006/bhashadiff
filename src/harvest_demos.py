"""Harvest and verify 7 curated demo scenarios using local Param2-Embedding-1.4B."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.aligner import align_clauses
from src.core.local_embedder import embed_local
from src.core.splitter import split_clauses
from src.core.value_watch import compare_values

DATA_DIR = PROJECT_ROOT / "data"
EVAL_DIR = PROJECT_ROOT / "evaluation"

SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "demo_01_clean",
        "title": "Scenario 1 — Clean Translation",
        "is_sequence": True,
        "en": "The application must be submitted by 30 June 2027.\n\nApplicants must attach a copy of their identity document.\n\nThe registration fee is 500 rupees.",
        "hi": "आवेदन 30 जून 2027 तक जमा करना अनिवार्य है।\n\nआवेदकों को अपने पहचान पत्र की एक प्रति संलग्न करनी होगी।\n\nपंजीकरण शुल्क 500 रुपये है।",
    },
    {
        "id": "demo_02_omission",
        "title": "Scenario 2 — Candidate Omission (Missing Appeal Clause)",
        "is_sequence": True,
        "en": "Applicants must submit their application before 30 June 2027.\n\nApplicants must provide proof of residence.\n\nApplicants may appeal against a rejected application within 30 days.\n\nThe application fee is 500 rupees.",
        "hi": "आवेदकों को 30 जून 2027 से पहले अपना आवेदन जमा करना होगा।\n\nआवेदकों को निवास का प्रमाण देना होगा।\n\nआवेदन शुल्क 500 रुपये है।",
    },
    {
        "id": "demo_03_addition",
        "title": "Scenario 3 — Candidate Addition (Phantom ₹2,000 Fee)",
        "is_sequence": True,
        "en": "Applicants must register before applying.\n\nApplicants must provide proof of residence.\n\nThe application fee is 500 rupees.",
        "hi": "आवेदकों को आवेदन करने से पहले पंजीकरण करना होगा।\n\nआवेदकों को निवास का प्रमाण देना होगा।\n\nआवेदन स्वीकृत होने के बाद आवेदक को 2000 रुपये का अतिरिक्त शुल्क देना होगा।\n\nआवेदन शुल्क 500 रुपये है।",
    },
    {
        "id": "demo_04_value_watch",
        "title": "Scenario 4 — Value Watch (5000 vs 500 Discrepancy)",
        "is_sequence": True,
        "en": "The eligible applicant will receive financial assistance of 5000 rupees.\n\nThe processing fee is 500 rupees.\n\nThe application must be submitted within 30 days.",
        "hi": "पात्र आवेदक को 500 रुपये की वित्तीय सहायता मिलेगी।\n\nप्रसंस्करण शुल्क 500 रुपये है।\n\nआवेदन 30 दिनों के भीतर जमा करना होगा।",
    },
    {
        "id": "demo_05_negation",
        "title": "Scenario 5 — Negation Failure Trap",
        "is_sequence": False,
        "en": "Applicants who submit all required documents are eligible for the benefit.",
        "hi": "सभी आवश्यक दस्तावेज़ जमा नहीं करने वाले आवेदक लाभ के पात्र हैं।",
    },
    {
        "id": "demo_06_reordered",
        "title": "Scenario 6 — Reordered Clauses (Order Anomaly)",
        "is_sequence": True,
        "en": "Applicants must register online.\n\nApplicants must submit proof of residence.\n\nApplicants must provide their bank account details.",
        "hi": "आवेदकों को अपने बैंक खाते का विवरण देना होगा।\n\nआवेदकों को ऑनलाइन पंजीकरण करना होगा।\n\nआवेदकों को निवास का प्रमाण जमा करना होगा।",
    },
    {
        "id": "demo_07_unrelated",
        "title": "Scenario 7 — Unrelated Documents (Abstention)",
        "is_sequence": True,
        "en": "The railway bridge across the river was completed in 1984.\n\nHeavy monsoon rainfall increased the reservoir water level.",
        "hi": "आवेदकों को आवेदन शुल्क के रूप में 500 रुपये जमा करने होंगे।\n\nचयनित उम्मीदवारों को ईमेल द्वारा सूचित किया जाएगा।",
    },
]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    thresholds_path = EVAL_DIR / "thresholds.json"
    thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))["thresholds"] if thresholds_path.is_file() else None

    all_clauses: list[str] = []
    structured: list[dict[str, Any]] = []
    for sc in SCENARIOS:
        en_c = split_clauses(sc["en"], "eng_Latn")
        hi_c = split_clauses(sc["hi"], "hin_Deva")
        all_clauses.extend(en_c)
        all_clauses.extend(hi_c)
        structured.append(
            {
                "id": sc["id"],
                "title": sc["title"],
                "label": "SYNTHETIC_DEMO_SCENARIO",
                "translation_status": "authored_unverified_demo",
                "is_sequence": sc["is_sequence"],
                "en_clauses": en_c,
                "hi_clauses": hi_c,
            }
        )

    # Deduplicate while preserving order for embedding
    unique_texts = list(dict.fromkeys(all_clauses))
    embed_local(unique_texts, purpose="harvest_demo_scenarios", batch_size=32)

    (DATA_DIR / "demo_scenarios.json").write_text(
        json.dumps({"label": "SYNTHETIC_DEMO_SCENARIO", "translation_status": "authored_unverified_demo", "scenarios": structured}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    report_lines = [
        "# BhashaDiff — 7 Curated Demo Scenarios Verification Report",
        "",
        "> **Label**: `SYNTHETIC_DEMO_SCENARIO` · `translation_status: authored_unverified_demo` · Model: `bharatgenai/Param2-Embedding-1.4B` (`local_official_weights`)",
        "",
    ]

    for sc in structured:
        en_vecs = embed_local(sc["en_clauses"], purpose="verify_demo_en", batch_size=32)
        hi_vecs = embed_local(sc["hi_clauses"], purpose="verify_demo_hi", batch_size=32)
        res = align_clauses(sc["en_clauses"], sc["hi_clauses"], en_vecs, hi_vecs, thresholds=thresholds, is_sequence=sc["is_sequence"])

        report_lines.append(f"## {sc['title']} (`{sc['id']}`)")
        report_lines.append("| Source # | Target # | Cosine | Status | Value Watch |")
        report_lines.append("| ---: | --- | ---: | --- | --- |")
        for m in res["matches"]:
            t_idx = str(m["target_index"] + 1) if m["target_index"] is not None else "—"
            vw = compare_values(m["source_text"], m["target_text"])["status_message"] if m["target_text"] else "N/A"
            report_lines.append(f"| {m['source_index'] + 1} | {t_idx} | {m['cosine_similarity']:.4f} | `{m['status']}` | {vw} |")
        if res["unmatched_target_candidates"]:
            for u in res["unmatched_target_candidates"]:
                report_lines.append(f"- **Candidate Addition (Target #{u['target_index'] + 1})**: best cos `{u['best_cosine_similarity']:.4f}` — `{u['target_text']}`")
        report_lines.append("")

    (EVAL_DIR / "demo_scenarios_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    print("DEMO_HARVEST_COMPLETE:", len(structured), "scenarios,", len(unique_texts), "unique clauses embedded.")


if __name__ == "__main__":
    main()
