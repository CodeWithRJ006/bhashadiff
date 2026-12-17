"""End-to-end offline verification tests for BhashaDiff."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from src.core.aligner import ALIGN_MODE, align_clauses, compute_similarity_matrix
from src.core.calibrate import calibrate_thresholds
from src.core.embedder import ApiCutoffError, check_cutoff, make_cache_key
from src.core.splitter import detect_language, split_clauses
from src.core.value_watch import VALUE_WATCH_ALERT, compare_values
from src.harvest import verify_cache_integrity

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_frozen_align_mode():
    assert ALIGN_MODE == "cosine"


def test_cutoff_enforced_after_1758_ist():
    ist = ZoneInfo("Asia/Kolkata")
    after_cutoff = datetime(2026, 12, 17, 17, 58, 1, tzinfo=ist)
    with pytest.raises(ApiCutoffError):
        check_cutoff(after_cutoff)


def test_cache_key_sensitivity():
    k1 = make_cache_key("param-2-emb", "Hello", 2048)
    k2 = make_cache_key("param-2-emb", "Hello", 256)
    k3 = make_cache_key("other-model", "Hello", 2048)
    assert len({k1, k2, k3}) == 3


def test_cache_integrity_offline():
    res = verify_cache_integrity()
    assert res["ok"] is True


def test_splitter_multilingual():
    en = split_clauses("Clause 1 pays Rs. 5,000. Clause 2 expires in 30 days.", "eng_Latn")
    hi = split_clauses("पहला वाक्य है। दूसरा वाक्य यहाँ है।", "hin_Deva")
    te = split_clauses("మొదటి వాక్యం. రెండవ వాక్యం.", "tel_Telu")
    assert len(en) == 2
    assert len(hi) == 2
    assert len(te) == 2


def test_detect_language_12_scripts():
    assert detect_language("The applicant is eligible.")[0] == "eng_Latn"
    assert detect_language("आवेदक सब्सिडी के लिए पात्र है और यह अनिवार्य नहीं है।")[0] == "hin_Deva"
    assert detect_language("हा अर्जदार पात्र आहे आणि कागदपत्रे आवश्यक आहेत.")[0] == "mar_Deva"
    assert detect_language("దరఖాస్తుదారు సబ్సిడీకి అర్హుడు.")[0] == "tel_Telu"
    assert detect_language("விண்ணப்பதாரர் மானியத்திற்கு தகுதியானவர்.")[0] == "tam_Taml"
    assert detect_language("আবেদনকারী ভর্তুকির জন্য যোগ্য।")[0] == "ben_Beng"
    assert detect_language("ಅರ್ಜಿದಾರರು ಸಹಾಯಧನಕ್ಕೆ ಅರ್ಹರಾಗಿದ್ದಾರೆ.")[0] == "kan_Knda"
    assert detect_language("અરજદાર સબસિડી માટે પાત્ર છે.")[0] == "guj_Gujr"
    assert detect_language("അപേക്ഷകൻ സബ്സിഡിക്ക് അർഹനാണ്.")[0] == "mal_Mlym"
    assert detect_language("ਬਿਨੈਕਾਰ ਸਬਸਿਡੀ ਲਈ ਯੋਗ ਹੈ।")[0] == "pan_Guru"
    assert detect_language("ଆବେଦନକାରୀ ସବସିଡି ପାଇଁ ଯୋଗ୍ୟ ଅଟନ୍ତି।")[0] == "ory_Orya"
    assert detect_language("درخواست گزار سبسڈی کے لیے اہل ہے۔")[0] == "urd_Arab"


def test_value_watch_pairs_and_isolation():
    val_data = json.loads((PROJECT_ROOT / "data" / "value_pairs.json").read_text(encoding="utf-8"))
    for pair in val_data["pairs"]:
        res = compare_values(pair["en_a"], pair["en_b"])
        assert res["has_difference"] is True
        assert res["status_message"] == VALUE_WATCH_ALERT

    same = compare_values("Grant is ₹5,000 on 2026-12-17.", "Grant is INR 5000 on 2026-12-17.")
    assert same["has_difference"] is False
    assert same["script_only_difference"] is False

    unicode_same = compare_values("Fee ₹5,000 on 9 September 2022.", "शुल्क रु. ५,००० दिनांक ९ सितंबर २०२२।")
    assert unicode_same["has_difference"] is False
    assert unicode_same["script_only_difference"] is True

    telugu_mismatch = compare_values("Limit is 500", "పరిమితి ౫౦౦౦")
    assert telugu_mismatch["has_difference"] is True


def test_reproducible_dev_test_splits_disjoint():
    splits_path = PROJECT_ROOT / "evaluation" / "splits.json"
    assert splits_path.is_file()
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    assert splits["dev_count"] == 200
    assert splits["test_count"] == 824
    assert len(set(splits["dev_ids"]) & set(splits["test_ids"])) == 0


def test_cosine_aligner_mutual_and_order_anomaly():
    # Orthogonal unit basis vectors in 4D for deterministic unit testing of aligner math
    a = np.eye(3, 4, dtype=np.float32)
    # Reordered target: [row1, row0, row2]
    b = np.array([a[1], a[0], a[2]], dtype=np.float32)

    sim = compute_similarity_matrix(a, b)
    assert sim.shape == (3, 3)

    res = align_clauses(["c0", "c1", "c2"], ["t0", "t1", "t2"], a, b, is_sequence=True)
    statuses = [m["status"] for m in res["matches"]]
    assert statuses[0] == "MATCH_CANDIDATE"
    assert statuses[1] == "POSSIBLE_ORDER_ANOMALY"
    assert statuses[2] == "MATCH_CANDIDATE"
    assert res["matches"][0]["suspicion_rank_score"] == pytest.approx(0.0, abs=1e-5)


def test_calibration_with_synthetic_unit_vectors(tmp_path, monkeypatch):
    monkeypatch.setattr("src.core.calibrate.THRESHOLDS_PATH", tmp_path / "thresholds.json")
    a = np.eye(4, dtype=np.float32)
    b = np.eye(4, dtype=np.float32)
    out = calibrate_thresholds(a, b)
    assert out["calibration_status"] == "calibrated_on_dev_partition"
    assert (tmp_path / "thresholds.json").is_file()


def test_evaluation_artifacts_exist_and_valid():
    results_path = PROJECT_ROOT / "evaluation" / "results.json"
    assert results_path.is_file()
    data = json.loads(results_path.read_text(encoding="utf-8"))
    assert data["param2_vectors_available"] is True
    assert data["report_a_parallel_retrieval"]["status"] == "completed"
    assert data["report_c_baselines"]["total_triples"] == 1024
    assert data["value_watch_audit"]["value_pairs_detected"] == 3
    for img in ["heatmap.png", "alignment_demo.png", "review_budget.png", "matryoshka.png"]:
        assert (PROJECT_ROOT / "evaluation" / img).is_file()


def test_app_import_and_fixture_loading_offline():
    import src.app as app_mod

    fixtures = app_mod.build_fixtures()
    assert len(fixtures) >= 3


def test_streamlit_apptest_offline():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("src/app.py", default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 3
    assert at.tabs[0].label == "DIFF STUDIO"
    assert at.tabs[1].label == "EVALUATION"
    assert at.tabs[2].label == "MODEL AUDIT"

