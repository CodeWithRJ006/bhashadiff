"""Harvest 12-language aligned sample (100 rows) from mteb/IN22-Gen using local Param 2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.local_embedder import embed_local

EXTRA_LANGS = [
    ("tam_Taml", "ta"),
    ("mar_Deva", "mr"),
    ("ben_Beng", "bn"),
    ("kan_Knda", "kn"),
    ("guj_Gujr", "gu"),
    ("mal_Mlym", "ml"),
    ("pan_Guru", "pa"),
    ("ory_Orya", "or"),
    ("urd_Arab", "ur"),
]
ALL_12_COLS = [
    "eng_Latn", "hin_Deva", "tel_Telu",
    "tam_Taml", "mar_Deva", "ben_Beng",
    "kan_Knda", "guj_Gujr", "mal_Mlym",
    "pan_Guru", "ory_Orya", "urd_Arab",
]


def main(n_rows: int = 100) -> None:
    ds = load_dataset("mteb/IN22-Gen", split="test")
    sample_rows = []
    for idx in range(n_rows):
        row = ds[idx]
        rec = {"id": f"in22_gen_test_{idx:04d}"}
        for col in ALL_12_COLS:
            rec[col] = row[col].strip()
        sample_rows.append(rec)

    out_jsonl = PROJECT_ROOT / "data" / "multilingual_in22_sample.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec in sample_rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    cache_dir = PROJECT_ROOT / "cache"
    en_vecs = np.load(cache_dir / "embeddings_en.npy", allow_pickle=False)[:n_rows]
    hi_vecs = np.load(cache_dir / "embeddings_hi.npy", allow_pickle=False)[:n_rows]
    te_vecs = np.load(cache_dir / "embeddings_te.npy", allow_pickle=False)[:n_rows]

    lang_metrics = {}

    def eval_100(q: np.ndarray, c: np.ndarray) -> dict:
        sim = q @ c.T
        ranks = np.argsort(-sim, axis=1)
        r1 = sum(1 for i in range(n_rows) if ranks[i][0] == i)
        r5 = sum(1 for i in range(n_rows) if i in ranks[i][:5])
        mrr = sum(1.0 / (int(np.where(ranks[i] == i)[0][0]) + 1) for i in range(n_rows))
        return {"queries": n_rows, "recall_at_1": round(r1 / n_rows, 4), "recall_at_5": round(r5 / n_rows, 4), "mrr": round(mrr / n_rows, 4)}

    lang_metrics["eng_to_hin"] = eval_100(en_vecs, hi_vecs)
    lang_metrics["eng_to_tel"] = eval_100(en_vecs, te_vecs)

    for col, short in EXTRA_LANGS:
        texts = [r[col] for r in sample_rows]
        vecs = embed_local(texts, purpose=f"harvest_in22_{short}_100", batch_size=32)
        out_npy = cache_dir / f"embeddings_{short}.npy"
        tmp_npy = out_npy.with_name(out_npy.name + ".tmp")
        with open(tmp_npy, "wb") as f:
            np.save(f, vecs.astype(np.float32, copy=False))
        tmp_npy.replace(out_npy)
        lang_metrics[f"eng_to_{short}"] = eval_100(en_vecs, vecs)

    out_eval = PROJECT_ROOT / "evaluation" / "multilingual_12lang.json"
    out_eval.write_text(json.dumps({"n_rows": n_rows, "languages": ALL_12_COLS, "metrics": lang_metrics}, indent=2), encoding="utf-8")
    print(json.dumps(lang_metrics, indent=2))


if __name__ == "__main__":
    main(100)
