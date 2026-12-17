"""Deterministic multilingual clause/sentence splitter and script-based language detector.

Pure rule-based segmentation and Unicode script detection — uses no AI models.
"""

from __future__ import annotations

import re

LANG_LABELS: dict[str, str] = {
    "eng_Latn": "English (eng_Latn)",
    "hin_Deva": "Hindi (hin_Deva)",
    "tel_Telu": "Telugu (tel_Telu)",
    "tam_Taml": "Tamil (tam_Taml)",
    "mar_Deva": "Marathi (mar_Deva)",
    "ben_Beng": "Bengali (ben_Beng)",
    "kan_Knda": "Kannada (kan_Knda)",
    "guj_Gujr": "Gujarati (guj_Gujr)",
    "mal_Mlym": "Malayalam (mal_Mlym)",
    "pan_Guru": "Punjabi (pan_Guru)",
    "ory_Orya": "Odia (ory_Orya)",
    "urd_Arab": "Urdu (urd_Arab)",
}

# Protect common abbreviations and decimal numbers from naive period splitting
_ABBREV_PATTERN = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|Rs|No|Art|Sec|Para|Cl|Fig|Vol|vs|etc|e\.g|i\.e|U\.S|U\.K)\.",
    re.IGNORECASE,
)
_DECIMAL_PATTERN = re.compile(r"(?<=\d)\.(?=\d)")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?।॥;۔])\s+")

_MARATHI_CUES = ("आहे", "नाही", "आणि", "च्या", "मध्ये", "किंवा", "ळ")
_HINDI_CUES = ("है", "नहीं", "और", "के", "में", "का", "की", "हैं")


def detect_language(text: str) -> tuple[str, str]:
    """Deterministically detect language code from Unicode script blocks and lexical cues."""
    if not text or not text.strip():
        return "eng_Latn", LANG_LABELS["eng_Latn"]

    counts: dict[str, int] = {
        "Latn": 0,
        "Deva": 0,
        "Telu": 0,
        "Taml": 0,
        "Beng": 0,
        "Knda": 0,
        "Gujr": 0,
        "Mlym": 0,
        "Guru": 0,
        "Orya": 0,
        "Arab": 0,
    }
    for ch in text:
        cp = ord(ch)
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            counts["Latn"] += 1
        elif 0x0900 <= cp <= 0x097F:
            counts["Deva"] += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            counts["Telu"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["Taml"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            counts["Beng"] += 1
        elif 0x0C80 <= cp <= 0x0CFF:
            counts["Knda"] += 1
        elif 0x0A80 <= cp <= 0x0AFF:
            counts["Gujr"] += 1
        elif 0x0D00 <= cp <= 0x0D7F:
            counts["Mlym"] += 1
        elif 0x0A00 <= cp <= 0x0A7F:
            counts["Guru"] += 1
        elif 0x0B00 <= cp <= 0x0B7F:
            counts["Orya"] += 1
        elif 0x0600 <= cp <= 0x06FF:
            counts["Arab"] += 1

    top_script = max(counts, key=lambda k: counts[k])
    if counts[top_script] == 0:
        return "eng_Latn", LANG_LABELS["eng_Latn"]

    if top_script == "Deva":
        mar_hits = sum(text.count(w) for w in _MARATHI_CUES)
        hin_hits = sum(text.count(w) for w in _HINDI_CUES)
        code = "mar_Deva" if mar_hits > hin_hits else "hin_Deva"
        return code, LANG_LABELS[code]

    script_map = {
        "Latn": "eng_Latn",
        "Telu": "tel_Telu",
        "Taml": "tam_Taml",
        "Beng": "ben_Beng",
        "Knda": "kan_Knda",
        "Gujr": "guj_Gujr",
        "Mlym": "mal_Mlym",
        "Guru": "pan_Guru",
        "Orya": "ory_Orya",
        "Arab": "urd_Arab",
    }
    code = script_map[top_script]
    return code, LANG_LABELS[code]


def split_clauses(text: str, lang: str = "eng_Latn") -> list[str]:
    """Split input document text into clean non-empty clauses deterministically."""
    if not text or not text.strip():
        return []

    clauses: list[str] = []
    for block in text.splitlines():
        line = block.strip()
        if not line:
            continue

        protected = _ABBREV_PATTERN.sub(lambda m: m.group(0).replace(".", "<DOT>"), line)
        protected = _DECIMAL_PATTERN.sub("<DOT>", protected)

        parts = _SENTENCE_BOUNDARY.split(protected)
        for part in parts:
            restored = part.replace("<DOT>", ".").strip()
            if restored:
                clauses.append(restored)

    return clauses
