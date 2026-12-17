"""Deterministic Value Watch checker for currency, numbers, percentages, dates, and years.

Features:
- Unicode decimal digit normalisation (Devanagari ०-९, Telugu ౦-౯, Arabic-Indic, etc. -> ASCII 0-9).
- Separates real numeric mismatches from script/formatting-only differences.
- Supports English, Hindi, and Telugu month names and percentage words.
- Strictly deterministic: MUST NEVER alter similarity scores, rankings, or matching decisions.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any

VALUE_WATCH_ALERT = "Literal difference detected — requires human verification."

_MONTH_MAP: dict[str, str] = {
    # English
    "jan": "01", "january": "01",
    "feb": "02", "february": "02",
    "mar": "03", "march": "03",
    "apr": "04", "april": "04",
    "may": "05",
    "jun": "06", "june": "06",
    "jul": "07", "july": "07",
    "aug": "08", "august": "08",
    "sep": "09", "sept": "09", "september": "09",
    "oct": "10", "october": "10",
    "nov": "11", "november": "11",
    "dec": "12", "december": "12",
    # Hindi (Devanagari)
    "जनवरी": "01",
    "फरवरी": "02", "फ़रवरी": "02",
    "मार्च": "03",
    "अप्रैल": "04",
    "मई": "05",
    "जून": "06",
    "जुलाई": "07",
    "अगस्त": "08",
    "सितंबर": "09", "सितम्बर": "09",
    "अक्टूबर": "10", "अक्तूबर": "10",
    "नवंबर": "11", "नवम्बर": "11",
    "दिसंबर": "12", "दिसम्बर": "12",
    # Telugu
    "జనవరి": "01",
    "ఫిబ్రవరి": "02",
    "మార్చి": "03",
    "ఏప్రిల్": "04",
    "మే": "05",
    "జూన్": "06",
    "జులై": "07", "జూలై": "07",
    "ఆగస్టు": "08",
    "సెప్టెంబర్": "09",
    "అక్టోబర్": "10",
    "నవంబర్": "11",
    "డిసెంబర్": "12",
}

_MONTH_ALT = "|".join(sorted((re.escape(k) for k in _MONTH_MAP), key=len, reverse=True))

_CURRENCY_RE = re.compile(
    r"(?:₹|Rs\.?|INR|USD|\$|EUR|€|GBP|£|रु\.?)\s*\d[\d,]*(?:\.\d+)?",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"\d[\d,]*(?:\.\d+)?\s*(?:%|percent|प्रतिशत|శాతం)", re.IGNORECASE)
_DATE_ISO_RE = re.compile(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b")
_DATE_DMY_RE = re.compile(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b")
_DATE_TEXT_DMY_RE = re.compile(
    rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_ALT})[,\s]+(\d{{4}})(?!\d)",
    re.IGNORECASE,
)
_DATE_TEXT_MDY_RE = re.compile(
    rf"({_MONTH_ALT})\s+(\d{{1,2}})(?:st|nd|rd|th)?[,\s]+(\d{{4}})(?!\d)",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_NUMBER_ORDINAL_RE = re.compile(r"(?<!\d)(\d[\d,]*(?:\.\d+)?)(?:st|nd|rd|th|वें|वां|वीं)?", re.IGNORECASE)

_CURRENCY_SYMBOL_MAP = {
    "₹": "INR",
    "rs.": "INR",
    "rs": "INR",
    "inr": "INR",
    "रु.": "INR",
    "रु": "INR",
    "$": "USD",
    "usd": "USD",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
}


@dataclass(frozen=True)
class ExtractedValues:
    currencies: list[str]
    percentages: list[str]
    dates: list[str]
    years: list[str]
    numbers: list[str]
    has_non_ascii_digits: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_unicode_digits(text: str) -> tuple[str, bool]:
    """Convert all Unicode decimal digits (Nd) to ASCII '0'-'9' and flag script digits."""
    out: list[str] = []
    has_non_ascii = False
    for ch in text:
        if "0" <= ch <= "9":
            out.append(ch)
        elif unicodedata.category(ch) == "Nd":
            out.append(str(unicodedata.digit(ch)))
            has_non_ascii = True
        else:
            out.append(ch)
    return "".join(out), has_non_ascii


def _norm_number(raw: str) -> str:
    cleaned = raw.replace(",", "").strip()
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned or "0"


def _norm_currency(raw: str) -> str:
    m = re.match(
        r"^(₹|Rs\.?|INR|USD|\$|EUR|€|GBP|£|रु\.?)\s*(\d[\d,]*(?:\.\d+)?)$",
        raw.strip(),
        re.IGNORECASE,
    )
    if not m:
        return raw.strip()
    sym = _CURRENCY_SYMBOL_MAP.get(m.group(1).lower(), m.group(1).upper())
    return f"{sym}:{_norm_number(m.group(2))}"


def extract_values(text: str) -> ExtractedValues:
    """Deterministically extract Unicode-normalised literal values from text."""
    working, has_non_ascii = normalize_unicode_digits(text)

    currencies: list[str] = []
    for m in _CURRENCY_RE.finditer(working):
        currencies.append(_norm_currency(m.group(0)))
    working = _CURRENCY_RE.sub(" ", working)

    percentages: list[str] = []
    for m in _PERCENT_RE.finditer(working):
        num_m = re.search(r"\d[\d,]*(?:\.\d+)?", m.group(0))
        if num_m:
            percentages.append(f"{_norm_number(num_m.group(0))}%")
    working = _PERCENT_RE.sub(" ", working)

    dates: list[str] = []
    for m in _DATE_ISO_RE.finditer(working):
        parts = re.split(r"[-/]", m.group(0))
        dates.append(f"{parts[0].zfill(4)}-{parts[1].zfill(2)}-{parts[2].zfill(2)}")
    working = _DATE_ISO_RE.sub(" ", working)

    for m in _DATE_DMY_RE.finditer(working):
        parts = re.split(r"[-/]", m.group(0))
        dates.append(f"{parts[2].zfill(4)}-{parts[1].zfill(2)}-{parts[0].zfill(2)}")
    working = _DATE_DMY_RE.sub(" ", working)

    for m in _DATE_TEXT_DMY_RE.finditer(working):
        d, mon, y = m.groups()
        dates.append(f"{y}-{_MONTH_MAP.get(mon.lower(), mon)}-{d.zfill(2)}")
    working = _DATE_TEXT_DMY_RE.sub(" ", working)

    for m in _DATE_TEXT_MDY_RE.finditer(working):
        mon, d, y = m.groups()
        dates.append(f"{y}-{_MONTH_MAP.get(mon.lower(), mon)}-{d.zfill(2)}")
    working = _DATE_TEXT_MDY_RE.sub(" ", working)

    years: list[str] = []
    for m in _YEAR_RE.finditer(working):
        years.append(m.group(0))
    working = _YEAR_RE.sub(" ", working)

    numbers: list[str] = []
    for m in _NUMBER_ORDINAL_RE.finditer(working):
        numbers.append(_norm_number(m.group(1)))

    return ExtractedValues(
        currencies=sorted(set(currencies)),
        percentages=sorted(set(percentages)),
        dates=sorted(set(dates)),
        years=sorted(set(years)),
        numbers=sorted(set(numbers)),
        has_non_ascii_digits=has_non_ascii,
    )


def compare_values(source_text: str, target_text: str) -> dict[str, Any]:
    """Compare literal values while distinguishing real numeric mismatches from script differences."""
    src = extract_values(source_text)
    tgt = extract_values(target_text)

    diffs: list[dict[str, Any]] = []
    for field in ("currencies", "percentages", "dates", "years", "numbers"):
        s_vals = set(getattr(src, field))
        t_vals = set(getattr(tgt, field))
        if s_vals != t_vals:
            diffs.append(
                {
                    "category": field,
                    "source_only": sorted(s_vals - t_vals),
                    "target_only": sorted(t_vals - s_vals),
                }
            )

    has_diff = len(diffs) > 0
    script_only_difference = (not has_diff) and (src.has_non_ascii_digits != tgt.has_non_ascii_digits)

    return {
        "has_difference": has_diff,
        "script_only_difference": script_only_difference,
        "status_message": VALUE_WATCH_ALERT if has_diff else "No literal value difference detected.",
        "source_values": src.to_dict(),
        "target_values": tgt.to_dict(),
        "differences": diffs,
    }
