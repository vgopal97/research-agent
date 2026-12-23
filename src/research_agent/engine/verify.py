"""Verifier: every number in the drop must trace to a tool output (design doc). Pure code.

A number in the text is traced when some evidence row cited by that item (or, failing
that, any evidence row of the drop) contains a value that rounds to it. Percentages may
come from fractions (3.9% <- 0.0391). Dates, years, evidence/finding IDs and small counts
are not checked.
"""

from __future__ import annotations

import json
import re

NUM_RE = re.compile(
    r"(?<![\w.])([-+−]?)(\d{1,3}(?:,\d{2,3})+|\d+)(\.\d+)?\s*(%|x\b|bps\b|bp\b|k\b|m\b|mn\b|million\b|bn\b|b\b|billion\b|"
    r"cr\b|crore\b|lakh\b|tn\b|trillion\b)?", re.I)
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
ID_RE = re.compile(r"\b[EFH]\d+\b|#\d+")
SCALE = {"k": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9,
         "cr": 1e7, "crore": 1e7, "lakh": 1e5, "tn": 1e12, "trillion": 1e12}
_WORDS = r"(thousands?|millions?|mn|billions?|bn|crores?|cr|lakhs?|trillions?|tn)"
EV_NUM_RE = re.compile(rf"(-?\d+(?:\.\d+)?)(?:\s*{_WORDS}\b)?", re.I)
IN_UNITS_RE = re.compile(rf"\bin\s+(?:[A-Z]{{2,4}}\s+|₹\s*|rs\.?\s+|us\s+dollars\s+)?{_WORDS}\b", re.I)
MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
DAYMONTH_RE = re.compile(rf"\b\d{{1,2}}\s+{MONTHS}\b|\b{MONTHS}\s+\d{{1,2}}\b", re.I)


def numbers_in_text(text: str) -> list[dict]:
    """Numbers worth checking, with their unit and decimals."""
    clean = DATE_RE.sub(" ", text)
    clean = DAYMONTH_RE.sub(" ", clean)
    clean = ID_RE.sub(" ", clean)
    out = []
    for m in NUM_RE.finditer(clean):
        sign, whole, frac, unit = m.group(1), m.group(2), m.group(3) or "", (m.group(4) or "").lower()
        v = float(whole.replace(",", "") + frac)
        if sign in ("-", "−"):
            v = -v
        dec = len(frac) - 1 if frac else 0
        if not unit and not frac and (abs(v) <= 10 or 1900 <= v <= 2100):
            continue  # small counts and years
        out.append({"text": m.group(0).strip(), "value": v, "decimals": dec, "unit": unit})
    return out


def _unit(word: str) -> str:
    w = word.lower()
    return "k" if w.startswith("thousand") else w if w in SCALE else w.rstrip("s")


def numbers_in_evidence(content: str) -> list[float]:
    vals: list[float] = []

    def walk(o):
        if isinstance(o, bool):
            return
        if isinstance(o, (int, float)):
            vals.append(float(o))
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            text = o.replace(",", "")
            header = IN_UNITS_RE.search(text)      # a filing's table "in millions"
            table = SCALE[_unit(header.group(1))] if header else None
            for m in EV_NUM_RE.finditer(text):
                v = float(m.group(1))
                vals.append(v)
                if m.group(2):                     # "731 crore" in a filing's text
                    vals.append(v * SCALE[_unit(m.group(2))])
                elif table:
                    vals.append(v * table)
    try:
        walk(json.loads(content))
    except (TypeError, ValueError):
        walk(content or "")
    return vals


def _matches(n: dict, vals: list[float]) -> bool:
    v, dec, unit = n["value"], n["decimals"], n["unit"]
    tol = 0.5 * 10 ** -dec + 1e-9
    cands = [v]
    if unit == "%":
        cands = [v / 100, v]  # tools give fractions; SQL output may already be in percent
        tols = [tol / 100, tol]
    elif unit in ("bps", "bp"):
        cands, tols = [v / 1e4, v], [tol / 1e4, tol]
    elif unit in SCALE:
        cands, tols = [v * SCALE[unit]], [max(tol * SCALE[unit], abs(v * SCALE[unit]) * 0.005)]
    else:
        tols = [tol]
    for e in vals:
        for c, t in zip(cands, tols):
            if abs(e - c) <= t or abs(abs(e) - abs(c)) <= t:  # "fell 4.2%" vs -0.042
                return True
    return False


def check_text(text: str, cited: list[str], all_evidence: list[str]) -> list[dict]:
    """Returns the numbers in `text` that trace to no evidence."""
    cited_vals = [x for c in cited for x in numbers_in_evidence(c)]
    all_vals = None
    bad = []
    for n in numbers_in_text(text):
        if _matches(n, cited_vals):
            continue
        if all_vals is None:
            all_vals = [x for c in all_evidence for x in numbers_in_evidence(c)]
        if _matches(n, all_vals):
            n = {**n, "note": "found in uncited evidence"}
            continue
        bad.append(n)
    return bad
