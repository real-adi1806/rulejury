"""Graders. Code decides every pass or fail; no model grades anything.

A grader is a dict stored with the task: {"type": ..., "answer": ...}.
  exact   cleaned last line equals the answer, case and surrounding quotes ignored
  month   cleaned last line starts with the month name (or its three-letter form)
  number  the last number in the cleaned last line equals the answer (tolerance 1e-6)
  json    the whole reply parses as a JSON object equal to the answer (code fences fail)
"""
from __future__ import annotations

import json
import re

_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_STRIP = " \t\r\n.`'\"*"


def last_line(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def clean(text: str) -> str:
    s = last_line(text)
    s = re.sub(r"^(final\s+)?answer\s*[:=]\s*", "", s, flags=re.IGNORECASE)
    return s.strip(_STRIP)


def parse_number(text: str) -> float | None:
    s = _THOUSANDS.sub("", clean(text))
    found = _NUM.findall(s)
    return float(found[-1]) if found else None


def grade(grader: dict, reply: str) -> bool:
    kind, ans = grader["type"], grader["answer"]
    if kind == "exact":
        return clean(reply).lower() == str(ans).lower()
    if kind == "month":
        s = clean(reply).lower()
        name = str(ans).lower()
        return s == name or s.startswith(name + " ") or s == name[:3] or s.startswith(name[:3] + " ")
    if kind == "number":
        got = parse_number(reply)
        return got is not None and abs(got - float(ans)) <= 1e-6
    if kind == "json":
        try:
            obj = json.loads((reply or "").strip())
        except (json.JSONDecodeError, TypeError):
            return False
        return isinstance(obj, dict) and obj == ans
    raise ValueError(f"unknown grader type {kind!r}")
