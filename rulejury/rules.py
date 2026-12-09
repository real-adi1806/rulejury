"""The rules file: plain markdown, one rule per bullet, each with a short id in square brackets.

    # memory
    - [dmy-1] If any date in a list has a first number above 12, read every date as day/month/year.
    - [rows-2] Do not count header, comment or total lines as records. <!-- select +3, control -0 -->

The id is 1 to 24 letters, digits, dots, underscores or hyphens. A leading family name before the
last hyphen ("dmy" in "dmy-1") tells the jury which SELECT tasks to replay the rule on. HTML
comments are notes for people and are never shown to the model. Other lines are ignored, but a
bullet without an id is an error, so a rule can never be dropped silently.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_BULLET = re.compile(r"^\s*[-*]\s+(.*)$")
_ID = re.compile(r"^\[([A-Za-z0-9_.\-]{1,24})\]\s+(.+)$")
_COMMENT = re.compile(r"<!--(.*?)-->")
# Model-written text never reaches a file or a prompt with these characters (house style).
_DASHES = {chr(0x2014): ", ", chr(0x2013): "-"}


@dataclass(frozen=True)
class Rule:
    id: str
    text: str
    note: str = ""
    meta: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def family(self) -> str | None:
        return self.id.rsplit("-", 1)[0] if "-" in self.id else None


class RulesFileError(ValueError):
    pass


def scrub(text: str) -> str:
    for bad, good in _DASHES.items():
        text = text.replace(bad, good)
    return re.sub(r"\s+", " ", text).strip()


def parse_rules(text: str) -> list[Rule]:
    rules, seen = [], set()
    for n, line in enumerate(text.splitlines(), start=1):
        m = _BULLET.match(line)
        if not m:
            continue
        body = m.group(1).strip()
        notes = " ".join(c.strip() for c in _COMMENT.findall(body))
        body = _COMMENT.sub("", body).strip()
        if not body:
            continue
        mid = _ID.match(body)
        if not mid:
            raise RulesFileError(f"line {n}: a rule bullet needs an id, like '- [dmy-1] text'")
        rid, rtext = mid.group(1), mid.group(2).strip()
        if rid in seen:
            raise RulesFileError(f"line {n}: duplicate rule id {rid!r}")
        seen.add(rid)
        rules.append(Rule(rid, rtext, notes))
    return rules


def read_rules(path: Path | str | None) -> list[Rule]:
    if path is None:
        return []
    return parse_rules(Path(path).read_text())


def format_rules(rules: list[Rule], title: str = "memory", intro: str = "") -> str:
    lines = [f"# {title}", ""]
    if intro:
        lines += [intro, ""]
    for r in rules:
        note = f" <!-- {r.note} -->" if r.note else ""
        lines.append(f"- [{r.id}] {r.text}{note}")
    return "\n".join(lines) + "\n"


def write_rules(path: Path | str, rules: list[Rule], title: str = "memory", intro: str = "") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_rules(rules, title, intro))


def clean_rule_text(reply: str) -> str:
    """First non-empty line of a rule writer's reply, without bullets, labels or quotes."""
    lines = [ln.strip() for ln in (reply or "").splitlines() if ln.strip()]
    s = lines[0] if lines else ""
    s = re.sub(r"^([-*]|\d+[.)])\s+", "", s)
    s = re.sub(r"^\**rule\**\s*[:.]\s*", "", s, flags=re.IGNORECASE)
    s = s.strip(" \"'`*")
    return scrub(s)[:300]
