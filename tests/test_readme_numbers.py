"""The README's headline numbers must be the ones in results/results.json."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_headline_numbers_come_from_results():
    res = json.loads((ROOT / "results" / "results.json").read_text())
    readme = " ".join((ROOT / "README.md").read_text().split())  # line wrapping does not matter
    h, d = res["headline"], res["pooled"]["diffs"]
    for key in ("none_rate", "naive_rate", "tested_rate"):
        assert f"{h[key] * 100:.1f}%" in readme, key
    for key in ("tested_minus_none", "tested_minus_naive", "naive_minus_none"):
        x = d[key]
        assert f"{x['diff'] * 100:+.1f} points" in readme, key
        assert f"{x['lo'] * 100:.1f} to {x['hi'] * 100:+.1f}" in readme, key
    assert f"{sum(h['rules_naive_per_pipeline'])} rules written" in readme
    kept = ", ".join(map(str, h["rules_tested_per_pipeline"][:-1])) + f" and {h['rules_tested_per_pipeline'][-1]}"
    assert f"kept {kept} of them" in readme
    c = res["claude"]
    assert f"{c['sessions_logged']} `claude -p` sessions" in readme
    for arm in ("none", "naive", "tested"):
        a = c["stages"]["main"]["arms"][arm]["all"]
        assert f"{a['k']}/{a['n']}" in readme and f"{a['rate'] * 100:.1f}%" in readme


EMAIL = re.compile(r"[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.]+")
PUBLIC_URL = "github.com/real-adi1806"  # the public repo URL is meant to be in the docs

# Generic strings that should never appear in a pushable file. Nothing here depends on where a
# stranger cloned the repo, who they are or what their folders are called.
AUTHOR_STRINGS = [
    "/Users/", "/home/", "/private/tmp", "real-adi1806", "gmail", "scratchpad", "claude-501",
]
# The author can add personal strings (one per line) in tests/.private_terms.txt, which is
# gitignored, so the check covers them locally without publishing them.
_PRIVATE = ROOT / "tests" / ".private_terms.txt"
if _PRIVATE.exists():
    AUTHOR_STRINGS += [s.strip() for s in _PRIVATE.read_text().splitlines() if s.strip()]


def test_no_home_paths_or_personal_details_in_pushable_files():
    bad = AUTHOR_STRINGS
    hits = []
    for p in ROOT.rglob("*"):
        parts = set(p.relative_to(ROOT).parts)
        if p.is_file() and not parts & {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"} and p.suffix in {
                ".py", ".md", ".json", ".jsonl", ".csv", ".toml", ".txt", ""}:
            if p.name in {"test_readme_numbers.py", ".private_terms.txt"}:
                continue
            text = p.read_text(errors="replace")
            text = text.replace(PUBLIC_URL, "github.com/")
            hits += [f"{p.name}: {b}" for b in bad if b in text]
            hits += [f"{p.name}: email address" for _ in EMAIL.findall(text)[:1]]
    assert not hits, hits
