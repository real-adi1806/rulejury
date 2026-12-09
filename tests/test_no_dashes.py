"""House style: no em dashes or en dashes in any text file of the repo, as characters, HTML
entities or (in data files) JSON escapes. The banned strings are built from code points so this
file does not contain them either."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# runs/ is the gitignored output of `rulejury replicate` on the reader's own machine; it never ships
SKIP_DIRS = {".venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", "runs"}
TEXT = {".py", ".md", ".json", ".jsonl", ".toml", ".txt", ".csv", ".cfg", ".yml", ".yaml", ".svg", ""}
EM, EN = chr(0x2014), chr(0x2013)
AMP = chr(38)
BAD = [EM, EN, AMP + "mdash;", AMP + "ndash;", AMP + "#8212;", AMP + "#8211;", AMP + "#x2014;", AMP + "#x2013;"]
# in data files a JSON escape renders as a dash; in source code it is how the scrubber names them
DATA_ESCAPES = ["\\" + "u2014", "\\" + "u2013"]
DATA = {".json", ".jsonl", ".csv"}


def _files(root: Path):
    for p in root.rglob("*"):
        if p.is_file() and not SKIP_DIRS & set(p.relative_to(root).parts) and p.suffix in TEXT and p.name != "uv.lock":
            yield p


def find_dashes(root: Path) -> list[str]:
    hits = []
    for p in _files(root):
        text = p.read_text(errors="replace")
        for bad in BAD + (DATA_ESCAPES if p.suffix in DATA else []):
            if bad in text:
                hits.append(f"{p.relative_to(root)}: {bad!r}")
    return hits


def test_no_em_or_en_dashes_anywhere():
    hits = find_dashes(ROOT)
    assert not hits, hits


def test_the_guard_can_fire(tmp_path):
    (tmp_path / "a.md").write_text("one " + EM + " two")
    (tmp_path / "b.md").write_text("one " + AMP + "ndash; two")
    (tmp_path / "c.json").write_text('{"x": "one ' + "\\" + 'u2013 two"}')
    (tmp_path / "ok.md").write_text("one - two")
    hits = find_dashes(tmp_path)
    assert len(hits) == 3 and not any("ok.md" in h for h in hits)
