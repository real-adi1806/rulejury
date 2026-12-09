"""The splits, fixed before any model run, and the guard that keeps each phase on its own split.

  TRAIN    6 seeds per rule family per pipeline (three pipelines, disjoint seeds): mistakes here
           become candidate rules
  SELECT   10 seeds per rule family: each rule is replayed on its own family here
  CONTROL  10 seeds per control family plus 2 per rule family: a rule must not break these
  TEST     30 seeds per family, all ten families: used only for the final comparison
"""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from .tasks import CONTROL_FAMILIES, RULE_FAMILIES, TEST_ONLY_TEMPLATE, make_task

PIPELINES = (0, 1, 2)
TRAIN_SEEDS = {p: list(range(10 * p, 10 * p + 6)) for p in PIPELINES}
SELECT_SEEDS = list(range(100, 110))
CONTROL_SEEDS_CONTROL_FAMILY = list(range(200, 210))
CONTROL_SEEDS_RULE_FAMILY = [300, 301]
TEST_SEEDS = list(range(1000, 1030))

# The keep or delete rule, fixed before any run.
MIN_SELECT_GAIN = 2       # a rule must turn at least 2 more of its 10 SELECT tasks into passes
MAX_CONTROL_LOSS = 1      # and may cost at most 1 CONTROL task, net
MAX_RULES_PER_FAMILY = 3  # rules written per family per pipeline, from the first failures by seed

PHASE_SPLITS = {"learn": {"train"}, "jury": {"select", "control"}, "evaluate": {"test"},
                "any": {"train", "select", "control", "test", "probe"}}


class SplitLeak(RuntimeError):
    pass


def check_phase(phase: str, tasks: list[dict]) -> None:
    allowed = PHASE_SPLITS[phase]
    bad = sorted({t["split"] for t in tasks} - allowed)
    if bad:
        raise SplitLeak(f"phase {phase!r} may only see {sorted(allowed)}, got tasks from {bad}")


def _make_unique(family: str, seed: int, split: str, seen: set[str]) -> dict:
    """A seed whose prompt already exists in an earlier set is redrawn deterministically (the
    redraw counter is part of the random seed and is stored with the task)."""
    for redraw in range(50):
        task = make_task(family, seed, split, redraw=redraw)
        if task["prompt"] not in seen:
            seen.add(task["prompt"])
            return task
    raise SplitLeak(f"could not make a unique prompt for {family} seed {seed}")


def build_sets() -> dict[str, list[dict]]:
    seen: set[str] = set()
    plan = [(f"train_p{p}", "train", [(f, s) for f in RULE_FAMILIES for s in TRAIN_SEEDS[p]]) for p in PIPELINES]
    plan.append(("select", "select", [(f, s) for f in RULE_FAMILIES for s in SELECT_SEEDS]))
    plan.append(("control", "control", [(f, s) for f in CONTROL_FAMILIES for s in CONTROL_SEEDS_CONTROL_FAMILY]
                 + [(f, s) for f in RULE_FAMILIES for s in CONTROL_SEEDS_RULE_FAMILY]))
    plan.append(("test", "test", [(f, s) for f in RULE_FAMILIES + CONTROL_FAMILIES for s in TEST_SEEDS]))
    sets = {name: [_make_unique(f, s, split, seen) for f, s in pairs] for name, split, pairs in plan}
    check_disjoint(sets)
    return sets


def check_disjoint(sets: dict[str, list[dict]]) -> None:
    """No prompt text may appear twice, within a set or across sets."""
    owner: dict[str, str] = {}
    for name, rows in sets.items():
        for t in rows:
            if t["prompt"] in owner:
                raise SplitLeak(f"task {t['id']} in {name} has the same prompt as a task in {owner[t['prompt']]}")
            owner[t["prompt"]] = name


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_splits(task_dir: Path, spec_path: Path, force: bool = False) -> dict:
    if spec_path.exists() and not force:
        raise FileExistsError(f"{spec_path} exists; splits are frozen (use --force only before any model run)")
    sets = build_sets()
    files = {}
    for name, rows in sets.items():
        path = Path(task_dir) / f"{name}.jsonl"
        write_jsonl(path, rows)
        files[name] = {"file": path.name, "n": len(rows), "sha256": _sha(path)}
    spec = {
        "written_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "rule_families": list(RULE_FAMILIES), "control_families": list(CONTROL_FAMILIES),
        "seeds": {"train": {str(p): TRAIN_SEEDS[p] for p in PIPELINES}, "select": SELECT_SEEDS,
                  "control_control_families": CONTROL_SEEDS_CONTROL_FAMILY,
                  "control_rule_families": CONTROL_SEEDS_RULE_FAMILY, "test": TEST_SEEDS,
                  "probe_design_only": "9000 and up"},
        "templates": f"train, select and control use template seed % 2; test uses seed % 3, so template "
                     f"{TEST_ONLY_TEMPLATE} appears only in test",
        "keep_rule": {"min_select_gain": MIN_SELECT_GAIN, "max_control_loss": MAX_CONTROL_LOSS,
                      "max_rules_per_family": MAX_RULES_PER_FAMILY},
        "files": files,
    }
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    return spec


def verify_splits(task_dir: Path, spec_path: Path) -> dict:
    """Every task file still matches the hash written when the splits were frozen."""
    spec = json.loads(Path(spec_path).read_text())
    for name, meta in spec["files"].items():
        got = _sha(Path(task_dir) / meta["file"])
        if got != meta["sha256"]:
            raise SplitLeak(f"{meta['file']} changed after the splits were frozen")
    return spec
