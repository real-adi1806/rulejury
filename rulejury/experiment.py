"""The whole experiment: learn and judge rules in each pipeline, then compare memories on TEST.

Order is enforced: the splits must already be frozen (and unchanged), all learning and judging
happens before any TEST task is sent, and the start time of every phase is logged.
"""
from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

from .jury import jury, kept_rules, learn
from .prompts import SOLVER_SYSTEM, solver_system
from .rules import Rule, read_rules, write_rules
from .runner import Store, run_many
from .splits import PIPELINES, read_jsonl, verify_splits

CANDIDATES_INTRO = ("Every rule the model wrote from its own TRAIN mistakes. Used as is, this is the "
                    "naive memory.")
TESTED_INTRO = "Only the rules that passed the jury. This is the tested memory."


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def load_sets(root: Path) -> dict[str, list[dict]]:
    return {p.stem: read_jsonl(p) for p in sorted((root / "tasks").glob("*.jsonl"))}


def arm_memories(root: Path, pipeline: int) -> dict[str, list[Rule]]:
    d = root / "rules" / f"p{pipeline}"
    tested = read_rules(d / "tested.md")
    arms = {"none": [], "naive": read_rules(d / "candidates.md"), "tested": tested}
    for r in tested:
        arms[f"tested_minus:{r.id}"] = [x for x in tested if x.id != r.id]
    return arms


def memory_size(model, rules: list[Rule]) -> dict:
    texts = [r.text for r in rules]
    block = solver_system(texts)[len(SOLVER_SYSTEM):]
    return {"rules": len(rules), "chars": len(block), "tokens": model.count_tokens(block)}


def run_experiment(model, root: Path, pipelines=PIPELINES, model_meta: dict | None = None,
                   stop_after: str = "evaluate", ablate: bool = True) -> dict:
    """Resumable: candidates and verdicts already on disk are reused, never rewritten."""
    root = Path(root)
    spec = verify_splits(root / "tasks", root / "splits" / "splits.json")
    log = {"splits_written_utc": spec["written_utc"], "phases": []}
    store = Store(root / "results" / "raw", model.name)
    sets = load_sets(root)
    t0 = time.time()

    log["phases"].append({"phase": "learn", "start_utc": _now()})
    candidates = {}
    for p in pipelines:
        d = root / "rules" / f"p{p}"
        if (d / "candidates.md").exists():
            candidates[p] = read_rules(d / "candidates.md")
            continue
        cands = learn(model, store, sets[f"train_p{p}"])
        candidates[p] = cands
        write_rules(d / "candidates.md", cands, f"candidate rules, pipeline {p}", CANDIDATES_INTRO)
        (d / "candidates.json").write_text(json.dumps([{"id": r.id, "text": r.text, **r.meta} for r in cands],
                                                      indent=1) + "\n")

    log["phases"].append({"phase": "jury", "start_utc": _now()})
    for p in pipelines:
        d = root / "rules" / f"p{p}"
        if (d / "verdicts.json").exists():
            continue
        verdicts = jury(model, store, candidates[p], sets["select"], sets["control"])
        (d / "verdicts.json").write_text(json.dumps(verdicts, indent=1) + "\n")
        write_rules(d / "tested.md", kept_rules(candidates[p], verdicts), f"tested memory, pipeline {p}", TESTED_INTRO)

    jobs, sizes = [], {}
    if stop_after == "evaluate":
        log["phases"].append({"phase": "evaluate", "start_utc": _now()})
        for p in pipelines:
            arms = arm_memories(root, p)
            jobs += [(sets["test"], rules) for arm, rules in arms.items() if ablate or ":" not in arm]
            sizes[str(p)] = {arm: memory_size(model, rules) for arm, rules in arms.items() if ":" not in arm}
        run_many(model, store, jobs, phase="evaluate")
    log["phases"].append({"phase": "done", "start_utc": _now()})

    meta = {"model": model.name, **(model_meta or {}), "pipelines": list(pipelines), "memory_sizes": sizes,
            "model_calls_this_invocation": model.calls, "wall_seconds_this_invocation": round(time.time() - t0, 1),
            "log": log}
    out = root / "results" / f"run_meta_{model.name}_{stop_after}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=1) + "\n")
    return meta
