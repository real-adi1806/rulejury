"""Rerun the whole experiment on another model, in a folder of its own.

    uv run rulejury replicate --model mlx:<hugging face path> [--smoke]

The frozen task files are copied into runs/<model label>/ (with --smoke, only the first few tasks
of each family per split, and one run instead of three). Then learn, jury and TEST run exactly as
in the main experiment, and the same results.json is written inside that folder. The stored
results in results/ are never read or changed. A run that stops resumes from the replies on disk.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from .experiment import run_experiment
from .report import build_report
from .splits import PIPELINES, _sha, read_jsonl, verify_splits, write_jsonl

# Smoke mode: tasks kept per family in each split. Enough to send every kind of call (answer,
# write a rule, judge it, compare memories), far too few for the numbers to mean anything.
SMOKE_PER_FAMILY = {"train": 2, "select": 2, "control": 1, "test": 2}
SMOKE_PIPELINES = (0,)


def default_out(root: Path, label: str, smoke: bool) -> Path:
    return Path(root) / "runs" / (f"{label}-smoke" if smoke else label)


def first_per_family(rows: list[dict], n: int) -> list[dict]:
    seen: dict[str, int] = {}
    out = []
    for t in rows:
        if seen.get(t["family"], 0) < n:
            seen[t["family"]] = seen.get(t["family"], 0) + 1
            out.append(t)
    return out


def make_workspace(root: Path, out: Path, label: str, smoke: bool) -> None:
    """Copy (or, for a smoke test, cut down) the frozen task files into `out`. Reusing a folder is
    allowed only for the same model and mode, so a resumed run never mixes two experiments."""
    root, out = Path(root), Path(out)
    stamp = {"model": label, "smoke": smoke}
    stamp_path = out / "workspace.json"
    if stamp_path.exists():
        have = json.loads(stamp_path.read_text())
        if have != stamp:
            raise SystemExit(f"rulejury: {out} holds a run for {have}, not {stamp}; pick another --out")
        verify_splits(out / "tasks", out / "splits" / "splits.json")
        return
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"rulejury: {out} is not empty and was not made by replicate; pick another --out")
    spec = verify_splits(root / "tasks", root / "splits" / "splits.json")
    files = {}
    for name, meta in spec["files"].items():
        src, dst = root / "tasks" / meta["file"], out / "tasks" / meta["file"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if smoke:
            rows = read_jsonl(src)
            write_jsonl(dst, first_per_family(rows, SMOKE_PER_FAMILY[rows[0]["split"]]))
        else:
            shutil.copyfile(src, dst)
        files[name] = {**meta, "n": len(read_jsonl(dst)), "sha256": _sha(dst)}
    new_spec = {**spec, "files": files, "smoke": smoke}
    (out / "splits").mkdir(parents=True, exist_ok=True)
    (out / "splits" / "splits.json").write_text(json.dumps(new_spec, indent=2) + "\n")
    stamp_path.write_text(json.dumps(stamp) + "\n")


def replicate(model, root: Path, out: Path, smoke: bool, pipelines=None) -> dict:
    """Learn, judge and compare memories for `model` inside `out`, then build its results.json."""
    t0 = time.time()
    pipes = tuple(pipelines) if pipelines else (SMOKE_PIPELINES if smoke else PIPELINES)
    meta = {"model_path": model.path, "model_revision": model.revision} if hasattr(model, "path") else {}
    run_experiment(model, out, pipelines=pipes, model_meta=meta, stop_after="evaluate", ablate=not smoke)
    res = build_report(out, model.name)
    res["replicate_seconds"] = round(time.time() - t0, 1)
    return res


def summary_lines(res: dict, out: Path, smoke: bool) -> list[str]:
    h, pooled, pipes = res["headline"], res["pooled"], res["pipelines"]
    lines = [f"model {res['model']['name']}: {h['pipelines']} run(s), {h['test_tasks']} TEST tasks, "
             f"{res['replicate_seconds']} s"]
    if smoke:
        lines.append("smoke test: this checks that every step runs; too few tasks for the numbers to mean anything")
    lines.append(f"rules written per run {h['rules_naive_per_pipeline']}, kept {h['rules_tested_per_pipeline']}, "
                 f"tokens {h['tokens_naive_per_pipeline']} -> {h['tokens_tested_per_pipeline']}")
    for p, rep in sorted(pipes.items()):
        a = rep["arms"]
        lines.append(f"run {p}: no memory {a['none']['all']['k']}/{a['none']['all']['n']}, "
                     f"every rule {a['naive']['all']['k']}/{a['naive']['all']['n']}, "
                     f"tested rules {a['tested']['all']['k']}/{a['tested']['all']['n']}")
    for key in ("tested_minus_none", "tested_minus_naive", "naive_minus_none"):
        d = pooled["diffs"][key]
        lines.append(f"{key.replace('_', ' ')}: {d['diff'] * 100:+.1f} points "
                     f"(95% CI {d['lo'] * 100:+.1f} to {d['hi'] * 100:+.1f})")
    lines.append(f"all numbers: {Path(out) / 'results' / 'results.json'}")
    return lines
