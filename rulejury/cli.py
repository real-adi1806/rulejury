"""Command line: uv run rulejury <command> ...

  split       write the task sets and freeze the splits (refuses to overwrite)
  run         run a task set under a rules file and print the pass rate
  learn       run TRAIN tasks, collect failures, write one candidate rule per failure
  test        replay each candidate on SELECT and CONTROL, keep only the rules that earn it
  experiment  learn, test and compare memories on TEST, for every pipeline
  report      compute results/results.json from what is on disk
  plot        draw the figures from results/results.json
  claude      the confirmation run on a Claude model through `claude -p`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .rules import read_rules, write_rules
from .splits import read_jsonl

FAKE_KEYWORDS = {"eu": "thousands dot", "dmy": "day first", "rows": "skip header", "units": "convert first",
                 "nulls": "skip nulls", "buried": "follow the note", "days": "count both ends",
                 "posts": "add one post"}


def make_model(spec: str, tasks_for_fake: list[dict] | None = None):
    if spec == "fake":
        from .models import FakeModel

        m = FakeModel(FAKE_KEYWORDS, helpful={"dmy", "rows", "days"}, base_pass={"arith", "word"})
        if tasks_for_fake:
            m.register(tasks_for_fake)
        return m
    from .models import MLXModel

    path = spec.split(":", 1)[1] if spec.startswith("mlx:") else None
    return MLXModel(path) if path else MLXModel()


def _all_tasks(root: Path) -> list[dict]:
    return [t for p in sorted((root / "tasks").glob("*.jsonl")) for t in read_jsonl(p)]


def cmd_split(a):
    from .splits import write_splits

    root = Path(a.root)
    spec = write_splits(root / "tasks", root / "splits" / "splits.json", force=a.force)
    print(json.dumps({k: v["n"] for k, v in spec["files"].items()}))


def cmd_run(a):
    from .runner import Store, run

    root = Path(a.root)
    tasks = read_jsonl(a.tasks)
    model = make_model(a.model, _all_tasks(root) + tasks)
    rules = read_rules(a.rules) if a.rules else []
    rows = run(model, Store(root / "results" / "raw", model.name), tasks, rules, phase=a.phase)
    k = sum(r["pass"] for r in rows)
    print(f"{k}/{len(rows)} passed ({len(rules)} rules)")
    if a.out:
        Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))


def cmd_learn(a):
    from .jury import learn
    from .runner import Store

    root = Path(a.root)
    tasks = read_jsonl(a.tasks)
    model = make_model(a.model, _all_tasks(root) + tasks)
    rules = learn(model, Store(root / "results" / "raw", model.name), tasks, max_per_family=a.max_per_family)
    write_rules(a.out, rules, "candidate rules")
    print(f"{len(rules)} candidate rules written to {a.out}")


def cmd_test(a):
    from .jury import jury, kept_rules
    from .runner import Store

    root = Path(a.root)
    select, control = read_jsonl(a.select), read_jsonl(a.control)
    model = make_model(a.model, _all_tasks(root) + select + control)
    cands = read_rules(a.rules)
    verdicts = jury(model, Store(root / "results" / "raw", model.name), cands, select, control)
    kept = kept_rules(cands, verdicts)
    write_rules(a.out, kept, "tested memory")
    if a.verdicts:
        Path(a.verdicts).write_text(json.dumps(verdicts, indent=1) + "\n")
    for v in verdicts:
        print(f"{v['id']:12s} {v['why']}")
    print(f"kept {len(kept)} of {len(cands)}; written to {a.out}")


def cmd_experiment(a):
    from .experiment import run_experiment

    root = Path(a.root)
    model = make_model(a.model, _all_tasks(root))
    meta = {}
    if hasattr(model, "path"):
        meta = {"model_path": model.path, "model_revision": model.revision}
    out = run_experiment(model, root, pipelines=tuple(a.pipelines), model_meta=meta, stop_after=a.stop_after,
                         ablate=not a.no_ablation)
    print(json.dumps({k: out[k] for k in ("model", "model_calls_this_invocation", "wall_seconds_this_invocation")}))


def cmd_report(a):
    from .report import build_report

    res = build_report(Path(a.root), a.model_name)
    print(json.dumps(res["headline"], indent=1))


def cmd_plot(a):
    from .plot import plot_all

    for p in plot_all(Path(a.root)):
        print(p)


def cmd_claude(a):
    from .claude_run import main as claude_main

    claude_main(a)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="rulejury", description="Keep only the agent rules that earn their place.")
    ap.add_argument("--root", default=".", help="project folder holding tasks/, splits/, rules/, results/")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("split")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_split)

    for name, fn in (("run", cmd_run), ("learn", cmd_learn), ("test", cmd_test), ("experiment", cmd_experiment)):
        p = sub.add_parser(name)
        p.add_argument("--model", default="mlx", help="'mlx' (default local model), 'mlx:<hf path>' or 'fake'")
        p.set_defaults(fn=fn)
        if name == "run":
            p.add_argument("--tasks", required=True)
            p.add_argument("--rules")
            p.add_argument("--phase", default="any", choices=["learn", "jury", "evaluate", "any"])
            p.add_argument("--out")
        if name == "learn":
            p.add_argument("--tasks", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--max-per-family", type=int, default=3)
        if name == "test":
            p.add_argument("--rules", required=True)
            p.add_argument("--select", required=True)
            p.add_argument("--control", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--verdicts")
        if name == "experiment":
            p.add_argument("--pipelines", type=int, nargs="+", default=[0, 1, 2])
            p.add_argument("--stop-after", choices=["jury", "evaluate"], default="evaluate")
            p.add_argument("--no-ablation", action="store_true")

    r = sub.add_parser("report")
    r.add_argument("--model-name", default="qwen3-4b-2507-4bit")
    r.set_defaults(fn=cmd_report)
    pl = sub.add_parser("plot")
    pl.set_defaults(fn=cmd_plot)

    c = sub.add_parser("claude")
    c.add_argument("--stage", choices=["pilot", "main"], required=True)
    c.add_argument("--model", default="claude-haiku-5-5")
    c.add_argument("--cwd", required=True, help="an empty scratch folder to run claude -p in")
    c.add_argument("--max-sessions", type=int, default=80)
    c.add_argument("--per-session", type=int, default=10)
    c.add_argument("--per-family", type=int, default=10)
    c.add_argument("--arms", nargs="+", default=["none", "tested", "naive"])
    c.add_argument("--workers", type=int, default=3)
    c.set_defaults(fn=cmd_claude)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
