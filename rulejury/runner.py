"""Run tasks under a memory and keep every reply on disk.

Replies are stored per model and per memory (the exact system prompt, hashed), one JSON line per
task, so a run that is interrupted resumes where it stopped and the no-memory replies are computed
once and reused by every comparison. Every call is checked against the phase it belongs to, so a
TEST task can never be sent during learning or rule testing.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .grade import grade
from .prompts import solver_messages, solver_system
from .rules import Rule, scrub
from .splits import check_phase

MAX_TOKENS = 64


def memory_key(rules: list[Rule]) -> str:
    return hashlib.sha256(solver_system([r.text for r in rules]).encode()).hexdigest()[:16]


class Store:
    def __init__(self, root: Path | str, model_name: str):
        self.dir = Path(root) / model_name
        self.dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, dict]] = {}

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.jsonl"

    def load(self, key: str) -> dict[str, dict]:
        if key not in self._cache:
            path = self._path(key)
            rows = {}
            if path.exists():
                for line in path.read_text().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        rows[r["task_id"]] = r
            self._cache[key] = rows
        return self._cache[key]

    def add(self, key: str, rows: list[dict], rules: list[Rule]) -> None:
        have = self.load(key)
        path = self._path(key)
        with open(path, "a") as f:
            for r in rows:
                have[r["task_id"]] = r
                f.write(json.dumps(r, sort_keys=True) + "\n")
        meta = self.dir / "memories.json"
        index = json.loads(meta.read_text()) if meta.exists() else {}
        if key not in index:
            index[key] = [r.id for r in rules]
            meta.write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")


def run(model, store: Store, tasks: list[dict], rules: list[Rule], phase: str,
        max_tokens: int = MAX_TOKENS) -> list[dict]:
    """Replies for `tasks` under memory `rules`, in task order. Only missing ones are generated."""
    return run_many(model, store, [(tasks, rules)], phase, max_tokens)[0]


def run_many(model, store: Store, jobs: list[tuple[list[dict], list[Rule]]], phase: str,
             max_tokens: int = MAX_TOKENS) -> list[list[dict]]:
    """Several (tasks, memory) jobs, with every missing reply generated in one model call."""
    for tasks, _ in jobs:
        check_phase(phase, tasks)
    todo, owners, queued = [], [], set()
    for tasks, rules in jobs:
        key = memory_key(rules)
        have = store.load(key)
        for t in tasks:
            if t["id"] not in have and (key, t["id"]) not in queued:
                queued.add((key, t["id"]))
                todo.append(solver_messages(t, [r.text for r in rules]))
                owners.append((key, t, rules))
    if todo:
        replies = model.generate(todo, max_tokens=max_tokens)
        by_key: dict[str, tuple[list[Rule], list[dict]]] = {}
        for (key, t, rules), reply in zip(owners, replies):
            row = {"task_id": t["id"], "family": t["family"], "split": t["split"], "phase": phase,
                   "pass": bool(grade(t["grader"], reply)), "reply": scrub(reply)[:400]}
            by_key.setdefault(key, (rules, []))[1].append(row)
        for key, (rules, rows) in by_key.items():
            store.add(key, rows, rules)
    return [[store.load(memory_key(rules))[t["id"]] for t in tasks] for tasks, rules in jobs]


def pass_vector(rows: list[dict]) -> list[int]:
    return [int(r["pass"]) for r in rows]
