"""Confirmation on a Claude model through the Claude Code CLI (`claude -p`, the login you already have).

Each session answers a batch of tasks under one memory. Sessions run in an empty folder, with the
session-tying environment variables removed, project settings only, no MCP servers, no saved
session and a spending cap per session. Every session is written to a ledger BEFORE it starts,
and the ledger refuses to start a session past the cap.

The memories are the ones the local model wrote and its jury kept in pipeline 0 (chosen before any
Claude session ran), carried over unchanged. So this also asks a different question from the
headline: do a small model's rules help a bigger model?
"""
from __future__ import annotations

import csv
import fcntl
import json
import os
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from .experiment import arm_memories, load_sets
from .grade import grade
from .prompts import solver_system
from .rules import scrub
from .stats import paired_bootstrap, rate
from .tasks import CONTROL_FAMILIES, RULE_FAMILIES

PIPELINE = 0
LEDGER_FIELDS = ["session", "utc_time", "model", "stage", "arm", "batch", "n_tasks"]
STRIP_ENV = {"CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_EFFORT", "CLAUDE_CODE_SESSION_ID",
             "CLAUDE_CODE_CHILD_SESSION", "CLAUDE_CODE_SESSION_ATTENDED", "CLAUDE_CODE_MESSAGING_SOCKET",
             "CLAUDE_CODE_MESSAGING_TOKEN", "CLAUDE_CODE_BRIDGE_SESSION_ID", "CLAUDE_CODE_CHILD_NOTES_DIR",
             "CLAUDE_PID"}
_LINE = re.compile(r"^\s*(?:task\s*)?(\d+)\s*[:.)]\s*(.*)$", re.IGNORECASE)


class SessionCapReached(RuntimeError):
    pass


def command(model: str) -> list[str]:
    return ["claude", "-p", "--model", model, "--setting-sources", "project", "--strict-mcp-config",
            "--no-session-persistence", "--max-budget-usd", "0.25", "--output-format", "json"]


def reserve(ledger: Path, cap: int, **fields) -> int:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a+", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            rows = [r for r in csv.reader(f) if r]
            used = max(0, len(rows) - 1)
            if used >= cap:
                raise SessionCapReached(f"{used} sessions already logged; cap is {cap}")
            w = csv.writer(f)
            if not rows:
                w.writerow(LEDGER_FIELDS)
            n = used + 1
            row = {"session": n, "utc_time": datetime.now(UTC).isoformat(timespec="seconds"), **fields}
            w.writerow([row.get(k, "") for k in LEDGER_FIELDS])
            f.flush()
            return n
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def session_prompt(tasks: list[dict], rule_texts: list[str]) -> str:
    head = solver_system(rule_texts)
    body = "\n\n".join(f"Task {i}:\n<<<\n{t['prompt']}\n>>>" for i, t in enumerate(tasks, start=1))
    return (f"{head}\n\nThere are {len(tasks)} tasks below. Solve each one on its own. Reply with exactly "
            f"{len(tasks)} lines, one per task, in the form '<task number>: <answer>', and nothing else.\n\n{body}\n")


def parse_answers(text: str, n: int) -> dict[int, str]:
    out = {}
    for line in (text or "").splitlines():
        m = _LINE.match(line)
        if m and 1 <= int(m.group(1)) <= n and int(m.group(1)) not in out:
            out[int(m.group(1))] = m.group(2).strip()
    return out


def call_claude(model: str, prompt: str, cwd: Path, timeout: int = 600) -> dict:
    if any(Path(cwd).iterdir()):
        raise RuntimeError("the clean-room folder must be empty")
    env = {k: v for k, v in os.environ.items() if k not in STRIP_ENV}
    t0 = time.time()
    try:
        p = subprocess.run(command(model), input=prompt, capture_output=True, text=True, timeout=timeout,
                           env=env, cwd=cwd, check=False)
        out, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired:
        out, rc = "", -9
    meta = {"returncode": rc, "seconds": round(time.time() - t0, 1)}
    try:
        payload = json.loads(out)
    except json.JSONDecodeError:
        return {"text": "", "ok": False, "meta": meta}
    for k in ("is_error", "subtype", "duration_ms", "num_turns", "total_cost_usd", "usage"):
        if k in payload:
            meta[k] = payload[k]
    return {"text": payload.get("result") or "", "ok": rc == 0 and not payload.get("is_error"), "meta": meta}


def plan_sessions(root: Path, stage: str, per_family: int, per_session: int, arms: list[str]) -> list[dict]:
    sets = load_sets(root)
    if stage == "pilot":
        pool = [t for t in sets["select"] if t["seed"] in (100, 101)] + \
               [t for t in sets["control"] if t["family"] in CONTROL_FAMILIES and t["seed"] in (200, 201)]
        arms = ["none"]
    else:
        by_fam = {}
        for t in sets["test"]:
            by_fam.setdefault(t["family"], []).append(t)
        pool = []
        for f in RULE_FAMILIES:
            pool += sorted(by_fam[f], key=lambda t: t["seed"])[:per_family]
        for f in CONTROL_FAMILIES:
            pool += sorted(by_fam[f], key=lambda t: t["seed"])[:max(1, per_family // 2)]
    random.Random(7).shuffle(pool)
    batches = [pool[i:i + per_session] for i in range(0, len(pool), per_session)]
    memories = arm_memories(root, PIPELINE)
    plan = []
    for b, tasks in enumerate(batches):
        for arm in arms:  # interleaved, so drift over time does not line up with one arm
            plan.append({"stage": stage, "arm": arm, "batch": b, "tasks": tasks,
                         "rule_texts": [r.text for r in memories[arm]]})
    return plan


def run_plan(plan: list[dict], model: str, cwd: Path, out_dir: Path, cap: int, workers: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger, replies = out_dir / "sessions.csv", out_dir / "replies.jsonl"
    done = set()
    if replies.exists():
        for line in replies.read_text().splitlines():
            r = json.loads(line)
            if r["ok"]:
                done.add((r["stage"], r["arm"], r["batch"]))
    todo = [s for s in plan if (s["stage"], s["arm"], s["batch"]) not in done]

    def one(s):
        n = reserve(ledger, cap, model=model, stage=s["stage"], arm=s["arm"], batch=s["batch"], n_tasks=len(s["tasks"]))
        res = call_claude(model, session_prompt(s["tasks"], s["rule_texts"]), cwd)
        answers = parse_answers(res["text"], len(s["tasks"]))
        graded = [{"task_id": t["id"], "family": t["family"], "parsed": i in answers,
                   "answer": scrub(answers.get(i, ""))[:200], "pass": bool(grade(t["grader"], answers.get(i, "")))}
                  for i, t in enumerate(s["tasks"], start=1)]
        return {"session": n, "stage": s["stage"], "arm": s["arm"], "batch": s["batch"], "model": model,
                "ok": res["ok"], "meta": res["meta"], "graded": graded}

    with ThreadPoolExecutor(max_workers=workers) as ex, open(replies, "a") as f:
        for rec in ex.map(one, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            k = sum(g["pass"] for g in rec["graded"])
            print(f"session {rec['session']}: {rec['stage']} {rec['arm']} batch {rec['batch']} ok={rec['ok']} "
                  f"{k}/{len(rec['graded'])} passed, {rec['meta'].get('seconds')}s", flush=True)


def summarise(out_dir: Path) -> dict:
    recs = [json.loads(line) for line in (out_dir / "replies.jsonl").read_text().splitlines() if line.strip()]
    with open(out_dir / "sessions.csv", newline="") as f:
        ledger_rows = list(csv.DictReader(f))
    summary = {"model": recs[0]["model"] if recs else None, "pipeline_memories": PIPELINE,
               "sessions_logged": len(ledger_rows), "sessions_by_stage": {}, "cost_usd": 0.0, "stages": {}}
    for st in sorted({r["stage"] for r in recs}):
        rs = [r for r in recs if r["stage"] == st and r["ok"]]
        summary["sessions_by_stage"][st] = sum(1 for r in ledger_rows if r["stage"] == st)
        arms = {}
        for r in rs:
            for g in r["graded"]:
                arms.setdefault(r["arm"], {})[g["task_id"]] = g
        st_out = {"failed_sessions": sum(1 for r in recs if r["stage"] == st and not r["ok"]), "arms": {}}
        for arm, gs in arms.items():
            v = [int(g["pass"]) for g in gs.values()]
            st_out["arms"][arm] = {"all": rate(v), "unparsed": sum(1 for g in gs.values() if not g["parsed"]),
                                   "by_family": {f: rate([int(g["pass"]) for g in gs.values() if g["family"] == f])
                                                 for f in RULE_FAMILIES + CONTROL_FAMILIES
                                                 if any(g["family"] == f for g in gs.values())}}
        common = sorted(set.intersection(*[set(a) for a in arms.values()])) if len(arms) > 1 else []
        if common:
            vec = {a: [int(arms[a][t]["pass"]) for t in common] for a in arms}
            st_out["paired_tasks"] = len(common)
            st_out["diffs"] = {f"{a}_minus_{b}": paired_bootstrap(vec[a], vec[b], seed=5)
                               for a, b in (("tested", "none"), ("tested", "naive"), ("naive", "none"))
                               if a in vec and b in vec}
        summary["stages"][st] = st_out
    summary["cost_usd"] = round(sum(r["meta"].get("total_cost_usd") or 0 for r in recs), 4)
    summary["seconds"] = round(sum(r["meta"].get("seconds") or 0 for r in recs), 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(a) -> None:
    root = Path(a.root)
    out_dir = root / "results" / "claude"
    plan = plan_sessions(root, a.stage, a.per_family, a.per_session, a.arms)
    print(f"{len(plan)} sessions planned for stage {a.stage}")
    run_plan(plan, a.model, Path(a.cwd), out_dir, a.max_sessions, a.workers)
    print(json.dumps(summarise(out_dir)["stages"], indent=1)[:3000])
