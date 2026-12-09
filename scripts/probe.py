"""Design-time probe: baseline accuracy per family on PROBE seeds (9000 and up), which no split
uses. Run once while tuning task difficulty, before the splits were frozen."""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from rulejury.models import MLXModel, passes
from rulejury.prompts import solver_messages
from rulejury.tasks import GENERATORS, make_task

n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("probe.jsonl")
tasks = [make_task(f, 9000 + i, "probe", template=i % 3) for f in GENERATORS for i in range(n)]
t0 = time.time()
model = MLXModel()
print("load", round(time.time() - t0, 1), "s")
t0 = time.time()
replies = model.generate([solver_messages(t, []) for t in tasks])
dt = time.time() - t0
print(f"{len(tasks)} calls in {dt:.1f}s = {len(tasks)/dt:.1f}/s")
acc = defaultdict(list)
with open(out, "w") as f:
    for t, r in zip(tasks, replies):
        ok = passes(t, r)
        acc[t["family"]].append(ok)
        f.write(json.dumps({"id": t["id"], "ok": ok, "reply": r, "answer": t["grader"]["answer"]}) + "\n")
for fam, v in acc.items():
    print(f"{fam:9s} {sum(v)}/{len(v)}")
# memory-length timing: same tasks with a 24-note memory
notes = [f"Note number {i}: when a task involves data, read every line carefully and check the units and formats used." for i in range(24)]
t0 = time.time()
model.generate([solver_messages(t, notes) for t in tasks[:64]])
dt = time.time() - t0
print(f"64 calls with 24 notes in {dt:.1f}s = {64/dt:.1f}/s")
