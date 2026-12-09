"""Diagnostic added AFTER the main results were in: how often does the keep gate pass a rule that
should not help? Each candidate rule is replayed on the SELECT tasks of a different family (the
next one in a fixed rotation), where it has nothing to fix, and the same gate is applied
(at least +2 of 10, compared with no memory). Writes results/placebo_gate.json."""
import json
from pathlib import Path

from rulejury.experiment import load_sets
from rulejury.jury import verdict
from rulejury.models import MLXModel
from rulejury.rules import read_rules
from rulejury.runner import Store, pass_vector, run, run_many
from rulejury.tasks import RULE_FAMILIES

ROOT = Path(__file__).resolve().parents[1]
sets = load_sets(ROOT)
model = MLXModel()
store = Store(ROOT / "results" / "raw", model.name)
nxt = {f: RULE_FAMILIES[(i + 1) % len(RULE_FAMILIES)] for i, f in enumerate(RULE_FAMILIES)}
plans = []
for d in sorted((ROOT / "rules").glob("p*")):
    for r in read_rules(d / "candidates.md"):
        target = [t for t in sets["select"] if t["family"] == nxt[r.family]]
        plans.append((d.name, r, target))
run_many(model, store, [(t, [r]) for _, r, t in plans], phase="jury")
rows = []
for run_name, r, target in plans:
    base = pass_vector(run(model, store, target, [], "jury"))
    with_rule = pass_vector(run(model, store, target, [r], "jury"))
    v = verdict(base, with_rule, [1], [1])
    rows.append({"run": run_name, "rule": r.id, "replayed_on": nxt[r.family], "gain": v["select_gain"],
                 "would_pass_gain_gate": v["select_gain"] >= 2})
gains = [x["gain"] for x in rows]
out = {"note": "added after the main results; rules replayed on another family's SELECT tasks",
       "n_rules": len(rows), "passed_gain_gate": sum(x["would_pass_gain_gate"] for x in rows),
       "gain_min": min(gains), "gain_max": max(gains), "rows": rows, "model_calls": model.calls}
(ROOT / "results" / "placebo_gate.json").write_text(json.dumps(out, indent=1) + "\n")
print({k: out[k] for k in ("n_rules", "passed_gain_gate", "gain_min", "gain_max", "model_calls")})
