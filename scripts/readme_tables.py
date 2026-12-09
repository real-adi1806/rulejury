"""Print the README's result tables from results/results.json, so no number is typed by hand."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "results" / "results.json").read_text())
pct = lambda x: f"{x * 100:.1f}%"
ci = lambda lo, hi: f"{lo * 100:.1f} to {hi * 100:.1f}"
pts = lambda d: f"{d['diff'] * 100:+.1f} ({d['lo'] * 100:+.1f} to {d['hi'] * 100:+.1f})"
h, P = r["headline"], r["pooled"]
names = {"none": "No memory", "naive": "Naive memory (every rule written)", "tested": "Tested memory (kept rules only)"}

print("### Local model, pooled over the three runs\n")
print("| Memory | Rules | Tokens | TEST pass rate (95% CI) | Trap families | Control families |")
print("|---|---|---|---|---|---|")
for a in ("none", "naive", "tested"):
    rules = {"none": "0", "naive": ", ".join(map(str, h["rules_naive_per_pipeline"])),
             "tested": ", ".join(map(str, h["rules_tested_per_pipeline"]))}[a]
    toks = {"none": "0", "naive": ", ".join(map(str, h["tokens_naive_per_pipeline"])),
            "tested": ", ".join(map(str, h["tokens_tested_per_pipeline"]))}[a]
    x = P["arms"][a]
    print(f"| {names[a]} | {rules} | {toks} | {pct(x['all']['rate'])} ({ci(x['all']['lo'], x['all']['hi'])}) | "
          f"{pct(x['trap_families']['rate'])} | {pct(x['control_families']['rate'])} |")
print("\nPaired differences in points (95% bootstrap CI over the 300 tasks):\n")
for k in ("tested_minus_none", "tested_minus_naive", "naive_minus_none"):
    print(f"- {k.replace('_minus_', ' minus ')}: {pts(P['diffs'][k])}")

print("\n### Local model, each run\n")
print("| Run | Candidates | Kept | No memory | Naive | Tested | Tested minus none | Tested minus naive | Tested, TEST-only wording |")
print("|---|---|---|---|---|---|---|---|---|")
for p, rep in sorted(r["pipelines"].items()):
    A = rep["arms"]
    f = lambda a, A=A: f"{A[a]['all']['k']}/{A[a]['all']['n']} ({ci(A[a]['all']['lo'], A[a]['all']['hi'])})"
    tw = A["tested"]["test_only_wording"]; nw = A["none"]["test_only_wording"]
    print(f"| {p} | {rep['candidates']} | {rep['kept']} ({', '.join(rep['kept_ids'])}) | {f('none')} | {f('naive')} | {f('tested')} | "
          f"{pts(rep['diffs']['tested_minus_none'])} | {pts(rep['diffs']['tested_minus_naive'])} | {tw['k']}/{tw['n']} (none {nw['k']}/{nw['n']}) |")

print("\n### Each kept rule, alone in memory\n")
print("| Run | Rule | SELECT own family (10) | TEST own family (30) | TEST other families (270) |")
print("|---|---|---|---|---|")
for t in r["kept_rule_transfer"]:
    s, o, x = t["select"], t["test_own_family"], t["test_other_families"]
    print(f"| {t['run']} | {t['id']}: {t['text']} | {s[0]} -> {s[1]} | {o[0]} -> {o[1]} | {x[0]} -> {x[1]} |")

print("\n### Ablation (tested memory with one rule removed)\n")
for p, rep in sorted(r["pipelines"].items()):
    for a in rep["ablation"]:
        print(f"- run {p}, without {a['removed']} ({a['rules_left']} rules left): {a['all']['k']}/{a['all']['n']}; "
              f"tested minus this {pts(a['tested_minus_this'])}")

print("\n### Per family (TEST, mean of runs)\n")
print("| Family | No memory | Naive | Tested | Naive minus none | Tested minus none |")
print("|---|---|---|---|---|---|")
for fam, v in P["by_family"].items():
    fd = P["by_family_diffs"][fam]
    print(f"| {fam} | {pct(v['none'])} | {pct(v['naive'])} | {pct(v['tested'])} | "
          f"{pts(fd['naive_minus_none'])} | {pts(fd['tested_minus_none'])} |")

if "claude" in r:
    c = r["claude"]; m = c["stages"]["main"]
    print(f"\n### Claude ({c['model']}), {m['paired_tasks']} paired TEST tasks per memory\n")
    print("| Memory | Passed | Rate (95% CI) | Unparsed |")
    print("|---|---|---|---|")
    for a in ("none", "naive", "tested"):
        x = m["arms"][a]["all"]
        print(f"| {names[a]} | {x['k']}/{x['n']} | {pct(x['rate'])} ({ci(x['lo'], x['hi'])}) | {m['arms'][a]['unparsed']} |")
    for k, d in m["diffs"].items():
        print(f"- {k.replace('_minus_', ' minus ')}: {pts(d)}")
    print(f"- sessions: {c['sessions_logged']} ({c['sessions_by_stage']}), cost reported by the CLI {c['cost_usd']} USD")
    print("| Family | " + " | ".join(names[a].split(" (")[0] for a in ("none", "naive", "tested")) + " |")
    for fam in m["arms"]["none"]["by_family"]:
        print(f"| {fam} | " + " | ".join(f"{m['arms'][a]['by_family'][fam]['k']}/{m['arms'][a]['by_family'][fam]['n']}" for a in ("none", "naive", "tested")) + " |")
print("\njury:", r["jury_summary"])
print("placebo:", r.get("placebo_gate"))
print("compute:", {k: v for k, v in r["compute"].items() if k != "phase_log"})
