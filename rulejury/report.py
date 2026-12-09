"""Build results/results.json from what is on disk: task files, rules files, verdicts and stored
replies. Every number in the README comes from this file."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .experiment import arm_memories, load_sets
from .runner import Store, memory_key
from .splits import verify_splits
from .stats import paired_bootstrap, rate
from .tasks import CONTROL_FAMILIES, RULE_FAMILIES, TEST_ONLY_TEMPLATE

MODEL_CREDIT = {
    "qwen3-4b-2507-4bit": {
        "hf_path": "mlx-community/Qwen3-4B-Instruct-2507-4bit", "revision": "50d4277",
        "base_model": "Qwen/Qwen3-4B-Instruct-2507", "licence": "Apache-2.0",
        "licence_source": ("model card of mlx-community/Qwen3-4B-Instruct-2507-4bit (license: apache-2.0, "
                           "license_link to the base model) and the LICENSE file of Qwen/Qwen3-4B-Instruct-2507 "
                           "(Apache License 2.0), both read on 8 Dec 2026"),
    }
}


def _rows(store: Store, rules, tasks) -> list[dict] | None:
    have = store.load(memory_key(rules))
    if not all(t["id"] in have for t in tasks):
        return None
    return [have[t["id"]] for t in tasks]


def _summary(tasks: list[dict], rows: list[dict]) -> dict:
    v = [int(r["pass"]) for r in rows]
    pick = lambda keep: [x for t, x in zip(tasks, v) if keep(t)]
    out = {"all": rate(v), "trap_families": rate(pick(lambda t: t["family"] in RULE_FAMILIES)),
           "control_families": rate(pick(lambda t: t["family"] in CONTROL_FAMILIES)),
           "test_only_wording": rate(pick(lambda t: t["template"] == TEST_ONLY_TEMPLATE)),
           "by_family": {f: rate(pick(lambda t, f=f: t["family"] == f)) for f in RULE_FAMILIES + CONTROL_FAMILIES}}
    return out


def _vec(rows):
    return [int(r["pass"]) for r in rows]


def pipeline_report(root: Path, store: Store, test: list[dict], p: int, sizes: dict | None) -> dict | None:
    arms = arm_memories(root, p)
    rows = {arm: _rows(store, rules, test) for arm, rules in arms.items()}
    if any(rows[a] is None for a in ("none", "naive", "tested")):
        return None
    verdicts = json.loads((root / "rules" / f"p{p}" / "verdicts.json").read_text())
    vec = {a: _vec(r) for a, r in rows.items() if r is not None}
    out = {
        "candidates": len(arms["naive"]), "kept": len(arms["tested"]), "kept_ids": [r.id for r in arms["tested"]],
        "verdicts": verdicts,
        "sizes": (sizes or {}).get(str(p), {}),
        "arms": {a: _summary(test, rows[a]) for a in ("none", "naive", "tested")},
        "diffs": {
            "tested_minus_none": paired_bootstrap(vec["tested"], vec["none"], seed=p),
            "tested_minus_naive": paired_bootstrap(vec["tested"], vec["naive"], seed=p),
            "naive_minus_none": paired_bootstrap(vec["naive"], vec["none"], seed=p),
        },
        "ablation": [],
    }
    for r in arms["tested"]:
        arm = f"tested_minus:{r.id}"
        if rows.get(arm) is None:
            continue
        fam = r.family
        own = [i for i, t in enumerate(test) if t["family"] == fam]
        out["ablation"].append({
            "removed": r.id, "text": r.text, "rules_left": len(arms[arm]),
            "all": rate(vec[arm]), "tested_minus_this": paired_bootstrap(vec["tested"], vec[arm], seed=p),
            "own_family_with": rate([vec["tested"][i] for i in own]),
            "own_family_without": rate([vec[arm][i] for i in own]),
        })
    return out


def pooled_report(test: list[dict], store: Store, root: Path, pipelines: list[int]) -> dict:
    """Mean over pipelines, per TEST task, then a bootstrap over tasks."""
    mats = {"naive": [], "tested": []}
    for p in pipelines:
        arms = arm_memories(root, p)
        for a in mats:
            mats[a].append(_vec(_rows(store, arms[a], test)))
    none = np.asarray(_vec(_rows(store, [], test)), dtype=float)
    naive = np.asarray(mats["naive"], dtype=float).mean(axis=0)
    tested = np.asarray(mats["tested"], dtype=float).mean(axis=0)
    trap = np.array([t["family"] in RULE_FAMILIES for t in test])

    def m(x, mask=None):
        x = x if mask is None else x[mask]
        b = paired_bootstrap(x.tolist(), [0.0] * len(x), seed=11)
        return {"rate": b["diff"], "lo": b["lo"], "hi": b["hi"], "n": b["n"]}

    def fam_idx(f):
        return [i for i, t in enumerate(test) if t["family"] == f]

    families = RULE_FAMILIES + CONTROL_FAMILIES
    return {
        "pipelines": pipelines,
        "arms": {"none": {"all": m(none), "trap_families": m(none, trap), "control_families": m(none, ~trap)},
                 "naive": {"all": m(naive), "trap_families": m(naive, trap), "control_families": m(naive, ~trap)},
                 "tested": {"all": m(tested), "trap_families": m(tested, trap), "control_families": m(tested, ~trap)}},
        "diffs": {"tested_minus_none": paired_bootstrap(tested.tolist(), none.tolist(), seed=21),
                  "tested_minus_naive": paired_bootstrap(tested.tolist(), naive.tolist(), seed=22),
                  "naive_minus_none": paired_bootstrap(naive.tolist(), none.tolist(), seed=23)},
        "by_family": {f: {a: float(np.mean(v[fam_idx(f)]))
                          for a, v in (("none", none), ("naive", naive), ("tested", tested))}
                      for f in families},
        # Paired bootstrap per family (30 TEST tasks each). Ten families, so expect about one
        # interval in twenty to miss zero by chance; no correction for multiple comparisons.
        "by_family_diffs": {f: {"naive_minus_none": paired_bootstrap(naive[fam_idx(f)].tolist(),
                                                                     none[fam_idx(f)].tolist(), seed=31),
                                "tested_minus_none": paired_bootstrap(tested[fam_idx(f)].tolist(),
                                                                      none[fam_idx(f)].tolist(), seed=32)}
                            for f in families},
    }


def kept_rule_transfer(root: Path, store: Store, test: list[dict], pipes: dict) -> list[dict]:
    """For each kept rule: its gain on SELECT (10 tasks) next to its effect on its own family in TEST
    (30 tasks) and on the other families in TEST, with the rule alone in memory."""
    from .rules import read_rules

    out = []
    none = _vec(_rows(store, [], test))
    for p in sorted(pipes):
        v_by = {v["id"]: v for v in pipes[p]["verdicts"]}
        for r in read_rules(root / "rules" / f"p{p}" / "tested.md"):
            alone = _rows(store, [r], test)
            if alone is None:
                continue
            a = _vec(alone)
            own = [i for i, t in enumerate(test) if t["family"] == r.family]
            other = [i for i, t in enumerate(test) if t["family"] != r.family]
            v = v_by[r.id]
            out.append({"run": int(p), "id": r.id, "text": r.text,
                        "select": [v["select_base"], v["select_with_rule"], v["select_n"]],
                        "test_own_family": [sum(none[i] for i in own), sum(a[i] for i in own), len(own)],
                        "test_other_families": [sum(none[i] for i in other), sum(a[i] for i in other), len(other)]})
    return out


def jury_summary(pipes: dict) -> dict:
    vs = [v for p in pipes.values() for v in p["verdicts"]]
    return {"candidates": len(vs), "kept": sum(v["keep"] for v in vs),
            "deleted_gain_too_small": sum(1 for v in vs if not v["keep"] and v["select_gain"] < 2),
            "deleted_for_control_only": sum(1 for v in vs if not v["keep"] and v["select_gain"] >= 2),
            "made_own_select_worse": sum(1 for v in vs if v["select_gain"] < 0),
            "select_gain_range": [min(v["select_gain"] for v in vs), max(v["select_gain"] for v in vs)],
            "control_change_range": [min(-v["control_loss"] for v in vs), max(-v["control_loss"] for v in vs)]}


def _headline(pipes: dict, pooled: dict) -> dict:
    n_cand = [pipes[p]["candidates"] for p in pipes]
    n_kept = [pipes[p]["kept"] for p in pipes]
    tok_naive = [pipes[p]["sizes"].get("naive", {}).get("tokens") for p in pipes]
    tok_tested = [pipes[p]["sizes"].get("tested", {}).get("tokens") for p in pipes]
    d = pooled["diffs"]
    a = pooled["arms"]
    return {
        "test_tasks": a["none"]["all"]["n"], "pipelines": len(pipes),
        "none_rate": a["none"]["all"]["rate"], "naive_rate": a["naive"]["all"]["rate"],
        "tested_rate": a["tested"]["all"]["rate"],
        "tested_minus_none": d["tested_minus_none"], "tested_minus_naive": d["tested_minus_naive"],
        "naive_minus_none": d["naive_minus_none"],
        "rules_naive_per_pipeline": n_cand, "rules_tested_per_pipeline": n_kept,
        "tokens_naive_per_pipeline": tok_naive, "tokens_tested_per_pipeline": tok_tested,
        "size_ratio_rules": sum(n_cand) / max(1, sum(n_kept)),
        "size_ratio_tokens": (sum(t for t in tok_naive if t) / max(1, sum(t for t in tok_tested if t)))
        if all(tok_naive) and all(tok_tested) else None,
    }


def build_report(root: Path, model_name: str = "qwen3-4b-2507-4bit") -> dict:
    root = Path(root)
    spec = verify_splits(root / "tasks", root / "splits" / "splits.json")
    sets = load_sets(root)
    test = sets["test"]
    store = Store(root / "results" / "raw", model_name)
    meta_path = root / "results" / f"run_meta_{model_name}_evaluate.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    jury_meta_path = root / "results" / f"run_meta_{model_name}_jury.json"
    jury_meta = json.loads(jury_meta_path.read_text()) if jury_meta_path.exists() else {}
    pipes = {}
    for d in sorted((root / "rules").glob("p*")):
        p = int(d.name[1:])
        rep = pipeline_report(root, store, test, p, meta.get("memory_sizes"))
        if rep is not None:
            pipes[str(p)] = rep
    pooled = pooled_report(test, store, root, [int(p) for p in pipes]) if pipes else {}
    res = {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": {"name": model_name, **MODEL_CREDIT.get(model_name, {})},
        "splits": {"written_utc": spec["written_utc"],
                   "splits_json_sha256": hashlib.sha256((root / "splits" / "splits.json").read_bytes()).hexdigest(),
                   "sizes": {k: v["n"] for k, v in spec["files"].items()},
                   "test_seeds_per_family": max(Counter(t["family"] for t in test).values()),
                   "keep_rule": spec["keep_rule"]},
        "compute": {"jury_phase_calls": jury_meta.get("model_calls_this_invocation"),
                    "jury_phase_seconds": jury_meta.get("wall_seconds_this_invocation"),
                    "evaluate_phase_calls": meta.get("model_calls_this_invocation"),
                    "evaluate_phase_seconds": meta.get("wall_seconds_this_invocation"),
                    "phase_log": [jury_meta.get("log"), meta.get("log")]},
        "pipelines": pipes, "pooled": pooled,
        "headline": _headline(pipes, pooled) if pipes else {},
    }
    if pipes:
        res["jury_summary"] = jury_summary(pipes)
        res["kept_rule_transfer"] = kept_rule_transfer(root, store, test, pipes)
    placebo = root / "results" / "placebo_gate.json"
    if placebo.exists():
        pl = json.loads(placebo.read_text())
        res["placebo_gate"] = {k: pl[k] for k in ("note", "n_rules", "passed_gain_gate", "gain_min", "gain_max")}
    claude_path = root / "results" / "claude" / "summary.json"
    if claude_path.exists():
        res["claude"] = json.loads(claude_path.read_text())
    out = root / "results" / "results.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res
