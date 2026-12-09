"""Learn rules from mistakes, then put each rule on trial.

learn: run TRAIN with no memory, take the first failures of each family (by seed), and ask the
       model to write one short general rule per failure.
jury:  replay each candidate alone on its own family's SELECT tasks and on CONTROL tasks from
       other families. Keep it only if it turns at least MIN_SELECT_GAIN more SELECT tasks into
       passes and costs at most MAX_CONTROL_LOSS CONTROL tasks, both counted against the cached
       no-memory replies. Thresholds were fixed before any run (see splits.py).
"""
from __future__ import annotations

from .prompts import writer_messages
from .rules import Rule, clean_rule_text
from .runner import Store, pass_vector, run, run_many
from .splits import MAX_CONTROL_LOSS, MAX_RULES_PER_FAMILY, MIN_SELECT_GAIN, check_phase

WRITER_MAX_TOKENS = 80


def learn(model, store: Store, train: list[dict], max_per_family: int = MAX_RULES_PER_FAMILY,
          id_prefix: str = "") -> list[Rule]:
    check_phase("learn", train)
    rows = run(model, store, train, [], phase="learn")
    picked: dict[str, list[tuple[dict, dict]]] = {}
    for task, row in sorted(zip(train, rows), key=lambda tr: (tr[0]["family"], tr[0].get("seed", 0))):
        if not row["pass"] and len(picked.setdefault(task["family"], [])) < max_per_family:
            picked[task["family"]].append((task, row))
    jobs = [(fam, n, task, row) for fam, pairs in picked.items() for n, (task, row) in enumerate(pairs, start=1)]
    if not jobs:
        return []
    replies = model.generate([writer_messages(task, row["reply"], task["grader"]["answer"]) for _, _, task, row in jobs],
                             max_tokens=WRITER_MAX_TOKENS)
    rules = []
    for (fam, n, task, row), reply in zip(jobs, replies):
        text = clean_rule_text(reply)
        if text:
            rules.append(Rule(f"{id_prefix}{fam}-{n}", text, meta={"family": fam, "from_task": task["id"],
                                                                    "wrong_reply": row["reply"]}))
    return rules


def verdict(base_select: list[int], rule_select: list[int], base_control: list[int], rule_control: list[int],
            min_gain: int = MIN_SELECT_GAIN, max_loss: int = MAX_CONTROL_LOSS) -> dict:
    """The keep or delete decision for one rule, from per-task pass vectors (1 pass, 0 fail)."""
    if len(base_select) != len(rule_select) or len(base_control) != len(rule_control):
        raise ValueError("pass vectors must be paired task by task")
    gain = sum(rule_select) - sum(base_select)
    loss = sum(base_control) - sum(rule_control)
    fixed = sum(1 for b, r in zip(base_select, rule_select) if not b and r)
    broke = sum(1 for b, r in zip(base_select, rule_select) if b and not r)
    keep = gain >= min_gain and loss <= max_loss
    if keep:
        why = f"kept: +{gain} on its own tasks, control {'-' + str(loss) if loss > 0 else 'unchanged or better'}"
    elif gain < min_gain and loss > max_loss:
        why = f"deleted: gain {gain:+d} is below +{min_gain} and it broke {loss} control tasks"
    elif gain < min_gain:
        why = f"deleted: gain {gain:+d} on its own tasks is below +{min_gain}"
    else:
        why = f"deleted: it broke {loss} control tasks (limit {max_loss})"
    return {"keep": keep, "select_gain": gain, "select_fixed": fixed, "select_broke": broke,
            "select_base": sum(base_select), "select_with_rule": sum(rule_select), "select_n": len(base_select),
            "control_loss": loss, "control_base": sum(base_control), "control_with_rule": sum(rule_control),
            "control_n": len(base_control), "why": why}


def jury(model, store: Store, candidates: list[Rule], select: list[dict], control: list[dict]) -> list[dict]:
    check_phase("jury", select + control)
    select_fams = {t["family"] for t in select}
    plans = []
    for rule in candidates:
        fam = rule.family if rule.family in select_fams else None
        own = [t for t in select if fam is None or t["family"] == fam]
        ctl = [t for t in control if fam is None or t["family"] != fam]
        plans.append((rule, fam, own, ctl))
    run_many(model, store, [(select, []), (control, [])], phase="jury")
    run_many(model, store, [(own + ctl, [rule]) for rule, _, own, ctl in plans], phase="jury")
    out = []
    for rule, fam, own, ctl in plans:
        base_s, base_c = pass_vector(run(model, store, own, [], "jury")), pass_vector(run(model, store, ctl, [], "jury"))
        with_s, with_c = pass_vector(run(model, store, own, [rule], "jury")), pass_vector(run(model, store, ctl, [rule], "jury"))
        out.append({"id": rule.id, "text": rule.text, "family": fam, **verdict(base_s, with_s, base_c, with_c)})
    return out


def kept_rules(candidates: list[Rule], verdicts: list[dict]) -> list[Rule]:
    by_id = {v["id"]: v for v in verdicts}
    kept = []
    for r in candidates:
        v = by_id[r.id]
        if v["keep"]:
            note = (f"select {v['select_base']}->{v['select_with_rule']} of {v['select_n']}, "
                    f"control {v['control_base']}->{v['control_with_rule']} of {v['control_n']}")
            kept.append(Rule(r.id, r.text, note, r.meta))
    return kept
