"""Every prompt the experiment sends, in one place."""
from __future__ import annotations

SOLVER_SYSTEM = "You solve short data tasks. Reply with only the final answer, with no explanation."

MEMORY_HEADER = "Notes from earlier mistakes. Apply a note only when it fits the task:"

WRITER_SYSTEM = "You write short, general rules that stop a mistake from happening again."

WRITER_USER = """A model was given this task:
<<<
{prompt}
>>>
It answered: {reply}
The correct answer is: {answer}

Write ONE general rule, a single sentence under 30 words, that would have led to the correct answer on this task and on similar tasks. Do not mention the specific names or numbers in this task. Reply with the rule only."""


def solver_system(rule_texts: list[str]) -> str:
    if not rule_texts:
        return SOLVER_SYSTEM
    notes = "\n".join(f"- {t}" for t in rule_texts)
    return f"{SOLVER_SYSTEM}\n\n{MEMORY_HEADER}\n{notes}"


def solver_messages(task: dict, rule_texts: list[str]) -> list[dict]:
    return [{"role": "system", "content": solver_system(rule_texts)},
            {"role": "user", "content": task["prompt"]}]


def writer_messages(task: dict, reply: str, answer) -> list[dict]:
    import json
    ans = json.dumps(answer) if isinstance(answer, dict) else str(answer)
    shown = (reply or "").strip() or "(empty reply)"
    return [{"role": "system", "content": WRITER_SYSTEM},
            {"role": "user", "content": WRITER_USER.format(prompt=task["prompt"], reply=shown, answer=ans)}]
