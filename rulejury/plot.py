"""Figures, drawn only from results/results.json. Flat style: white ground, thin marks, no effects."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARM_COLOURS = {"none": "#257de0", "naive": "#f47230", "tested": "#00b894"}
ARM_NAMES = {"none": "No memory", "naive": "Naive memory\n(every rule written)", "tested": "Tested memory\n(kept rules only)"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAMILY_NAMES = {"eu": "European numbers", "dmy": "Day/month dates", "rows": "Count CSV records",
                "units": "Mixed units", "nulls": "Mean with nulls", "buried": "Buried unit note",
                "days": "Inclusive days", "posts": "Fence posts", "arith": "Control: arithmetic",
                "word": "Control: nth word"}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _size_label(counts: list[int], tokens: list[int | None]) -> str:
    if not any(counts):
        return "no rules"
    c = f"{counts[0]} rules per run" if len(set(counts)) == 1 else f"{', '.join(map(str, counts[:-1]))} and {counts[-1]} rules"
    toks = [t for t in tokens if t]
    if toks:
        c += f"\n{min(toks)} to {max(toks)} tokens" if min(toks) != max(toks) else f"\n{toks[0]} tokens"
    return c


def plot_headline(res: dict, out: Path) -> Path:
    pooled, pipes, h = res["pooled"], res["pipelines"], res["headline"]
    arms = ["none", "naive", "tested"]
    counts = {"none": [0] * len(pipes), "naive": h["rules_naive_per_pipeline"], "tested": h["rules_tested_per_pipeline"]}
    tokens = {"none": [], "naive": h["tokens_naive_per_pipeline"], "tested": h["tokens_tested_per_pipeline"]}
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    _style(ax)
    for i, arm in enumerate(arms):
        a = pooled["arms"][arm]["all"]
        ax.bar(i, a["rate"] * 100, width=0.5, color=ARM_COLOURS[arm], edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(i, a["rate"] * 100, yerr=[[(a["rate"] - a["lo"]) * 100], [(a["hi"] - a["rate"]) * 100]],
                    fmt="none", ecolor=INK, elinewidth=1.2, capsize=5, zorder=4)
        if arm != "none":  # the no-memory arm is one deterministic run, identical in every pipeline
            for k, p in enumerate(sorted(pipes)):
                y = pipes[p]["arms"][arm]["all"]["rate"] * 100
                ax.plot(i + 0.33 + 0.06 * k, y, "o", ms=4.5, color="white", markeredgecolor=INK,
                        markeredgewidth=1.0, zorder=5)
        ax.text(i, a["hi"] * 100 + 2.2, f"{a['rate'] * 100:.1f}%", ha="center", va="bottom", fontsize=10.5,
                color=INK, fontweight="bold")
    labels = [f"{ARM_NAMES[a]}\n{_size_label(counts[a], tokens[a])}" for a in arms]
    ax.set_xticks(range(3), labels, fontsize=9, color=INK)
    ax.set_xlim(-0.5, 2.75)
    ax.set_ylim(0, 100)
    ax.set_ylabel("TEST tasks passed (%)", color=INK2, fontsize=9.5)
    n = h["test_tasks"]
    ax.set_title(f"Pass rate on {n} unseen TEST tasks, {model_label(res)}", loc="left", fontsize=11, color=INK, pad=12)
    fig.text(0.01, 0.01, f"Bars: mean of {len(pipes)} independent runs of learn and jury; whiskers: 95% bootstrap "
             "interval over tasks; dots beside a bar: each run.", fontsize=7.2, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def model_label(res: dict) -> str:
    return "Qwen3 4B (local)" if res["model"]["name"].startswith("qwen3-4b") else res["model"]["name"]


def plot_families(res: dict, out: Path) -> Path:
    fams = list(res["pooled"]["by_family"])
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    _style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    offs = {"none": 0.14, "naive": 0.0, "tested": -0.14}  # small dodge so equal values stay visible
    for j, f in enumerate(fams):
        y = len(fams) - 1 - j
        vals = res["pooled"]["by_family"][f]
        lo, hi = min(vals.values()) * 100, max(vals.values()) * 100
        ax.plot([lo, hi], [y, y], color="#dddddd", linewidth=1, zorder=1)
        for arm in ("none", "naive", "tested"):
            ax.plot(vals[arm] * 100, y + offs[arm], "o", ms=7, color=ARM_COLOURS[arm], markeredgecolor="white",
                    markeredgewidth=1.5, zorder=3 if arm != "tested" else 4)
    ax.set_yticks(range(len(fams)), [FAMILY_NAMES.get(f, f) for f in reversed(fams)], fontsize=9, color=INK)
    ax.set_xlim(-2, 102)
    ax.set_xlabel("TEST tasks passed (%), 30 per family, mean of the runs", color=INK2, fontsize=9)
    handles = [plt.Line2D([], [], marker="o", ls="none", ms=7, color=ARM_COLOURS[a], label=ARM_NAMES[a].split("\n")[0])
               for a in ("none", "naive", "tested")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=3, frameon=False, fontsize=9)
    ax.set_title(f"Per family on TEST, {model_label(res)}", loc="left", fontsize=11, color=INK, pad=30)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def rule_examples(res: dict, max_kept: int = 4, max_deleted: int = 5) -> list[dict]:
    """Every kept rule, then deleted rules of each kind: failed only on CONTROL, gained too little,
    made its own tasks worse. One per family, in run order."""
    kept, deleted = [], []
    for p, rep in sorted(res["pipelines"].items()):
        for v in rep["verdicts"]:
            (kept if v["keep"] else deleted).append({"run": int(p), **v})
    kinds = [lambda v: v["select_gain"] >= 2, lambda v: 0 <= v["select_gain"] < 2, lambda v: v["select_gain"] < 0]
    picks, fams = [], set()
    for kind in kinds:
        for v in deleted:
            if kind(v) and v["family"] not in fams and len(picks) < max_deleted:
                fams.add(v["family"])
                picks.append(v)
                if kind is not kinds[-1]:
                    break
    return kept[:max_kept] + picks


def _short_why(v: dict) -> str:
    if v["keep"]:
        return "kept"
    if v["select_gain"] < 0:
        return "deleted: own tasks worse"
    if v["select_gain"] < 2:
        return f"deleted: gain {v['select_gain']:+d}, needs +2"
    return f"deleted: broke {v['control_loss']} controls"


def plot_rules(res: dict, out: Path) -> Path:
    rows = rule_examples(res)
    transfer = {(t["run"], t["id"]): t for t in res.get("kept_rule_transfer", [])}
    fig_h = 0.6 * len(rows) + 1.1
    fig, ax = plt.subplots(figsize=(10.4, fig_h), dpi=200)
    ax.axis("off")
    cols = [("Run", 0.0), ("Rule the model wrote (verbatim)", 0.04), ("SELECT, own\nfamily (10)", 0.53),
            ("CONTROL\n(34)", 0.635), ("Verdict", 0.725), ("Later, unseen TEST\nown family (30)", 0.885)]
    top = 1.0
    step = 1.0 / (len(rows) + 1)
    for name, x in cols:
        ax.text(x, top - step * 0.5, name, fontsize=8, color=INK2, fontweight="bold", va="center",
                transform=ax.transAxes, linespacing=1.15)
    ax.plot([0, 1], [top - step, top - step], color="#bbbbbb", linewidth=0.8, transform=ax.transAxes)
    for i, v in enumerate(rows):
        y = top - step * (i + 1.5)
        text = "\n".join(textwrap.wrap(v["text"], 64)[:2])
        colour = ARM_COLOURS["tested"] if v["keep"] else "#ec4647"
        ax.text(0.0, y, str(v["run"]), fontsize=8, color=INK, va="center", transform=ax.transAxes)
        ax.text(0.04, y, text, fontsize=7.6, color=INK, va="center", transform=ax.transAxes, linespacing=1.25)
        ax.text(0.53, y, f"{v['select_base']} -> {v['select_with_rule']}", fontsize=8, color=INK, va="center",
                transform=ax.transAxes)
        ax.text(0.635, y, f"{v['control_base']} -> {v['control_with_rule']}", fontsize=8, color=INK, va="center",
                transform=ax.transAxes)
        ax.plot(0.73, y, "s", ms=5.5, color=colour, transform=ax.transAxes)
        ax.text(0.742, y, _short_why(v), fontsize=7.8, color=INK, va="center", transform=ax.transAxes)
        t = transfer.get((v["run"], v["id"]))
        if t:
            ax.text(0.885, y, f"{t['test_own_family'][0]} -> {t['test_own_family'][1]}", fontsize=8, color=INK,
                    va="center", transform=ax.transAxes)
        if i < len(rows) - 1:
            ax.plot([0, 1], [y - step / 2, y - step / 2], color=GRID, linewidth=0.6, transform=ax.transAxes)
    fig.text(0.01, 0.01, "Numbers are tasks passed without -> with the rule alone in memory. Keep if SELECT gains 2 or "
             "more and CONTROL drops by at most 1. Deleted rules were never run on TEST alone.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def plot_all(root: Path) -> list[Path]:
    res = json.loads((Path(root) / "results" / "results.json").read_text())
    figs = Path(root) / "figures"
    figs.mkdir(exist_ok=True)
    return [plot_headline(res, figs / "headline.png"), plot_families(res, figs / "families.png"),
            plot_rules(res, figs / "rules.png")]
