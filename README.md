# rulejury

An agent turns its own mistakes into one-line rules, and rulejury deletes every rule that does not fix
mistakes on fresh tasks without breaking unrelated ones. Agent memory usually only grows; this repo tests
whether keeping only rules with evidence is worth doing.

[![tests](https://github.com/real-adi1806/rulejury/actions/workflows/tests.yml/badge.svg)](https://github.com/real-adi1806/rulejury/actions/workflows/tests.yml) [![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

![TEST pass rate per memory](figures/headline.png)

**Result (a null one):** testing each rule left the agent's memory with 14 times fewer rules, and no better. A local 4B model
wrote 19 rules from its own mistakes in each of three runs; the jury kept 1, 2 and 1 of them. On 300
tasks nobody had seen, the tested memory scored 56.1%, keeping every rule scored 55.4% and no memory
at all scored 55.3%. All three differences are under 1 point, and each 95% interval includes zero.

## Install

```sh
git clone https://github.com/real-adi1806/rulejury && cd rulejury && uv sync --extra dev
```

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv fetches it). Re-running the local model
also needs `--extra local` (mlx-lm; the runs here were on Apple silicon and nothing else was tried); the quickstart works without it.

## Quickstart

Rebuild the result numbers in this README from the stored replies. No model, no network, a few seconds:

```sh
uv run rulejury report     # rewrites results/results.json (only generated_utc changes) and prints its headline block
uv run pytest              # 42 tests, including one that checks this README against results.json
```

First lines of the real output of `uv run rulejury report`:

```
{
 "test_tasks": 300,
 "pipelines": 3,
 "none_rate": 0.5533333333333333,
 "naive_rate": 0.5544444444444444,
 "tested_rate": 0.561111111111111,
 "tested_minus_none": {
  "diff": 0.007777777777777771,
  "lo": -0.03333333333333335,
  "hi": 0.04777777777777777,
```

## What we found (8 Dec 2026, Qwen3 4B 4-bit, 300 TEST tasks, three independent runs)

- **Same score, much smaller memory.** Tested memory held 4 of the 57 rules written across the three
  runs (40 to 47 prompt tokens against 352 to 383 for keeping everything, 8 times fewer). On TEST it
  scored 56.1% against 55.4% for naive memory and 55.3% for no memory. Tested minus naive: +0.7
  points (95% CI -2.9 to +4.2). Tested minus none: +0.8 points (-3.3 to +4.8). Naive minus none:
  +0.1 points (-4.6 to +4.8).
- **Naive memory did not help either.** Keeping every rule the model wrote changed nothing overall. It
  helped some families (fence posts 46.7% to 71.1%, nulls 20.0% to 38.9%) and hurt others
  (European numbers 66.7% to 50.0%, mixed units 86.7% to 75.6%).
- **Why the jury could not win: a rule moves everything.** Each kept rule had gained 2 to 4 of its 10
  SELECT tasks. Alone in memory on TEST, the same rules moved their own family by -1 to +6 of 30,
  and moved the other 270 TEST tasks by -8 to +15. A one-sentence note shifts a small model's
  answers on unrelated tasks about as much as on the tasks it was written for, and 34 CONTROL tasks
  are too few to see that.
- **The gate is not fooled by irrelevant rules.** Replayed on another family's SELECT tasks, none of
  the 57 rules passed the +2 gate (gains -3 to +1). This check was added after the main results.
- **Claude Haiku 5.5, as a cross-check (56 `claude -p` sessions):** on 180 TEST tasks, no memory
  92.8%, naive 96.1%, tested 97.2% (tested minus none +4.4 points, 95% CI +0.0 to +8.9). But the one
  rule in that tested memory is about fence posts, which Haiku answered 20 of 20 in every arm. So the
  gap is not that rule at work, and it is not clear evidence for any memory. Most misses came from a
  few sessions in which Haiku answered without working (under 100 output tokens, no thinking): 12 of
  13 misses with no memory in 3 sessions, 7 of 7 with naive memory in 2, and 2 of 5 with tested memory
  in 1. The 10 tasks in a session share one reply.

## Results

All numbers are read from [`results/results.json`](results/results.json), which `rulejury report`
writes from the stored replies. Pass rates from a single run, and Claude's, use Wilson 95%
intervals. Pooled rows average the three runs per task first, so their intervals are 95% bootstrap
intervals over the 300 TEST tasks, as are all paired differences (10,000 resamples; 180 tasks for
Claude).

### Local model, pooled over the three runs

| Memory | Rules | Tokens | TEST pass rate (95% CI) | Trap families | Control families |
|---|---|---|---|---|---|
| No memory | 0 | 0 | 55.3% (49.7 to 61.0) | 52.5% | 66.7% |
| Naive memory (every rule written) | 19, 19, 19 | 375, 352, 383 | 55.4% (50.2 to 60.6) | 52.1% | 68.9% |
| Tested memory (kept rules only) | 1, 2, 1 | 40, 47, 46 | 56.1% (51.3 to 60.9) | 51.8% | 73.3% |

### Each run

| Run | Candidates | Kept | No memory | Naive | Tested | Tested minus none | Tested minus naive |
|---|---|---|---|---|---|---|---|
| 0 | 19 | 1 (posts-1) | 166/300 | 163/300 | 161/300 | -1.7 (-6.3 to +3.0) | -0.7 (-5.7 to +4.3) |
| 1 | 19 | 2 (eu-2, rows-2) | 166/300 | 172/300 | 175/300 | +3.0 (-2.3 to +8.0) | +1.0 (-4.0 to +6.0) |
| 2 | 19 | 1 (posts-3) | 166/300 | 164/300 | 169/300 | +1.0 (-4.0 to +6.0) | +1.7 (-3.7 to +6.7) |

On the 100 TEST tasks written in a wording used only in TEST, tested memory passed 52, 59 and 59
against 65 for no memory. That subset is small, so treat it as a hint that the rules travel badly
to new wording, not as a result.

### What the jury did, and what happened later

![Real rules, kept and deleted, with the evidence](figures/rules.png)

Of 57 candidate rules, 50 were deleted because they gained fewer than 2 of their 10 SELECT tasks
(29 made their own tasks worse), 3 were deleted only because they broke 2 CONTROL tasks, and 4 were
kept. Each kept rule, alone in memory:

| Run | Rule (verbatim) | SELECT own family (10) | TEST own family (30) | TEST other families (270) |
|---|---|---|---|---|
| 0 | posts-1: Add one post for the starting point and divide the length by the spacing, then add 1 for the endpoint. | 2 -> 6 | 14 -> 17 | 152 -> 144 |
| 1 | eu-2: Compare all values numerically and select the item with the greatest numerical price. | 6 -> 8 | 20 -> 26 | 146 -> 161 |
| 1 | rows-2: Ignore rows where the name is "TOTAL" when counting person records. | 4 -> 7 | 12 -> 11 | 154 -> 167 |
| 2 | posts-3: Add one post for each 10-meter segment, including the start and end, so the total posts equal the number of segments plus one. | 2 -> 6 | 14 -> 16 | 152 -> 153 |

Ablation, removing one kept rule from the tested memory (TEST, 300 tasks): run 0 without posts-1,
166 (tested minus this -1.7, CI -6.3 to +3.0); run 1 without eu-2, 178 (-1.0, CI -5.3 to +3.3);
run 1 without rows-2, 187 (-4.0, CI -8.3 to +0.3); run 2 without posts-3, 166 (+1.0, CI -4.0 to
+6.0). In run 1, either rule alone scored higher than the two together.

### Per family

![Per family](figures/families.png)

| Family | What the trap is | No memory | Naive | Tested |
|---|---|---|---|---|
| eu | semicolon CSV, `1.250` means 1250 | 66.7% | 50.0% | 65.6% |
| dmy | dates are day/month, one date gives it away | 76.7% | 85.6% | 80.0% |
| rows | CSV with a comment line, header and TOTAL line | 40.0% | 33.3% | 28.9% |
| units | add kg and g (km and m, L and ml) | 86.7% | 75.6% | 66.7% |
| nulls | mean of a JSON field with nulls | 20.0% | 38.9% | 27.8% |
| buried | a note mid-list says totals go in pence or cents | 13.3% | 0.0% | 6.7% |
| days | count days with both ends included | 70.0% | 62.2% | 84.4% |
| posts | a post at each end of a fence | 46.7% | 71.1% | 54.4% |
| arith | control, never gets rules | 66.7% | 71.1% | 78.9% |
| word | control, never gets rules | 66.7% | 66.7% | 67.8% |

The tested memories never held a "days" rule, yet scored 84.4% there against 70.0% with no memory:
another sign that a rule's effect is not limited to the tasks it names.

### Claude Haiku 5.5 (cross-check)

Same TEST tasks (20 per trap family, 10 per control family, 180 in all), the memories from run 0
carried over unchanged (19 rules naive, 1 rule tested), 10 tasks per session, every task answered
under all three memories.

| Memory | Passed | Rate (95% CI) | Unparsed |
|---|---|---|---|
| No memory | 167/180 | 92.8% (88.0 to 95.7) | 0 |
| Naive memory | 173/180 | 96.1% (92.2 to 98.1) | 0 |
| Tested memory | 175/180 | 97.2% (93.7 to 98.8) | 0 |

Tested minus none +4.4 points (+0.0 to +8.9), tested minus naive +1.1 (-2.2 to +4.4), naive minus
none +3.3 (-0.6 to +7.2). Sessions used: 56 of the 80 allowed for this build (2 pilot, 54 main).
The CLI reported 0.0961 USD for all 56. Per family, fence posts were 20/20 under every
memory; the differences sit in the other families.

## How it works

```
TRAIN tasks ---> model fails ---> model writes 1 rule per failure ---> candidates (= naive memory)
                                                                            |
        each rule alone:  SELECT, its own family (10)   CONTROL, other families (34)
                          keep if it gains >= 2         and loses <= 1
                                                                            |
TEST tasks, never seen by any step above:  no memory  vs  naive  vs  tested memory
```

1. `split` makes every task from an integer seed and freezes TRAIN, SELECT, CONTROL and TEST (with
   SHA-256 hashes) before any model runs. Every call is tagged with its phase, and a TEST task sent
   during learning or judging raises an error.
2. `learn` runs TRAIN with no memory and asks the model, for each of the first 3 failures per family,
   to write one general rule from the task, its wrong answer and the right answer.
3. `test` replays each candidate alone and keeps it only if it gains at least 2 of its family's 10
   SELECT tasks and loses at most 1 of 34 CONTROL tasks, both against the cached no-memory replies.
   These thresholds were written into `splits/splits.json` before any run.
4. `experiment` runs all of this three times on disjoint TRAIN sets, then answers the 300 TEST tasks
   under each memory, plus each tested memory with one rule removed.
5. `report` and `plot` compute every number and figure from what is on disk. Code grades every answer;
   no model grades anything.

## Use it on your own tasks

A rules file is plain markdown, one rule per bullet with a short id. The part of the id before the
last hyphen names the task family the rule is replayed on; HTML comments are notes for people.

```markdown
# memory
- [posts-1] Add one post for the starting point and divide the length by the spacing, then add 1 for the endpoint.
- [rows-2] Ignore rows where the name is "TOTAL" when counting person records. <!-- select 4->7 -->
```

A task set is JSONL, one task per line, each with its own grader (`exact`, `month`, `number` or
`json`) and the split it belongs to:

```json
{"id": "posts-test-1000", "family": "posts", "split": "test", "prompt": "Bushes are placed along a 50 m path, one every 10 m, starting at one end and finishing at the other. How many bushes are placed? Reply with the number only.", "grader": {"type": "number", "answer": 6}}
```

```sh
uv run rulejury learn --tasks tasks/train_p0.jsonl --out my/candidates.md
uv run rulejury test --rules my/candidates.md --select tasks/select.jsonl --control tasks/control.jsonl \
    --out my/tested.md --verdicts my/verdicts.json
uv run rulejury run --tasks tasks/test.jsonl --rules my/tested.md --phase evaluate
```

`--model mlx` (the default) loads `mlx-community/Qwen3-4B-Instruct-2507-4bit` at revision `50d4277`;
`--model mlx:<hugging face path>` loads another MLX model; `--model fake` is a stand-in used by the
tests. Replies are stored under `results/raw/`, one file per model and memory, so reruns resume and
the no-memory replies are computed once.

### Reproduce the numbers above

```sh
uv sync --extra local --extra dev
uv run rulejury experiment --stop-after jury     # learn and judge: 2,517 calls, 287 s on an Apple silicon Mac
uv run rulejury experiment                       # TEST arms and ablations: 2,700 calls, 262 s
uv run python scripts/placebo_gate.py            # the diagnostic added afterwards
uv run rulejury claude --stage pilot --cwd <empty folder>
uv run rulejury claude --stage main --per-family 20 --cwd <empty folder>
uv run rulejury report && uv run rulejury plot && uv run pytest
```

The splits in this repo are frozen; `rulejury split` refuses to overwrite them. Each `claude -p`
session runs in an empty folder with the session environment variables removed and these flags:
`--model claude-haiku-5-5 --setting-sources project --strict-mcp-config --no-session-persistence
--max-budget-usd 0.25 --output-format json`. Every session is written to
[`results/claude/sessions.csv`](results/claude/sessions.csv) before it starts, and the ledger refuses
sessions past `--max-sessions` (80 here).

## Limits

- One small local model, 4-bit, greedy decoding, answers only (no working shown). A model allowed to
  reason, or a larger one, may use rules differently; the Haiku cross-check is one run.
- The tasks are synthetic and were tuned on a separate probe
  range (seeds 9000 and up, never in any split) so the model failed often enough. Families the
  model already passed almost always in that probe were dropped (picking the largest decimal, JSON
  with a number in words, age from a birth date); the probe output for them is not shipped.
- 10 SELECT and 34 CONTROL tasks per rule, thresholds fixed in advance and never tuned. A bigger
  CONTROL set might have caught the side effects; it was not tried.
- Answers are deterministic, so "three samples per cell" means three runs of learn and jury on
  disjoint TRAIN tasks; the no-memory arm is one run. Intervals cover which tasks were drawn, not
  decoding noise or prompt wording.
- Prompts that share a memory share a precomputed key-value cache; this gave identical replies to
  the uncached path on the sample of prompts checked during the build (not shipped), not on every prompt.
- On Claude, the memories are the local model's rules from run 0, tasks are answered 10 to a session,
  and the run-0 tested memory holds a single rule about a family Haiku never failed.
- Not tried: rules written by a stronger model, retrieving only the rules relevant to a task,
  merging duplicate rules, longer TRAIN sets, multi-step or tool-using agents.

## Development

```sh
git clone https://github.com/real-adi1806/rulejury && cd rulejury
uv sync --extra dev && uv run pytest
```

## Prior art

Memory that only grows: Reflexion (Shinn et al. 2023, arXiv 2303.11366), ExpeL (Zhao et al. 2023,
2308.10144), Agent Workflow Memory (Wang et al. 2024, 2409.07429), Voyager (Wang et al. 2023,
2305.16291), A-MEM (Xu et al. 2025, 2502.12110) and Mem0 (Chhikara et al. 2025, 2504.19413).

Memory that is tested before it is kept, all 2026 and closer to this repo: "When Should Agents
Remember? Falsification-Gated Self-Evolution for LLM Agents" (2611.14326) treats each lesson as a
hypothesis and commits it only after a test; "SkillOpt" (2605.23904) accepts a skill edit only if a
held-out score improves; "SkillEvolBench" (2605.24117) compares evolved skills with no-skill
controls; "More Memory, Worse Agents" (2610.27406) argues against storing abstractions at all;
"MemTrial" (2610.11732) trusts memory only after it predicts unseen cases. This repo claims no new
method. It is a small, code-graded, fully reproducible replication on a free local model: per-rule
replay on SELECT and unrelated CONTROL tasks, deletion of rules that fail, and a comparison against
both no memory and keep-everything memory on unseen tasks, with the size of each memory. Prior art
was found with a handful of searches, not a systematic review.

## Model credit

**Qwen3-4B-Instruct-2507**, 4-bit MLX conversion `mlx-community/Qwen3-4B-Instruct-2507-4bit`,
revision `50d4277`. Licence Apache-2.0: the conversion's model card says `license: apache-2.0` and
links to the base model, whose LICENSE file is the Apache License 2.0 (both read 8 Dec 2026). The
weights are downloaded at run time, not shipped here.

## Licence

MIT, see [LICENSE](LICENSE).
