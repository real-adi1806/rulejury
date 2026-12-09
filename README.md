# rulejury

A controlled experiment, and the harness to rerun it on your own model. The question: does an agent
get better by writing one-line rules from its own mistakes?

[![tests](https://github.com/real-adi1806/rulejury/actions/workflows/tests.yml/badge.svg)](https://github.com/real-adi1806/rulejury/actions/workflows/tests.yml) [![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

**Answer for Qwen3 4B: no.** Over three independent runs on 300 held-out tasks it passed 55.3% with
no memory, 55.4% with every rule it wrote and 56.1% with only the rules that passed a test, and every
paired 95% interval includes zero.

![TEST pass rate per memory](figures/headline.png)

The harness asks the same question of another model. It collects the model's mistakes on TRAIN
tasks, has the model write one rule per mistake, tests each rule alone on fresh tasks before keeping
it, then compares no memory, every rule and the tested rules on TEST tasks that no earlier step has
seen. Code grades every answer. `rulejury replicate --model mlx:<hugging face path> --smoke` runs
the whole path on 20 TEST tasks, in about three minutes for the 4B model here
([details](#run-it-on-your-own-model)).

## What the experiment found

Every number below is read from the file named after it; `uv run rulejury report` rebuilds
`results/results.json` from the stored replies. Here the agent is a 4B model answering one short
data task at a time.

1. **Testing each rule shrank memory from 57 rules to 4, with no measurable loss.** Of 57 rules
   written across the three runs (19 per run, 352 to 383 prompt tokens), the per-rule test kept 1, 2
   and 1 of them (40 to 47 tokens): 14 times fewer rules and 8 times fewer tokens. Tested memory
   against every rule: +0.7 points (95% CI -2.9 to +4.2), so a loss of up to 2.9 points is not ruled
   out. Tested against no memory: +0.8 points (-3.3 to +4.8). Every rule against no memory: +0.1
   points (-4.6 to +4.8). Source: `headline` in [`results/results.json`](results/results.json).
2. **Rules moved single task families a lot, in both directions, and the moves cancelled out.**
   Keeping every rule raised fence posts from 46.7% to 71.1% (+24.4 points, 95% CI +6.7 to +43.3),
   nulls from 20.0% to 38.9% (+18.9 points, 95% CI +7.8 to +31.1) and day/month dates from 76.7% to
   85.6% (+8.9 points, 95% CI +2.2 to +17.8). It lowered European numbers from 66.7% to 50.0% (-16.7
   points, 95% CI -31.1 to -3.3), the buried unit note from 13.3% to 0.0% (-13.3 points, 95% CI -26.7
   to -3.3) and mixed units from 86.7% to 75.6% (-11.1 points, 95% CI -22.2 to -2.2). Each family is
   30 TEST tasks. 9 of the 20 per-family intervals in the [table](#per-family) miss zero, where about
   1 would by chance if nothing moved (no correction for multiple comparisons). Source:
   `pooled.by_family` and `pooled.by_family_diffs` in [`results/results.json`](results/results.json).
3. **Rules act on tasks they do not name.** The tested memories held no rule about mixed units,
   inclusive days or plain arithmetic, yet moved them from 86.7% to 66.7% (-20.0 points, 95% CI -32.2
   to -10.0), from 70.0% to 84.4% (+14.4 points, 95% CI +1.1 to +28.9) and from 66.7% to 78.9% (+12.2
   points, 95% CI +2.2 to +24.4). Each kept rule, alone in memory, had gained 2 to 4 of its 10 SELECT
   tasks; on TEST it moved its own family by -1 to +6 of 30 and the other 270 tasks by -8 to +15. A
   one-sentence note shifts a small model's answers on unrelated tasks about as much as on the tasks
   it was written for, and the 34 CONTROL tasks per rule did not catch that. This is the likely
   reason the test could not pick winners. Source: `kept_rule_transfer` in
   [`results/results.json`](results/results.json).
4. **The test is not fooled by irrelevant rules.** Replayed on another family's SELECT tasks, none of
   the 57 rules passed the +2 gate (gains -3 to +1). This check was added after the main results.
   Source: [`results/placebo_gate.json`](results/placebo_gate.json).
5. **On Claude Haiku 5.5: 92.8%, 96.1% and 97.2%, and the gap is not the rule doing its job.** On 180
   TEST tasks (56 `claude -p` sessions), no memory passed 167/180 (92.8%), every rule 173/180 (96.1%)
   and tested memory 175/180 (97.2%). Tested minus none is +4.4 points, 95% CI +0.0 to +8.9: the lower
   end is exactly zero. The one rule in that tested memory is about fence posts, which Haiku answered
   20 of 20 under every memory. Most misses came from a few sessions in which Haiku answered without
   working (under 100 output tokens, no thinking): 12 of 13 misses with no memory in 3 sessions, 7 of 7
   with every rule in 2, and 2 of 5 with tested memory in 1. The 10 tasks in a session share one
   reply. Source: [`results/claude/summary.json`](results/claude/summary.json) and
   [`results/claude/replies.jsonl`](results/claude/replies.jsonl).

### What this does not show

- It is one small model (Qwen3 4B, 4-bit, greedy decoding, answers only, no working shown). A larger
  model, or one allowed to reason, may use rules differently. The Haiku cross-check is one run, with
  the small model's rules carried over.
- The tasks are synthetic: eight short data traps and two controls, generated from seeds and tuned
  so this model failed often. Multi-step or tool-using agents were not tried.
- It does not show that rule memory never helps. It shows that here, rules a model wrote from its
  own mistakes did not help overall, and that a 10-task SELECT test plus a 34-task CONTROL check
  could not tell which rules would.
- The intervals cover which tasks were drawn, not decoding noise or prompt wording.

## Install

```sh
git clone https://github.com/real-adi1806/rulejury && cd rulejury && uv sync --extra dev
```

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv fetches it). Running a model also needs
`--extra local` (mlx-lm, so Apple silicon; nothing else was tried). Rebuilding the numbers works
without it.

## Run it on your own model

```sh
uv sync --extra local --extra dev
uv run rulejury replicate --model mlx:<hugging face path> --smoke   # 1 run, 20 TEST tasks
uv run rulejury replicate --model mlx:<hugging face path>           # the full design, 3 runs, 300 TEST tasks
```

`replicate` copies the frozen task files into `runs/<model>/`, then runs learn, test and the TEST
comparison exactly as in the main experiment and writes the same `results.json` there. It never
reads or changes `results/`. An interrupted run resumes from the replies on disk. `--smoke` keeps 2
tasks per family in each split and does one run: it checks that every step works, and its numbers
mean nothing. Real output of a smoke run, on the model from the results above named by path:

```
$ uv run rulejury replicate --model mlx:mlx-community/Qwen3-4B-Instruct-2507-4bit@50d4277 --smoke
model qwen3-4b-instruct-2507-4bit-50d4277: 1 run(s), 20 TEST tasks, 189.7 s
smoke test: this checks that every step runs; too few tasks for the numbers to mean anything
rules written per run [11], kept [0], tokens [217] -> [0]
run 0: no memory 12/20, every rule 14/20, tested rules 12/20
tested minus none: +0.0 points (95% CI +0.0 to +0.0)
tested minus naive: -10.0 points (95% CI -30.0 to +10.0)
naive minus none: +10.0 points (95% CI -10.0 to +30.0)
all numbers: runs/qwen3-4b-instruct-2507-4bit-50d4277-smoke/results/results.json
```

That run sent 214 model calls in its test phase on an Apple silicon Mac that was running another GPU job at the time.
The full design sent 2,517 calls for learning and testing rules and 2,700 for the TEST comparison
on Qwen3 4B; another model writes a different number of rules, so its count will differ.

The `--model` flag:

- `mlx` (the default): `mlx-community/Qwen3-4B-Instruct-2507-4bit` at revision `50d4277`, the model
  behind every result above.
- `mlx:<hugging face path>`, optionally `@<revision>`: another MLX chat model. Each model's replies
  are stored apart, under a name made from its path. Only the Qwen3 4B model has been run this way.
- `fake`: no model, a stand-in the tests use. `uv run rulejury replicate --model fake --smoke` checks
  the plumbing on any machine in about a second.

The tasks were tuned so that Qwen3 4B fails often. A stronger model may make too few TRAIN mistakes
to write many rules from (Haiku passed 92.8% with no memory).

## Rebuild the numbers from the stored replies

No model, no network, a few seconds:

```sh
uv run rulejury report     # rewrites results/results.json (only generated_utc changes) and prints its headline block
uv run pytest              # 49 tests, including one that checks this README against results.json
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

## Full results (8 Dec 2026)

All numbers are read from [`results/results.json`](results/results.json). Pass rates from a single
run, and Claude's, use Wilson 95% intervals. Pooled rows average the three runs per task first, so
their intervals are 95% bootstrap intervals over the 300 TEST tasks, as are all paired differences
(10,000 resamples; 180 tasks for Claude).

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

### What the rule test did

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

Differences are in points against no memory, with paired 95% bootstrap intervals over the 30 TEST
tasks of each family.

| Family | What the trap is | No memory | Naive | Tested | Naive minus none | Tested minus none |
|---|---|---|---|---|---|---|
| eu | semicolon CSV, `1.250` means 1250 | 66.7% | 50.0% | 65.6% | -16.7 (-31.1 to -3.3) | -1.1 (-15.6 to +12.2) |
| dmy | dates are day/month, one date gives it away | 76.7% | 85.6% | 80.0% | +8.9 (+2.2 to +17.8) | +3.3 (-4.4 to +13.3) |
| rows | CSV with a comment line, header and TOTAL line | 40.0% | 33.3% | 28.9% | -6.7 (-25.6 to +12.2) | -11.1 (-28.9 to +5.6) |
| units | add kg and g (km and m, L and ml) | 86.7% | 75.6% | 66.7% | -11.1 (-22.2 to -2.2) | -20.0 (-32.2 to -10.0) |
| nulls | mean of a JSON field with nulls | 20.0% | 38.9% | 27.8% | +18.9 (+7.8 to +31.1) | +7.8 (-2.2 to +16.7) |
| buried | a note mid-list says totals go in pence or cents | 13.3% | 0.0% | 6.7% | -13.3 (-26.7 to -3.3) | -6.7 (-20.0 to +4.5) |
| days | count days with both ends included | 70.0% | 62.2% | 84.4% | -7.8 (-23.3 to +7.8) | +14.4 (+1.1 to +28.9) |
| posts | a post at each end of a fence | 46.7% | 71.1% | 54.4% | +24.4 (+6.7 to +43.3) | +7.8 (-5.6 to +21.1) |
| arith | control, never gets rules | 66.7% | 71.1% | 78.9% | +4.4 (-11.1 to +18.9) | +12.2 (+2.2 to +24.4) |
| word | control, never gets rules | 66.7% | 66.7% | 67.8% | +0.0 (-10.0 to +10.0) | +1.1 (-8.9 to +11.1) |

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
   under each memory, plus each tested memory with one rule removed. `replicate` does the same for
   another model in a folder of its own.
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

Every command takes the same `--model` flag as `replicate`. Replies are stored under
`results/raw/<model>/`, one file per memory, so reruns resume and the no-memory replies are
computed once.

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

- The tasks were tuned on a separate probe range (seeds 9000 and up, never in any split) so the
  model failed often enough. Families the model already passed almost always in that probe were
  dropped (picking the largest decimal, JSON with a number in words, age from a birth date); the
  probe output for them is not shipped.
- 10 SELECT and 34 CONTROL tasks per rule, thresholds fixed in advance and never tuned. A bigger
  CONTROL set might have caught the side effects; it was not tried.
- Answers are deterministic, so "three samples per cell" means three runs of learn and test on
  disjoint TRAIN tasks; the no-memory arm is one run.
- Prompts that share a memory share a precomputed key-value cache; this gave identical replies to
  the uncached path on the sample of prompts checked during the build (not shipped), not on every prompt.
- On Claude, the memories are the local model's rules from run 0, tasks are answered 10 to a session,
  and the run-0 tested memory holds a single rule about a family Haiku never failed.
- `replicate` runs MLX models only, so Apple silicon. `--model fake` runs anywhere but tests only the
  plumbing.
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
