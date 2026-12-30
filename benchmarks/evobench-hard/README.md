# EvoBench hard tasks, first batch (0.1.0, draft)

Twenty tasks over five small pure-Python repositories (about 340 to 800 lines each) that were written for this project. The
pilot tasks were too easy for the task model to show any improvement; these are meant to be hard enough. A first check
with one real run per task solved 8 of 20 (see "Difficulty check"), inside the target for the plain agent B0 of 30 to 60%
(research-methodology.md section 4). One run per task is a rough estimate, not a calibration.

This is a draft for EvoBench v1, not a frozen version. Tasks may still change or be dropped after calibration.

| Repository | Split | Task | Family | Difficulty |
|---|---|---|---|---|
| tabula (spreadsheet engine) | train | tabula-copy-area | feature | hard |
|  |  | tabula-cycle-errors | bugfix | hard |
|  |  | tabula-row-operations | feature | hard |
|  |  | tabula-stale-totals | bugfix | hard |
| weft (template engine) | train | weft-escaping-rules | bugfix | hard |
|  |  | weft-inheritance | feature | hard |
|  |  | weft-raw-and-trim | feature | medium |
|  |  | weft-scopes | bugfix | hard |
| trove (dependency resolver) | selection | trove-constraint-tests | testfix | hard |
|  |  | trove-install-plan | feature | hard |
|  |  | trove-one-name-rule | refactor | hard |
|  |  | trove-wrong-solutions | bugfix | hard |
| loomq (asyncio workflow runner) | test | loomq-cancellation | bugfix | hard |
|  |  | loomq-journal | feature | hard |
|  |  | loomq-one-runner | refactor | medium |
|  |  | loomq-resources | feature | hard |
| mergekit (diff, patch and merge) | test | mergekit-apply-tests | testfix | hard |
|  |  | mergekit-exact-text | bugfix | hard |
|  |  | mergekit-strict-types | typefix | medium |
|  |  | mergekit-three-way | feature | hard |

The difficulty column is the author's guess. What is meant to make the tasks hard:

* The rules are written down completely, in the task or in a document in the repository, but the visible tests cover few of
  them. An agent that stops when the visible tests pass will usually fail.
* Bug reports describe symptoms. There are several causes, and not all are mentioned.
* Features touch several modules and interact with rules that already exist.

## Splits

`splits/draft.yaml` separates the tasks by repository: 6 for training, 2 reserved for skill trials, 4 for judging candidates
and 8 for the final measurement. These numbers are far too small to detect a realistic learning effect; the batch is for
calibration and for rehearsing a study.

## What is here, and what is not

As for the pilot (ADR-018): `tasks.yaml`, `manifest.yaml` and `sealed.lock.json` are committed. The base trees in `repos/` are
generated and ignored by git. The solved repositories, hidden tests and reference patches are only in
`benchmarks/sealed/evobench-hard/`, which never enters git. **Keep a private backup of
`benchmarks/sealed/evobench-hard/source/`**: without it, the benchmark can be neither rebuilt nor graded.

```bash
evoloop bench-build --source benchmarks/sealed/evobench-hard/source --public benchmarks/evobench-hard \
    --sealed benchmarks/sealed/evobench-hard/build --name evobench-hard --version 0.1.0
evoloop bench-validate --public benchmarks/evobench-hard --sealed benchmarks/sealed/evobench-hard/build
```

## Validation (2026-12-30)

All 20 tasks pass `bench-validate` in the sandbox: the hidden tests fail on the base, the visible tests pass on it (except for
the two `testfix` tasks, where they fail by design), and the reference passes both without touching a protected path.

The tasks were drafted by Claude Opus 5.6. If the task model is from the same family, that is a known bias
(research-methodology.md section 9).

## Difficulty check (2026-12-30)

One attempt per task with `gpt-6-luna` and the plain agent of that time (now
`configs/harness/v0-pilot.yaml`, no learning), graded with the hidden
tests. Limits per run: 40 steps, 400,000 tokens, 900 s, $0.05. All 20 runs cost $0.091 in total, at the unverified prices of
the model config.

| | Solved | Tasks solved |
|---|---|---|
| Train repositories (tabula, weft) | 5 of 8 | copy-area, cycle-errors, stale-totals, raw-and-trim, scopes |
| Selection (trove) | 1 of 4 | install-plan |
| Test (loomq, mergekit) | 2 of 8 | one-runner, three-way |
| **All** | **8 of 20 (40%)**, 95% interval 22 to 61% | |

* "Solved" is the study's definition: the hidden and regression tests pass and the agent finished by itself.
  `loomq-resources` passed the tests but ran out of steps before finishing, so it counts as not solved.
* **Seven runs hit a limit**, all on tasks that count as not solved: six the agent's own workflow limit of 37 steps, one
  (`mergekit-apply-tests`) the token limit.
* **94 of 495 steps (19%) were lost to one mistake**: the model called a tool without the required `rationale`, and the
  refused call used up a step. In five of the runs that hit the step limit it cost 9 to 13 steps. So part of the measured
  difficulty is the tool format, not the task. All 94 calls were edits. The initial agent now states the rule more clearly
  (ADR-030); the check was repeated with it, see below.
* The other five failures finished normally with passing visible tests and failing hidden tests, as the tasks intend.

### Repeated with the clearer rationale rule (2026-12-30)

The same tasks, model and limits, one attempt each, with the initial agent of ADR-030 (`configs/harness/v0.yaml`). It cost
$0.085.

| | Old agent | New agent |
|---|---|---|
| Solved | 8 of 20 (95% interval 22 to 61%) | 6 of 20 (15 to 52%) |
| Edits refused for a missing rationale | 94 of 234 (40%) | 77 of 218 (35%) |
| Runs that did not finish by themselves | 7 | 2 |

* **The clearer rule did not fix the mistake.** The share of refused edits is within what chance gives.
* **The difference in solved tasks shows nothing** about the two agents: three tasks were lost and one was gained, with one
  attempt each. Taken together, 14 of 40 attempts (35%) were solved.
* None of the tasks whose runs hit a limit before and finished now was solved. The lost steps were not what kept them from
  being solved.

### Four tasks with strict tool schemas (2026-12-30)

The `rationale` argument now comes first and the provider enforces the schemas (ADR-031,
`configs/models/openai-gpt-6-luna-coder-strict.yaml`). One attempt at each of the four tasks that had the most refused edits,
same agent and limits as the repeated check. It cost $0.018.

| Task | Refused edits before | Refused edits now | Result now |
|---|---|---|---|
| `loomq-journal` | 14 of 28 | 0 of 14 | finished, not solved (13 of 15 hidden tests) |
| `weft-inheritance` | 13 of 24 | 0 of 20 | step limit, not solved (14 of 19) |
| `loomq-resources` | 10 of 22 | 0 of 11 | **solved** |
| `mergekit-apply-tests` | 8 of 16 | 0 of 1 | finished, not solved (5 of 8) |
| **All** | **45 of 90** | **0 of 46** | 1 of 4 solved (0 of 4 before) |

* **The mistake is gone** in these runs. They were chosen because they had it most, so some drop was to be expected, but not
  to zero.
* **This does not measure the difficulty again.** Four hand-picked tasks with one attempt each say nothing reliable about
  how many tasks are solved. The 35% above belongs to the old tool format.

### All 20 tasks with strict tool schemas (2026-12-30)

The same setup on all 20 tasks, one new attempt each (the four above were run again). It cost $0.073.

| | Old agent | Clearer rule (ADR-030) | Rationale first, strict (ADR-031) |
|---|---|---|---|
| Solved | 8 of 20 (22 to 61%) | 6 of 20 (15 to 52%) | 6 of 20 (15 to 52%) |
| Edits refused for a missing rationale | 94 of 234 | 77 of 218 | **0 of 153** |
| Runs that did not finish by themselves | 7 | 2 | 1 |
| Cost | $0.091 | $0.085 | $0.073 |

* Solved: `loomq-one-runner`, `loomq-resources`, `mergekit-three-way`, `tabula-copy-area`, `trove-install-plan`,
  `weft-scopes`. By split: train 2 of 8, selection 1 of 4, test 3 of 8.
* **30% is the lower edge of the 30 to 60% target**, and one attempt per task leaves a wide interval.
* **The refused edits were not what made the tasks hard.** Without them, no more tasks were solved.
* 13 of the 14 failures finished normally with passing visible tests and failing hidden tests. The other one,
  `weft-inheritance`, ran out of steps in all but the second check, where it stopped after five refused edits.
* Over the three checks, 3 tasks were solved every time, 7 sometimes and 10 never.
