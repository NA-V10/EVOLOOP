# EvoBench medium tasks, second batch (0.1.1, draft)

Twenty tasks over five small pure-Python repositories written for this project. In three checks the first batch
([evobench-hard](../evobench-hard/README.md)) had 20 of 60 attempts solved, at the lower edge of the 30 to 60% target for the
plain agent B0 (research-methodology.md section 4). This batch is meant to be somewhat easier. One
real run per task solved 12 of 20, measured on version 0.1.0 (see "Difficulty check"). One run per task is a rough estimate, not a calibration.

This is a draft for EvoBench v1, not a frozen version. Tasks may still change or be dropped after calibration.

| Repository | Split | Task | Family | Difficulty |
|---|---|---|---|---|
| almanac (recurring events) | train | almanac-free-time | feature | medium |
|  |  | almanac-missed-events | bugfix | medium |
|  |  | almanac-rule-text | feature | medium |
|  |  | almanac-wrong-dates | bugfix | medium |
| strata (layered configuration) | train | strata-file-format | bugfix | medium |
|  |  | strata-list-changes | feature | hard |
|  |  | strata-origin | feature | medium |
|  |  | strata-references | bugfix | medium |
| sift (queries over rows) | selection | sift-groups | feature | medium |
|  |  | sift-one-comparison | refactor | medium |
|  |  | sift-order-tests | testfix | medium |
|  |  | sift-wrong-rows | bugfix | medium |
| pathway (URL router) | test | pathway-build-urls | feature | medium |
|  |  | pathway-one-pattern | refactor | medium |
|  |  | pathway-pattern-tests | testfix | medium |
|  |  | pathway-wrong-route | bugfix | medium |
| gauge (quantities with units) | test | gauge-prefixes | feature | medium |
|  |  | gauge-split | feature | hard |
|  |  | gauge-strict-types | typefix | medium |
|  |  | gauge-wrong-results | bugfix | medium |

The difficulty column is the author's guess. Compared with the first batch:

* Bug reports name every symptom, not only some of them.
* Most changes stay in one or two modules, and the repositories are smaller.
* As before, the rules are written down completely, in the task or in a document in the repository, and the visible tests cover
  few of them. An agent that stops when the visible tests pass will usually fail.

It is a benchmark of its own, not an addition to `evobench-hard`: that one's hash identifies runs that are already recorded.

## Splits

`splits/draft.yaml` separates the tasks by repository: 6 for training, 2 reserved for skill trials, 4 for judging candidates
and 8 for the final measurement. `refactor`, `testfix` and `typefix` do not occur in the training repositories. No repository
occurs in the pilot or in the first batch.

## What is here, and what is not

As for the pilot (ADR-018): `tasks.yaml`, `manifest.yaml` and `sealed.lock.json` are committed. The base trees in `repos/` are
generated and ignored by git. The solved repositories, hidden tests and reference patches are only in
`benchmarks/sealed/evobench-medium/`, which never enters git. **Keep a private backup of
`benchmarks/sealed/evobench-medium/source/`**: without it, the benchmark can be neither rebuilt nor graded.

```bash
evoloop bench-build --source benchmarks/sealed/evobench-medium/source --public benchmarks/evobench-medium \
    --sealed benchmarks/sealed/evobench-medium/build --name evobench-medium --version 0.1.1
evoloop bench-validate --public benchmarks/evobench-medium --sealed benchmarks/sealed/evobench-medium/build
```

## Validation (2027-01-01)

All 20 tasks pass `bench-validate` in the sandbox: the hidden tests fail on the base, the visible tests pass on it (except for
the two `testfix` tasks, where they fail by design), and the reference passes both without touching a protected path. For the
bugfix and typefix tasks, each edit that makes the base was also applied to the solved repository alone: the hidden tests
noticed every one. `bench-validate` was repeated for 0.1.1, again with 20 of 20.

## Difficulty check (2027-01-01, version 0.1.0)

One attempt per task with `gpt-6-luna` (`configs/models/openai-gpt-6-luna-coder-strict.yaml`) and the plain agent
(`configs/harness/v0.yaml`, no learning), graded with the hidden tests. Limits per run: 40 steps, 400,000 tokens, 900 s, $0.05.
All 20 runs cost $0.045 in total, at the unverified prices of the model config.

| | Solved | Tasks solved |
|---|---|---|
| Train repositories (almanac, strata) | 4 of 8 | free-time, rule-text, wrong-dates, file-format |
| Selection (sift) | 2 of 4 | one-comparison, wrong-rows |
| Test (pathway, gauge) | 6 of 8 | build-urls, one-pattern, wrong-route, prefixes, strict-types, wrong-results |
| **All** | **12 of 20 (60%)**, 95% interval 39 to 78% | |

* Every run finished by itself with passing visible tests. All eight failures are failures of the hidden tests, as the tasks
  intend; no run hit a limit.
* The first batch had 6 of 20 solved with the same model, agent and limits. The intervals overlap (15 to 52% there), so that
  this batch is easier is likely, not shown. Together, the two batches have 18 of 40 solved (45%).
* 60% is the upper edge of the 30 to 60% target. The `test` repositories, where the target matters most, are above it with 6 of
  8, but eight single attempts say little.

The eight failed patches were compared with the written rules:

* Seven break a rule that is written down: `gauge-split`, `pathway-pattern-tests`, `sift-groups`, `sift-order-tests`,
  `strata-list-changes`, `strata-origin` and `strata-references`.
* `almanac-missed-events` failed only on a point the documents left open: whether two spans of 0 minutes at the same moment
  overlap. Were it counted as solved, the result would be 13 of 20 (65%, 95% interval 43 to 82%). It is counted as a failure.

An earlier version of this section also put `sift-groups` down to unclear wording. Running the failed patch again showed that
it broke clear rules as well.

## Changes in 0.1.1 (2027-01-01)

Three points were made clear in the documents the agent reads. Program code, hidden tests and task statements are unchanged.

* almanac, `docs/RULES.md`: when spans of 0 minutes overlap each other and longer ones.
* sift, `docs/QUERIES.md`, "Groups": where spaces may be, and that the names of the functions are written in lower case.
* sift, `docs/QUERIES.md`, "Order": an order without a field, or a field without a name, is an error.

The result above belongs to 0.1.0 (`sha256:e5f9a53dee81...`). **No model has run on 0.1.1**
(`sha256:3a420d714cf4...`), so its difficulty may be slightly lower. A private copy of the 0.1.0 source is in
`benchmarks/sealed/evobench-medium/archive-0.1.0/`.

The tasks were drafted by Claude Opus 5.6. If the task model is from the same family, that is a known bias
(research-methodology.md section 9).
