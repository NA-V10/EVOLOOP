# EvoBench medium tasks, second batch (0.1.0, draft)

Twenty tasks over five small pure-Python repositories written for this project. In three checks the first batch
([evobench-hard](../evobench-hard/README.md)) had 20 of 60 attempts solved, at the lower edge of the 30 to 60% target for the
plain agent B0 (research-methodology.md section 4). This batch is meant to be somewhat easier. **Its difficulty has not been
measured**: no model has run on these tasks yet.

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
    --sealed benchmarks/sealed/evobench-medium/build --name evobench-medium --version 0.1.0
evoloop bench-validate --public benchmarks/evobench-medium --sealed benchmarks/sealed/evobench-medium/build
```

## Validation (2027-01-01)

All 20 tasks pass `bench-validate` in the sandbox: the hidden tests fail on the base, the visible tests pass on it (except for
the two `testfix` tasks, where they fail by design), and the reference passes both without touching a protected path. For the
bugfix and typefix tasks, each edit that makes the base was also applied to the solved repository alone: the hidden tests
noticed every one.

The tasks were drafted by Claude Opus 5.6. If the task model is from the same family, that is a known bias
(research-methodology.md section 9).
