# EvoBench pilot (0.1.0)

Twelve tasks over three small pure-Python repositories. They exist for the Milestone 1 real-provider pilot
(measuring tokens and cost per run, checking that a real model can solve a real task end-to-end), for early
calibration, and for testing the grader. Task structure and validation follow research-methodology.md section 4.

**These tasks are burned for reporting.** Pilot runs are inspected by hand while the runtime is tuned, so no pilot
task, and no repository they are built on, may appear in a reported EvoBench split (v1 or later).

| Repository | Task | Family | Difficulty |
|---|---|---|---|
| ledger (bookkeeping) | ledger-allocate-remainder | bugfix | easy |
| | ledger-statement | feature | medium |
| | ledger-csv-quoting | testfix | medium |
| | ledger-strict-typing | typefix | easy |
| minicron (cron parsing) | minicron-stepped-ranges | bugfix | medium |
| | minicron-names | feature | medium |
| | minicron-extract-fields | refactor | hard |
| | minicron-day-or-weekday | bugfix | hard |
| kvstore (key-value store) | kvstore-ttl-boundary | bugfix | easy |
| | kvstore-nested-transactions | feature | hard |
| | kvstore-lru-recency | testfix | medium |
| | kvstore-lint-clean | typefix | easy |

`refactor` occurs in one repository only, so a family-held-out split can be exercised.

## What is here, and what is not

Committed (public):

* `tasks.yaml`: the TaskSpecs, the only task text the agent sees.
* `manifest.yaml`: the BenchmarkManifest. Its content hash is the benchmark identity.
* `sealed.lock.json`: the sha256 of every sealed bundle. The grader refuses a bundle that does not match.

Not committed (ADR-018):

* `repos/<repo>/<task>/`: the base tree each agent receives. It is generated, gitignored, and pinned by digest in
  `tasks.yaml`. Each tree alone is public to its agent, but the trees of one repository together reveal each other's
  solutions.
* `benchmarks/sealed/evobench-pilot/source/`: the solved upstream repositories, the task edits and the hidden tests.
  `.../build/` holds the sealed bundles (hidden tests, reference patches, expected test ids).

Keep a private backup of `benchmarks/sealed/evobench-pilot/source/`. Without it the pilot cannot be rebuilt or
graded.

## Commands

```bash
evoloop bench-build       # source -> public specs, base trees, sealed bundles and lock (deterministic)
evoloop bench-validate    # per task, in Docker: hidden tests fail on base; reference passes hidden + visible tests
evoloop run-task --task kvstore-ttl-boundary \
    --tasks benchmarks/evobench-pilot/tasks.yaml \
    --repos benchmarks/evobench-pilot/repos --repos-layout variants \
    --model <coder model yaml> --api-key-env <VAR> \
    --sealed benchmarks/sealed/evobench-pilot/build --out var/runs/pilot
```

## Validation (2026-12-26)

All 12 tasks pass `bench-validate`. For each task:

* The hidden tests fail on the base.
* The visible suite passes on the base, except for the two `testfix` tasks, where it fails by design.
* The reference patch passes both the hidden tests and the visible suite, without touching any grader-protected
  path.

Calibration with B0 runs is still to do: it needs the real provider.

Tasks were drafted by Claude Opus 5.5 (the coding assistant that built this repository). If the pilot model is from
the same family, that is a known bias (research-methodology section 9).
