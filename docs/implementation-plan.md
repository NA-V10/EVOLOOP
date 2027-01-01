# Implementation Plan (v0.1 draft)

Each milestone ends with: tests run (output recorded), functionality demonstrated, docs and ADRs updated, a
completed/incomplete report, and a risk review. **No milestone is declared complete because files exist.** The
milestone order follows the spec exactly.

| M | Scope | Exit criteria (verifiable) |
|---|---|---|
| 0 | Spec, contracts, skeleton | All M0 acceptance tests below pass in CI |
| 1 | Runtime, providers (OpenAI-compatible, Fake, Replay), tools, hardened Docker sandbox, budget guard | Fake-provider agent solves 3 scripted toy tasks end-to-end in the sandbox. A real-provider agent solves at least one EvoBench pilot task. Sandbox safety tests pass (network blocked, FS escape blocked, timeout kill, fork bomb contained, canary secret absent). Measured tokens/run and $/run from 10 pilot runs feed back into the R1 budget. |
| 2 | Trajectory sink, Postgres models plus migrations for trajectories and registry, artifact store, retrieval API | Migrations go up and down cleanly. Immutability triggers are enforced. A run produces a complete trajectory with all required fields. A ReplayProvider re-run of a stored trajectory reproduces an identical event sequence. |
| 3 | Analyzer (deterministic, attribution gate, LLM classifier, clustering), four memory stores, Qdrant, provenance, dedup, supersession | Golden-trajectory tests yield expected categories from the deterministic extractors. Environmental faults are not attributed to the model. Every consolidated item has provenance back to trajectories. Retrieval logging works. |
| 4 | Baselines B0, B1, B2, including skill trials | B0, B1 and B2 run on a pilot split under fairness checks. A skill goes proposed → trial → validated or rejected with recorded evidence. |
| 5 | Candidate generation, HarnessPatch validation, risk classifier, archive, parent selection, harness git store | Invalid or forbidden-path patches are rejected. High-risk patches go to approval. Lineage is queryable. |
| 6 | Grader, paired evaluation, statistics, promotion gate, rollback, sealed schema | Leakage tests pass (learner role is denied on sealed). Benchmark-tampering test aborts. A regression candidate is rejected and preserved. An improving scripted candidate is promoted and traceable. Rollback restores the pointer. |
| 7 | REPO: features, LinTS/LinUCB, policy versioning, checkpoint and rollback; B3 uniform selector | Simulation test: on a synthetic bandit environment with a known best arm per context, LinTS regret is below uniform. Rewards are constructible only from comparisons. Policy rollback restores state bit-exactly. |
| 8 | EvoBench v1 freeze, calibration, pre-registration, B0–B4 plus ablation runs | Pre-registration committed before runs. All runs exported with manifests. `evoloop experiment report` regenerates every number from exports (a tested command instead of a notebook, ADR-027). |
| 9 | API completion plus dashboard views | All views render real data from M8 runs, with empty states otherwise. Approval queue works end-to-end. |
| 10 | Reproducibility package, technical report | Clean-machine replay from exports reproduces reported tables. The report lists deviations and null results. |

## Milestone 0: deliverables

1. These documents plus ADRs 001–010.
2. Project skeleton: `uv` project (Python 3.12/3.13), ruff, mypy `--strict` on `src/`, pytest, import-linter, pre-commit,
   and a CI workflow (GitHub Actions on Linux) once a remote exists.
3. `evoloop.contracts`: all Pydantic contracts and Protocols from data-model.md, plus JSON Schema export.
4. `HarnessSchema`, an `ALLOWED_PATHS` map per strategy arm, and the risk classification table, as data.
5. A pure-function `metrics` module implementing P, ΔP, LE, GG, FR, KU, IAR, RLE, CAG and regression rate on
   `MetricsInput` records. There is no DB yet.
6. `ExperimentConfig` schema plus B0–B4 example configs and a fairness-invariant checker.
7. EvoBench task-spec format plus a deterministic, repo-disjoint split assigner, tested on a dummy manifest.
8. `FakeProvider` (deterministic, scripted) as the first provider, because every later unit test depends on it.

## Milestone 0 acceptance tests

| ID | Test | Pass condition |
|---|---|---|
| M0-T1 | Contract round-trip | Every contract survives `model_validate(model_dump_json())` with equality. Property-based tests via hypothesis. |
| M0-T2 | Strict contracts | Unknown fields are rejected and contracts are frozen (mutation raises) |
| M0-T3 | JSON Schema export | Generated schemas match committed `schemas/*.json`, so drift fails CI |
| M0-T4 | Content hashing | `HarnessBundle.content_hash` is stable across key order and process restarts, and changes on any field change |
| M0-T5 | Patch path safety | A `HarnessPatch` to a non-allowed path (for example `limits`, or a nonexistent `evaluation.*`) is rejected. An allowed patch yields a valid bundle. |
| M0-T6 | Risk table | Patches touching `tools.permissions` or `tools.enabled` classify as `high`. `routing`/`limits` are not addressable (ADR-011) and also classify as `high`. |
| M0-T7 | Reward provenance | `VerifiedReward` cannot be instantiated outside `evaluation` (constructor guard). An import-linter contract forbids learning modules from importing the factory. |
| M0-T8 | Module boundaries | import-linter: `runtime` imports no learning module, and learning modules do not import `evaluation.sealed` |
| M0-T9 | Metric definitions | Each metric matches hand-computed fixtures, including edge cases (zero cost, no failures, negative ΔP) with defined behaviour (`None` plus a reason, never a silent 0) |
| M0-T10 | Fairness checker | B0–B4 example configs pass. A config that differs outside `learning` (for example model or limits) is rejected with a named field. |
| M0-T11 | Split assigner | Deterministic for a seed, repo-disjoint across train/selection/test, and the family-held-out slice is absent from train |
| M0-T12 | TaskSpec sealing | `TaskSpec` has no field that can hold hidden tests or reference solutions (schema assertion) |
| M0-T13 | FakeProvider determinism | The same script and request give the same response and usage. The provider can be swapped behind `ModelProvider`. |
| M0-T14 | Tooling gates | `ruff check`, `ruff format --check`, `mypy --strict src/`, `lint-imports` and `pytest` all exit 0 |

M0 needs **no** Docker, database or API key.

## Decisions needed from you before or during M0

1. **Model provider and budget** (blocks M1 real runs, not M0). No API keys or local models were found, and this
   hardware cannot run experiment-scale local inference. Needed: provider, model, and a rough total budget for M8. The
   M1 pilot will replace the R1 estimate with measured numbers.
2. **Benchmark**: approve the custom EvoBench v1 (recommended), or require an external benchmark such as SWE-bench from
   the start (needs a larger host).
3. **`git init`** of `e:\EvoLoop` and a remote for CI (GitHub?).
4. **Spec deviations** to approve: LangGraph deferred (ADR-005), Redis omitted (ADR-006), Langfuse optional (ADR-009),
   skills declarative-only (ADR-002), and the reward computed on the selection split with test sealed (ADR-003).

---

## Milestone 0 report (2026-12-26)

**Status: complete.** All 14 acceptance tests pass. Verified with `python scripts/check.py`, which runs every gate:
ruff check, ruff format check, mypy `--strict` on 46 source files, import-linter (4 contracts kept, 0 broken),
schema-drift check (31 schemas), and pytest (416 passed).

| Test | Where | Result |
|---|---|---|
| M0-T1 round-trip | `tests/unit/contracts/test_roundtrip_and_strictness.py` | pass: every contract type has an example (coverage-checked) plus hypothesis properties |
| M0-T2 strict/frozen | same | pass |
| M0-T3 schema drift | `tests/unit/contracts/test_schemas_hashing_sealing.py` | pass |
| M0-T4 hashing | same | pass: key order, two `PYTHONHASHSEED` subprocesses, per-field change, pinned v0 hash |
| M0-T5 patch safety | `tests/unit/evolution/test_patching.py` | pass |
| M0-T6 risk table | same | pass |
| M0-T7 reward provenance | `tests/unit/evaluation/test_reward.py`, `tests/unit/test_architecture.py` | pass |
| M0-T8 module boundaries | `tests/unit/test_architecture.py` (runs import-linter) | pass |
| M0-T9 metrics | `tests/unit/metrics/test_metrics.py` | pass |
| M0-T10 fairness | `tests/unit/experiments/test_configs_fairness.py` | pass |
| M0-T11 splits | `tests/unit/benchmark/test_splits.py` | pass, including a hypothesis property over random manifests |
| M0-T12 TaskSpec sealing | `tests/unit/contracts/test_schemas_hashing_sealing.py` | pass |
| M0-T13 FakeProvider | `tests/unit/runtime/test_fake_provider.py` | pass |
| M0-T14 tooling gates | `scripts/check.py` | pass |

**Sensitivity check.** Five deliberate violations were injected one at a time and each was caught: a learning module
importing `evoloop.evaluation`, a `hidden_tests` field added to `TaskSpec`, a silent edit to `v0.yaml`, removal of the
reward-issuer guard, and the fairness checker ignoring `limits`. All files were restored afterwards.

**Design changes made during M0** (recorded as ADRs):
* ADR-011: model routing and limits moved out of `HarnessBundle`, so no candidate can buy a bigger model or budget.
* ADR-012: `RunOutcome` is the termination reason only. Pass/fail is defined solely by the grader.
* ADR-013: per-arm path allow-lists. System instructions are evolvable by the `planning_policy` arm. A test caught
  that the first draft left them unaddressable.

**Known limitations, deliberately left for later milestones:**
* The `VerifiedReward` guard is a runtime check plus static scans. Python cannot make it unforgeable against deliberate
  in-process misuse (for example `model_construct`, which a test forbids anywhere in `src/`). The structural guarantees
  come in M6 from the DB roles and the sealed schema.
* The example B0–B4 configs use fake models and a **dummy** manifest (44 placeholder tasks, no real tasks). They test
  wiring only.
* Mapping fields inside frozen contracts (for example `ToolPolicy.guidance`) are shallowly mutable dicts. EvoLoop code
  never mutates them, and content hashes are computed from validated dumps.
* No CI workflow yet: there is no git remote.
* Not exercised yet (no Docker, DB or API key needed for M0): sandbox, persistence, real providers.

**Risks before M1:**
* R1/R2 are still open. M1's real-provider pilot needs the provider and budget decision, and the Docker daemon must
  be running.
* Windows host: shell tooling quirks were seen (PowerShell 5.1 writes UTF-8 with a BOM). Repo files are written via
  Python/uv with LF endings. CI should run on Linux.

---

## Milestone 1 report (2026-12-26)

**Status: all four exit criteria met; awaiting your review.** Decision 1 was made on 2026-12-26: OpenAI
`gpt-6-luna` with a ₹100 budget (about $0.90 after GST). The real-provider pilot ran the same day (below). The
earlier status (both real-provider criteria blocked) is superseded.

Verified with `python scripts/check.py` after the EvoBench pilot was added: ruff, ruff format, mypy `--strict` on
67 source files, import-linter (4 kept, 0 broken), schema drift (32 schemas), and pytest (**550 passed**, including 38
Docker-marked tests against image `evoloop/agent-sandbox:1`, `sha256:4b36ed52…6ff3df`). With no engine reachable, all 38
Docker tests skip cleanly and the 4 non-Docker integration tests pass. The
runtime work was committed as `a5b2f85` and the pilot in a separate commit.

| Exit criterion | Status | Evidence |
|---|---|---|
| Fake-provider agent solves 3 scripted toy tasks end-to-end in the sandbox | **met** | `tests/integration/test_toy_end_to_end.py`. For each of `toy-ranges`, `toy-textstats` and `toy-inventory`: the run finishes, visible tests fail before the fix and pass after, and the extracted patch, applied to a *fresh* sandbox, makes the hidden check pass. The hidden check is also shown to fail on the unpatched repo. |
| A real-provider agent solves at least one EvoBench pilot task | **met** | `gpt-6-luna` passed the sealed grader on 10 of 12 pilot tasks, one run each (real-provider pilot, below). |
| Sandbox safety tests pass | **met** | `tests/safety/` (15 tests): network unreachable (loopback only), rootfs read-only (mount table checked), uid 10001 with zero capabilities and `NoNewPrivs`, no host env or canary secret in the container, hard timeout kill (SIGTERM ignored), fork bomb contained *and* the sandbox recovered, memory bomb killed with the sandbox surviving, detached daemons reaped, stdout and stderr capped, workspace size capped, containers removed. Agent-loop tests: step budget stops an unbounded agent, a long command is killed at the command timeout, shells and wrappers are blocked and never executed, and a secret the agent writes, prints and puts in its summary is redacted from every event and artifact. Path escapes (`..`, absolute paths, planted symlinks) and writes into `.git` are refused. |
| Measured tokens/run and $/run from 10 pilot runs | **met** (12 runs) | Mean 44.4k prompt tokens (83% cached), 1.3k completion tokens, $0.00175 per run at the config's unverified prices (below). |

**EvoBench pilot** (`benchmarks/evobench-pilot/`, ADR-018).
* **Tasks:** 12 tasks over 3 pure-Python repositories written for this project: `ledger`, `minicron` and `kvstore`.
  * Families: 4 bugfix, 3 feature, 2 testfix, 2 typefix (mypy strict and ruff), 1 refactor. The refactor family
    occurs in one repository only, so a family-held-out split is possible (tested).
  * Difficulty, as judged by the author: 4 easy, 5 medium, 3 hard.
* **Validation:** `evoloop bench-validate` passes all 12 tasks in the sandbox. For each task:
  * the hidden tests fail on the base;
  * the visible suite passes on the base, except for the two `testfix` tasks, where it fails by design;
  * the reference patch passes the hidden and visible suites without touching grader-protected paths.
  * Run history: the last full run, through the CLI, passed 12/12. An earlier run had one failure: a Docker exec
    error under host load was graded as a failed task. It passed when re-run alone, and led to the grader's
    retry-then-probe handling of environment faults.
* **Pilot grader:** see ADR-018 for the defences and the evidence for each. The hostile-patch tests are in
  `tests/integration/test_grading.py`.
* **Not done:**
  * Calibration (three B0 runs per task): only one run per task so far (real-provider pilot above).
  * Difficulty labels are the author's judgement until calibrated.
  * Tasks were drafted by Claude Opus 5.5, so same-family bias applies if the pilot model is a Claude model
    (research-methodology section 9).
* **Burned for reporting:** pilot tasks and their repositories must never appear in a reported EvoBench split.
* **Back up the source:** the sealed source (`benchmarks/sealed/evobench-pilot/source/`) exists only on this
  machine. It is gitignored by design, and **must be backed up privately**; without it the pilot can be neither
  rebuilt nor graded.

**Real-provider pilot** (2026-12-26). Model config `configs/models/openai-gpt-6-luna-coder.yaml`: temperature 0,
`reasoning_effort: none`, seed 0, default harness. One run per pilot task, `--max-usd 0.05`, purpose `pilot`.

| Task | Graded | Steps | Prompt tok (cached) | Completion tok | $ |
|---|---|---|---|---|---|
| kvstore-ttl-boundary | pass | 11 | 32,793 (23,938) | 600 | 0.00142 |
| kvstore-nested-transactions | pass | 15 | 94,957 (84,672) | 2,109 | 0.00293 |
| kvstore-lru-recency | pass | 10 | 21,467 (15,244) | 586 | 0.00107 |
| kvstore-lint-clean | pass | 17 | 61,903 (53,155) | 1,114 | 0.00196 |
| ledger-allocate-remainder | **fail** (1 hidden test) | 8 | 15,643 (10,730) | 558 | 0.00088 |
| ledger-statement | pass | 14 | 55,370 (48,100) | 1,550 | 0.00198 |
| ledger-csv-quoting | pass | 11 | 22,586 (17,138) | 1,104 | 0.00127 |
| ledger-strict-typing | pass | 20 | 38,709 (29,518) | 1,182 | 0.00181 |
| minicron-stepped-ranges | pass | 10 | 22,573 (16,250) | 559 | 0.00107 |
| minicron-names | pass | 18 | 90,169 (81,865) | 2,485 | 0.00289 |
| minicron-extract-fields | pass | 14 | 49,035 (40,640) | 2,749 | 0.00262 |
| minicron-day-or-weekday | **fail** (1 hidden test) | 10 | 27,835 (22,365) | 689 | 0.00112 |

* **Totals:** 12 runs, $0.0210 recorded in the spend ledger (plus $0.00002 for `check-provider`), 158 steps,
  median wall time 36 s per run. Every run ended `finished` with its visible tests passing.
* **Costs are estimates.** They are computed from the config's prices ($0.10 / $0.50 / $0.01 per million prompt /
  completion / cached tokens), which come from third-party listings and are **unverified**. Compare them with the
  OpenAI usage page before relying on them.
* **Failures:** in both failed tasks the agent made a plausible fix that passed the visible suite but missed one
  hidden edge case. The grader distinguished them as intended.
* **Grader:** in `minicron-names` the agent edited `tests/test_cron.py`; the grader reverted it before grading
  (protected path), and the task still passed.
* **Loop behaviour:** 12 of 147 tool calls omitted the required `rationale` and one passed an unknown argument. Each
  was rejected with an error message and the model recovered on the next step. No policy violations, no
  `agent_error` or `env_error` outcomes. The largest run used 20 steps (limit 40) and 95k prompt tokens (limit 200k),
  so `LoopSettings` and the example limits need no tuning for this model.
* **Problems found and fixed during the pilot:**
  * `gpt-6-luna` rejects function tools at its default reasoning effort in Chat Completions (HTTP 400).
    `ModelConfig.reasoning_effort` was added and set to `none`.
  * The official endpoint needs `max_completion_tokens` instead of `max_tokens`, and `temperature` is now optional.
  * `run-task` sent no API key unless `--api-key-env` was given. It now defaults to `OPENAI_API_KEY` for
    `api.openai.com` (tested). The failed attempt was rejected with HTTP 401 and cost nothing.
* **Budget (R1):** the spend ledger (ADR-019) caps total real-provider spend at `EVOLOOP_BUDGET_USD` (0.90). With
  $0.879 left, about 500 more pilot-sized runs fit. M8's plan of 1,000 to 3,000 coder runs, plus analyzer, improver
  and meta-worker calls, does not fit; at this model's price the coder runs alone would be roughly $2 to $5, but
  EvoBench v1 tasks are meant to be harder and longer. Re-estimate R1 from these numbers before M8.

**Sensitivity check.** One hardening flag at a time was removed from the container (`--network none`;
`--read-only`; `--cap-drop`/`no-new-privileges`/`--user`), or a host secret was injected into its environment. The
matching safety test failed in all 4 cases. The first version of the read-only test missed its mutant, because
writes fail anyway for a non-root user; it now asserts the mount table. The fork-bomb test failed against the original
reaper, which is what led to ADR-014.

**Delivered.**
* **Sandbox:** `runtime/sandbox/` (Docker sandbox, in-container file helper, PID-1 supervisor) and
  `sandbox/images/agent/Dockerfile`.
* **Agent runtime:** command policy, redaction, `BudgetGuard`, deterministic repo tar and digest verification, 11
  tools with a required rationale, and the agent loop state machine with phase budgets, verify-before-finish gating
  and reflection on failed tests.
* **Providers:** OpenAI-compatible (retries, usage including cached and reasoning tokens, reasoning content
  discarded), Recording, and Replay in strict and sequential modes.
* **Trajectories:** local and in-memory artifact stores, a collecting sink, and trajectory assembly.
* **Toy tasks:** three toy repos with hidden checks.
* **CLI:** `evoloop run-task`. It runs one task in the sandbox with a fake, real or replayed provider, optionally
  records model responses, and writes the trajectory and artifacts under `--out`. API keys come only from the
  environment (`--api-key-env`, default `OPENAI_API_KEY` for `api.openai.com`), which the CLI fills from a gitignored
  `.env` (template: `.env.example`); keys are redacted. `evoloop check-provider` sends one tool-calling request to
  verify a key and model cheaply. Real-provider spend is capped by the ledger (ADR-019). Examples:
  `configs/models/examples/openai-compatible-coder.example.yaml`, `configs/models/openai-gpt-6-luna-coder.yaml`.

**Design changes (ADRs 014–019):**
* ADR-014: the PID-1 supervisor resets the sandbox, triggered from outside the container. The fork-bomb test found
  the earlier exec-based reaper silently failing.
* ADR-015: the tool protocol.
* ADR-016: strict and sequential replay. Strict replay cannot reproduce real-sandbox runs, because pytest timings
  change tool output.
* ADR-017: `RunPurpose.PILOT`.
* ADR-018: benchmarks are built from a sealed source. Only the specs, the manifest and a sha256 lock are committed.
  The pilot grader is hardened against hostile patches.
* ADR-019: an append-only spend ledger caps total real-provider spend.

**Contract changes:**
* `ChatMessage.tool_calls`, with a validator for tool messages.
* `PolicyViolation` event.
* `SandboxSpec`, which `ExperimentConfig.sandbox` now uses.
* `RetrievedItem.text`, `Trajectory.sandbox_image_id`, and the `ArtifactStore` protocol.
* `ModelConfig.temperature` may be `null` (not sent), and `ModelConfig.reasoning_effort` was added. Every model
  config's hash changed, so the example experiment configs were re-pinned; the models' behaviour is unchanged.

**Known limitations:**
* Token counts from the fake provider are byte/4 estimates, not a tokenizer. A 5-step toy run uses about 3.4k prompt
  tokens with them, which says nothing about real cost.
* Docker mounts the tmpfs workspace `noexec`. Agent code runs through `python -m …`, but `./script` will not run. This
  is acceptable for EvoBench (Python-only); revisit if tasks need executables.
* The supervisor runs as the agent's uid, so agent code can kill it. That only destroys its own sandbox (`env_error`).
* Docker-backed tests take about 4 minutes on this host (i3, Docker Desktop). There is still no CI.
* Trajectories are written as JSON files. Persistence is M2.
* Pilot grader: code under test runs inside the test process and could tamper with it from within. It also uses the
  agent image rather than a separate grader image. Both are deferred to M6 (ADR-018).
* `LocalRepoResolver` now accepts several base trees per repository and selects one by digest
  (`from_variants`). CLI layout flag: `--repos-layout variants`.

**Risks before finishing M1 and starting M2:**
* R1 (budget): ₹100 covers M1 and small M2–M4 pilots, not M8 (see the real-provider pilot above).
* Ceiling effect: `gpt-6-luna` solved 10 of 12 pilot tasks on its first try. Tasks this easy leave little room to
  measure improvement; EvoBench v1 needs harder tasks, which calibration in M6 should confirm.
* The pilot used one OpenAI model only. Same-family bias does not apply (tasks were drafted by a Claude model), but
  results say nothing yet about other providers.
* The pilot's sealed source has a single copy on this machine (see above).
* Real models drive the loop differently from scripts: 13 of 147 (9%) of `gpt-6-luna`'s tool calls were invalid (mostly a
  missing `rationale`), all recovered. Other models may recover less well.

---

## Milestone 2 report (2026-12-26)

**Status: all four exit criteria met; awaiting your review.** Branch `m2-storage`, not committed yet.

Verified with `python scripts/check.py`: ruff, ruff format, mypy `--strict` on 81 source files, import-linter
(4 kept, 0 broken), schema drift (32 schemas), and pytest (**583 passed, 0 skipped**, including the Docker tests and
the new Postgres tests against `postgres:16-alpine`).

| Exit criterion | Status | Evidence |
|---|---|---|
| Migrations go up and down cleanly | **met** | `tests/integration/test_db_migrations.py`: upgrade, downgrade to base (no schema, column, constraint, trigger, function or grant left), upgrade again to an identical catalog snapshot; Alembic `compare_metadata` finds no difference from `evoloop.db.tables`. `tests/integration/test_db_cli.py` does the same through `evoloop db`. |
| Immutability triggers are enforced | **met** | `tests/integration/test_db_integrity.py`, run as the schema owner: `UPDATE`, `DELETE` and `TRUNCATE` fail on every immutable table; finalized trajectories cannot change or be deleted; before finalisation only end-of-run columns may change; out-of-sequence events, unregistered artifacts, events after finalisation and finalisation without `task_completed` are refused. |
| A run produces a complete trajectory with all required fields | **met** | `test_stored_run_is_complete_and_replays_identically`: `run-task --db` on a toy task in the real sandbox stores a finalized trajectory with every header field a finished run needs, and every referenced artifact exists and matches its hash. The stored trajectory equals the JSON file written alongside it. |
| A ReplayProvider re-run of a stored trajectory reproduces an identical event sequence | **met** | Same test: `evoloop replay <id>` re-runs from the stored recording in a fresh sandbox; every event matches on everything except timing and raw-output fields (ADR-021), and the recording is fully consumed. Also run by hand against the development database through the learner login: 29 of 29 events identical. |

**Delivered.**
* **Database:** `docker-compose.yml` (Postgres 16 on 127.0.0.1 only, password from `.env`); `evoloop.db` (settings,
  engine, tables, migration `0001_m2`, programmatic migration runner). Schemas `core`, `sealed` and `audit`;
  immutability and integrity triggers; roles `evoloop_learner` and `evoloop_eval` with grants (ADR-020).
* **Trajectory collector:** `evoloop.trajectory.store`: a streaming Postgres sink, two-phase finalisation with an
  exact round-trip check, artifact registration, `get`/`events`/`list` with cursor pagination; listing needs explicit
  purposes. `evoloop.trajectory.replay`: the replay comparison.
* **Registry:** `evoloop.registry.store.PostgresRegistry`: content-addressed versions, lineage, model configs,
  agents, active pointers with audited moves, rollback.
* **CLI:** `run-task --db`, `replay`, `trajectories list|show`, `db upgrade|downgrade|current|roles`.
* **Contracts:** `Trajectory.recording_ref`; `AgentRegistry` is async.

**Access separation, checked through the real logins** on the development database: the learner is denied on
`sealed` and on reading `audit`, and reads and writes `core`; the eval role reads `sealed` and `core` and cannot read
`audit`. The tests check the same through assumed roles, for every sealed table.

**Sensitivity check.** Nine defences were removed one at a time from the migration (ADR-020 lists them); each
time a test failed. Adding a stray column to the table definitions made the schema-match test fail.

**Found while testing:** assuming a role with `SET ROLE` is undone by the next rollback, so privilege tests after
the first denied query were silently running as the owner. Fixed by using the `role` startup parameter, with a
regression test.

**Not done / known limitations:**
* The evaluation plane does not produce sealed runs yet (M6); the sealed tables are exercised by tests only.
* Benchmark, task, memory-snapshot and experiment tables are deferred (ADR-020), so `task_id`, `memory_snapshot_id`
  and `experiment_id` have no foreign keys yet. The `jobs` queue table (ADR-006) is not created yet.
* The 12 M1 pilot trajectories remain JSON files; they have no recordings, so they cannot be replayed.
* Blobs live on disk under `EVOLOOP_ARTIFACT_ROOT` (default `var/artifacts`) and only their index is in Postgres.
  Moving or deleting that directory breaks replays; there is no garbage collection.
* The HTTP retrieval API is M9; M2 provides the Python API and the CLI.
* There is still no CI.

**Risks before M3:**
* The development database and artifacts exist on this machine only, as does the sealed pilot source: back up the
  `evoloop-pg` Docker volume, `var/artifacts` and `benchmarks/sealed/` privately.
* M3 adds Qdrant: more memory on a host already running Docker Desktop, Postgres and sandboxes (R2).

---

## Milestone 3 report (2026-12-26)

**Status: all four exit criteria met; awaiting your review.** Branch `m3-memory`, not committed yet.

Verified with `python scripts/check.py`: ruff, ruff format, mypy `--strict` on 92 source files, import-linter
(5 kept, 0 broken; new: analysis and memory cannot import the runtime), schema drift, and pytest (**658 passed,
0 skipped**, including the Docker, Postgres and Qdrant-server tests).

| Exit criterion | Status | Evidence |
|---|---|---|
| Golden-trajectory tests yield expected categories from the deterministic extractors | **met** | `tests/unit/analysis/test_golden_trajectories.py`: 19 hand-built trajectories (`tests/golden.py`), one or more per signal. Each must yield *exactly* its expected set of (signal, category, attribution), with no missing and no extra findings. Together they cover all 19 signals; output is deterministic and every citation names a real event. |
| Environmental faults are not attributed to the model | **met** | Same file: in every golden with an environment signal (sandbox failure, provider failure, flaky tests, environment outcome), every non-success experience is `environment`, including model-looking findings in the same run. `attribution_for` returns `environment` for environment signals under any gate. `tests/integration/test_memory_store.py`: environment experiences are stored but never clustered into lessons. The LLM classifier cannot override the gate (`test_classifier.py`). |
| Every consolidated item has provenance back to trajectories | **met** | The database refuses a memory item without provenance (deferred constraint trigger) and provenance to a missing source or a pilot trajectory. `test_patterns_across_tasks_become_knowledge_traceable_to_trajectories`: analyze three train runs, cluster, detect patterns, consolidate. Each semantic item traces to all three trajectories, and each episodic item to its trajectory and experiences. An item backed only by a cluster also traces through. Re-consolidation reinforces instead of duplicating. |
| Retrieval logging works | **met** | `test_versions_snapshots_and_logged_retrieval`: every retrieval (live, snapshot-pinned, filtered) writes `core.retrieval_logs` with ranked item versions and scores in [0, 1], in order. A log naming an unknown item is refused. `test_memory_cli.py`: same through `evoloop memory search` against the Qdrant server. |

**Delivered.**
* **Analyzer** (`evoloop.analysis`): 19 deterministic extractors, the conservative attribution gate, an optional LLM
  classifier with validated citations and capped confidence, `Analyzer.report`. It refuses pilot, sealed and
  unfinished runs.
* **Experience store** (`analysis/store.py`): record (once per trajectory), find, eval-only status changes,
  incremental leader clustering, patterns (≥ 3 members, ≥ 2 tasks), failure statistics.
* **Memory** (`evoloop.memory`): one versioned table for the four memory types, exact and near dedup, supersede,
  retire (expire or deprecate), snapshots, `SnapshotMemoryView` for the runtime, logged retrieval with label filters,
  trace to trajectories, reindex. Also `HashingEmbedder` and a `QdrantIndex` with one collection per type and
  embedder.
* **Consolidation**: episodic items from analyzed runs; semantic knowledge from patterns.
* **Database**: migration `0002_m3` with 8 tables, guards and grants (ADR-022). The development database is migrated.
* **Infrastructure**: Qdrant 1.21.0 in docker-compose (loopback only, API key from `.env`, 1 GB limit).
* **CLI**: `analyze`, `experiences stats`, `memory consolidate|search|snapshot|trace|reindex`.

**Sensitivity check.** Fifteen defences were removed one at a time (ADR-022 lists them). The first run missed four;
each miss became a stronger test (snapshot ranking that passed by luck, a pattern threshold every fixture exceeded,
cluster tracing masked by direct links, a redundant attribution branch). After that, all fifteen were caught.

**Found while testing:**
* Near-duplicate dedup merged episodic items of *different* trajectories, because their summaries were nearly equal.
  Now only knowledge is near-deduplicated.
* Clustering ignored inefficiencies such as policy violations; now it covers every model-attributed non-success.
* The provenance guard accepted pilot trajectories as sources; the migration now refuses them.

**Not done / known limitations:**
* The embedder is lexical (ADR-022): paraphrases without shared words are missed. Thresholds (0.8 cluster, 0.95
  near-dup) are tuned to it and are design parameters, not measured optima.
* The development database holds only pilot runs, which are correctly refused, so no real experiences or memory exist
  yet. Train-split runs start in M4.
* The runtime does not retrieve memory yet: B1/B2 wire `SnapshotMemoryView` into the agent loop in M4. Procedural
  and improvement items are supported by the store, but nothing produces them until M4/M5.
* The LLM classifier has been tested with the fake provider only; no real-model analysis has been paid for.
* Graded results come from the caller: the CLI analyzes without grades (`graded=None`), so the two grade-dependent
  signals (`graded_failure_visible_pass`, `graded_success`) fire only where a train-split grade is passed in.
* There is no BM25 hybrid retrieval and no HTTP API (M9). Index writes after a commit can be lost in a crash;
  `memory reindex` repairs them.

**Risks before M4:**
* Back up the `evoloop-qdrant` volume too. It can be rebuilt from Postgres with `memory reindex`, but Postgres
  (`evoloop-pg`), `var/artifacts` and `benchmarks/sealed/` cannot be rebuilt.
* M4 runs real B0–B2 pilot arms: ₹100 (about $0.90 total) limits how many runs fit (R1).
* Lessons are only as good as the extractors' coverage. Model failures that no signal covers stay invisible unless
  the paid LLM classifier is enabled.

## Milestone 4 report (2026-12-27)

**Status: approved and merged** (0b27eca, merged to `main` as 3372502).

Verified with `python scripts/check.py`: ruff, ruff format, mypy `--strict` on 99 source files, import-linter
(6 kept, 0 broken; new: the evaluation plane cannot import the learning plane or the experiment runner), schema drift,
and pytest (**706 passed, 0 skipped**, including the Docker, Postgres and Qdrant-server tests).

| Exit criterion | Status | Evidence |
|---|---|---|
| B0, B1 and B2 run on a pilot split under fairness checks | **met** | Real pilot, below. `tests/integration/test_baselines.py`: all three configs run end to end with fake models and sandboxes; unfair or mismatched configs are refused before any run or spend; the ledger stops a run that would exceed the budget; grading faults never count as failures. `tests/unit/experiments/test_baselines_unit.py`: the pilot configs resolve and are fair, the split is repository-disjoint, overlays change v0 only where the flags say. |
| A skill goes proposed → trial → validated or rejected with recorded evidence | **met** | Real pilot: one skill proposed by gpt-6-luna, tried on 2 pairs, **rejected** (never invoked), trial and 4 trial runs stored. Fake-model test: a skill is **validated** (paired difference +1.0, 2 invocations, no regressions) and changes B2's checkpoint-1 result. `tests/integration/test_skill_store.py`: both verdicts, and every database shortcut refused. |

**Real pilot run** (`evoloop experiment run`, results in `var/experiments/20261227T023447Z/results.json`).
gpt-6-luna for the coder and the skill extractor; split `m4-pilot`: train = ledger + minicron (6 tasks), 2 reserved
trial tasks, test = kvstore (4 tasks); one generation, test checkpoints 0 and 1; seed 1. Code at f1df485 plus the
uncommitted M4 work (the results file records `dirty: true`).

| Config | Runs | Test pass, checkpoint 0 | Test pass, checkpoint 1 | Train passed | Memory | Skills | Cost |
|---|---|---|---|---|---|---|---|
| B0 | 8 | 4/4 | 4/4 | (no training) | — | — | $0.0143 |
| B1 | 14 | 4/4 | 4/4 | 4/6 | 6 episodic | — | $0.0248 |
| B2 | 18 | 4/4 | 4/4 | 4/6 | 6 episodic, 2 semantic | 1 rejected | $0.0341 |

Total: 40 runs, **$0.074**; $0.805 of the $0.90 budget remains. No environment errors and no ungraded runs. Checked
in the database afterwards: the 24 test runs are only in `sealed.trajectories`; train and trial runs are in `core`,
scoped to their experiment; all 24 test-phase retrieval logs hold a hash, and no plain log names a test task.

**What the pilot shows, and what it does not.**
* The pipeline works with a real model: runs, grading, analysis, episodic and semantic memory, skill extraction, a
  pre-registered trial and the verdict, under the budget cap.
* **No learning effect can be measured here.** B0 already passes every test task (ceiling), and one seed with four
  test tasks has no statistical power anyway. That is the purpose of M6 (paired evaluation, statistics) and M8
  (calibrated, harder benchmark), not a result.
* The proposed skill (`verify_behavior_boundaries_callers`: search, read, search, git status, run tests, git diff;
  read-only, as the contract requires) is general and sensible, but the agent **never invoked it**, so the rule
  rejected it. Both trial tasks were solved with and without it. Skill uptake is a real open question: the skill only
  appears in the system prompt, and it takes three required inputs. M5 candidates (instruction or tool-guidance
  changes) are the place to test a stronger prompt for it, under the M6 promotion gate.
* Both train failures (`ledger-allocate-remainder`, `minicron-day-or-weekday`) failed in B1 and B2 alike; they
  formed the pattern (category `incorrect_modification`) the skill was built from.

**Delivered.**
* **Skills** (ADR-023): declarative, read-only skill steps with validated inputs; runtime execution through the
  ordinary tool path (policy-checked per step); `SkillLibrary`, `TrialRule`, `TrialPair`, `SkillTrial`,
  `decide_trial`; `SkillStore` (propose, trial, record, retire, snapshot) and `SkillExtractor` (LLM proposal; the
  contract decides acceptability).
* **Database**: migration `0003_m4` (6 skill tables, lifecycle guards, experiment scopes on memory, clusters and
  skills, `overlay` origin and relation). The development database is migrated.
* **Experiments**: learning overlays of v0, `BaselineRunner` (fairness preflight, train/learn/consolidate/trial,
  sealed test checkpoints, results document), `PilotSplit`, `PilotGrader` and the sealed run store in the
  evaluation plane, `MeteredProvider` (every real call checked against and recorded in the ledger), procedural
  memory for validated skills, hashed test-phase retrieval logs.
* **Configs**: `configs/experiments/pilot/b{0,1,2}.yaml`, `benchmarks/evobench-pilot/splits/m4-pilot.yaml`, the
  gpt-6-luna skill-extractor model config.
* **CLI**: `evoloop experiment run` (with `--dry-run`: checks everything and prints run count and worst-case cost).

**Sensitivity check.** Removing any one of 23 defences made a test fail (ADR-023 lists them). The first pass missed
four (dropping fault pairs, born-proposed, the version chain, skill-in-trial); each got a test, and all were then
caught.

**Not done / known limitations:**
* One seed, one generation, a test split at ceiling: the pilot demonstrates mechanics, not effects.
* Test-phase retrieval logs still record which items a test query returned (not the query): weak residual leakage
  (ADR-023).
* The analyzer ran without the LLM classifier (deterministic only); analyzer, improver and meta-worker workloads are
  bound to fake configs that are never called in M4.
* The pilot grader is still the M1 pilot grader; the full grader is M6.
* No HTTP API or dashboard (M9).

**Risks before M5:**
* Budget: $0.805 left. M5 is mostly offline (patch validation, archive), but M6 needs paired evaluations, and M8
  needs far more than this budget (R1).
* The pilot benchmark is too easy for gpt-6-luna to show improvement; M8 calibration must add harder tasks, or
  comparisons will stay at ceiling.
* Skills that are never invoked cannot help; if uptake stays at zero, the skill channel of B2 is inert by
  construction, and that would itself be a reportable null result.

## Milestone 5 report (2026-12-27)

**Status: approved and merged** (b0fc4df, merged to `main` as 72a62c8).

Verified with `python scripts/check.py`: ruff, ruff format, mypy `--strict` on 105 source files, import-linter
(6 kept, 0 broken), schema drift, and pytest (**720 passed, 0 skipped**, including the Docker, Postgres and
Qdrant-server tests). The development database is migrated to `0004_m5`.

| Exit criterion | Status | Evidence |
|---|---|---|
| Invalid or forbidden-path patches are rejected | **met** | `tests/integration/test_candidate_archive.py`: five bad patches (another arm's path, a limit outside the arm, a no-op, a contract violation, a missing path) are archived as `invalid` with the reason, no child and no commit; the forbidden one is still classified high. The database refuses a valid-looking row with a forbidden path, empty ops, a payload that disagrees with its columns, or a child without a store commit. |
| High-risk patches go to approval | **met** | Same file: a `/tools/enabled` patch starts `awaiting_approval`/`pending`; the learner and the evaluation plane cannot decide (refused by grants, and by the trigger even with a widened grant); the evaluation plane cannot screen it while pending; the operator approves or denies with a note, and both decisions are audited with the actor and note. Understating risk (low or medium) is refused. |
| Lineage is queryable | **met** | Same file and `tests/integration/test_evolution_cli.py`: ancestors at depth 1 and 2 and descendants, each edge naming its candidate; the harness-store history of a grandchild lists all three versions; `evoloop lineage` prints the same. |

**Delivered.**
* **Contracts**: `Candidate` gains `invalid_reason`, `git_commit` and a consistency validator (invalid ⇔ reason, no
  child; high ⇔ approval needed; pending ⇔ awaiting approval); `PatchOp` values are capped at 16,000 characters.
* **Evolution** (ADR-024): `CandidateGenerator` (improver workload, one `propose_patch` call per proposal, sees only
  the arm's editable paths), `CandidateArchive` (classify, apply or mark invalid, commit, register, lineage edge, in
  one transaction), `ApprovalQueue` (operator decisions with notes), `HarnessStore` (bare git repository, plumbing,
  deterministic commits, one branch per candidate, tamper detection), parent selection (`best`, `tournament`,
  `archive`).
* **Registry**: `lineage(hash, ancestors | descendants)`.
* **Database**: migration `0004_m5` (`core.candidates` with guard, audit and truncate triggers; the lineage edge must
  match its candidate; learner insert-only, evaluation plane status-only).
* **CLI**: `evoloop candidates propose | list | show | approve | deny` and `evoloop lineage`. Real providers go
  through `MeteredProvider`; `approve`/`deny` require `--note` and the operator login.
* **Config**: `configs/models/openai-gpt-6-luna-improver.yaml` (not called yet).

**Sensitivity check.** Removing any one of 25 defences made a test fail (ADR-024 lists them). The first pass missed
nine: the approval-note-at-insert, non-empty ops and invalid-never-approved checks, both role checks (masked by
grants), the approval transition rule, the risk-floor mapping, the proposal-parent check and the hash ordering in
parent selection. Each got a test, and all were then caught.

**Not done / known limitations:**
* No real-provider candidate generation has been run: every test uses scripted fake improver replies. A run costs a
  few cents and needs your go-ahead.
* Candidates are archived but not evaluated: screening, confirmation, promotion and `improvement_episodes` are M6.
* Risk classification is per path, not semantic: a low-risk instruction edit can still say something harmful. The M6
  promotion gate is the control for that.
* Only one candidate branch per candidate; no garbage collection of the harness store (it only grows).

**Risks before M6:**
* Budget: $0.805 left. Paired screening and confirmation on a real model will use most of it even on the pilot
  benchmark (R1).
* The pilot test split is at ceiling for gpt-6-luna (M4), so M6 promotion decisions on it will mostly be "no
  difference"; that tests the gate's mechanics, not its power.

## Milestone 6 report (2026-12-27)

**Status: all five exit criteria met; approved and merged 2026-12-30.**

Verified with every gate of `scripts/check.py`, run as four parallel shards rather than through the script: 744 tests
passed (all that pytest collects; none failed or skipped), and ruff, mypy --strict, import-linter and schema drift are
clean. The run before it, through the script, had 2 failures out of 741; both are explained below.

| Exit criterion | Status | Evidence |
|---|---|---|
| Leakage tests pass (learner role is denied on sealed) | **met** | `tests/integration/test_db_roles.py`: the learner can neither read, insert nor delete on any of the 8 sealed tables (trajectories and the 4 new evaluation tables). `test_evaluation.py`: the learner cannot read the evaluation records, write promotion records, or move or delete a pointer (grants, and the trigger even with a widened grant). |
| Benchmark-tampering test aborts | **met** | `test_evaluation.py`: one edited hidden-test file in a real sealed bundle makes the evaluation raise `SealedIntegrityError` before any model call, run or row (no sealed rows, no frozen rule, the candidate still `proposed`). |
| A regression candidate is rejected and preserved | **met** | Three scripted candidates: an outright regression (rejected at the screen), a net gain that breaks a task the parent solves (rejected at confirm on regression rate, 1/3 > 10%), and an unsafe one (a forbidden command: rejected at the screen on safety). Each keeps its child version, runs, task evaluations, comparisons and a `reject` record; the pointer never moves. |
| An improving scripted candidate is promoted and traceable | **met** | Screen (4 tasks) and confirm (6 tasks × 2 repeats): parent 0.5, child 1.0, lower bound > 0, no regressions, promoted. The pointer leads to the `promote` record, its two comparisons, four benchmark runs, 32 task evaluations and 32 sealed `selection_eval` trajectories, paired by task, repeat and seed and interleaved; lineage names the candidate; the audit log shows each step and its actor. |
| Rollback restores the pointer | **met** | Same test and `test_promotion_cli.py`: `evoloop rollback` (operator login) moves the pointer back to the parent with a `rollback` record and a reason; versions and evidence are untouched; a rollback to a non-ancestor, and any pointer move without a record, is refused. |

**Delivered** (ADR-025).
* **Grader**: `grade_patch(scan=True)` and `SealedGrader` add ruff and bandit on the changed Python files, in a new
  grader image (`sandbox/images/grader`, the agent image plus pinned bandit 1.8.3). `TaskEvaluation` evidence is
  stored as a sealed artifact; `SecurityFindings.bandit_ran` distinguishes "not scanned" from "no findings".
* **Statistics and gate**: per-task paired outcomes, seeded paired bootstrap, regression rate, fault pairs dropped;
  methodology §5.4 as a pure function; the rule frozen per experiment.
* **Evaluation engine**: `PairedEvaluator.evaluate` (integrity first, preconditions, worst-case budget per stage,
  interleaved paired runs in the sealed schema, grading, comparison, promote or reject).
* **Registry**: pointer moves only through `initialize`, the gate, and `rollback(reason, to=ancestor)`, each with
  a `Promotion` record; `promotions()` history.
* **Database**: migration `0005_m6` (4 sealed evaluation tables, `core.promotions`, guards that recompute the
  evaluator's numbers and decisions, the pointer guard, candidate-evidence checks; the learner lost write access to
  pointers).
* **CLI**: `evoloop pointer`, `evoloop promotions`, `evoloop rollback`.

**Sensitivity check.** Each of 34 database guards, 20 Python defences and 5 grader-step defences was disabled in turn,
and each makes a test fail. The first pass missed five: the check that a promotion cites its own candidate's
comparisons, not counting the parent's safety violations, an environment fault that comes with a report, the salted
screening subset, and the bootstrap quantile. Each got a test and was then caught.

**Problems found by the full check.**
* The grader ignored failures of its own commands. Grading tests failed intermittently (one in the full run, a
  different one in a rerun). `docker exec` can fail transiently, and then exits 1 like pytest with failing tests, so a
  grade could wrongly report "no test report". Worse, a failed or cut-off list of changed files would have left
  tampered test files in place. Both weaknesses date from M1. Now every step is retried; a step that keeps failing in a
  healthy sandbox fails the patch, and an unhealthy sandbox is an environment fault. Injected faults reproduce the
  symptom; the original failures did not recur in 36 grades under load, so that they had this cause is inferred, not
  observed.
* An M5 archive test expected M5's lifecycle guard to answer first, but M6's evidence trigger now does. The test checks
  that trigger, then disables it in its own database to keep covering the M5 guard.

**Not done / known limitations:**
* No real-provider evaluation has been run: every M6 test uses the scripted coder and grader, plus the real grader
  image on the synthetic sealed bundle. A real paired evaluation on the pilot is cheap in runs but would need a
  selection split, which the pilot does not have (ADR-023); it needs your go-ahead and a split decision.
* `verified_rewards` and `improvement_episodes` are M7 (REPO consumes the comparisons there).
* The bootstrap lower bound is not recomputed by the database; mypy is not run by the grader (untyped repositories).
* Code under test still runs inside the pytest process, as in M1.

**Risks before M7:**
* Budget: $0.805 left. A real screen on 20 tasks is 40 runs (about $0.07 at M4 prices); a confirm on 80 tasks with
  2 repeats is 320 runs, which the budget can afford only on a small selection split.
* The pilot split is at ceiling for gpt-6-luna, so real comparisons would mostly be "no difference" (M4).
* M7's bandit will see few rewards per run (R5); the gate's strictness directly limits how many it gets.

## Milestone 7 report (2026-12-30)

**Status: all three exit criteria met; approved and merged 2026-12-30.**

Verified with every gate of `scripts/check.py`, run as parallel shards: 795 tests
passed (all that pytest collects; none failed or skipped), and ruff, mypy --strict, import-linter and schema drift are
clean.

| Exit criterion | Status | Evidence |
|---|---|---|
| On a synthetic environment with a known best arm per context, LinTS regret is below uniform | **met** | `tests/unit/meta/test_bandit.py`: 300 rounds, 6 seeds, exact (not estimated) regret. LinTS is below uniform on every seed with the example config, and below half of it with a prior variance that matches the reward scale. **See the finding below: this does not hold at the planned run length.** |
| Rewards are constructible only from comparisons | **met** | `tests/integration/test_repo.py`: the evaluation plane issues them from sealed comparisons and the database recomputes them. Forged values, components, costs or comparison lists, a partial list, a changed definition, and any reward written by the learner are refused. No comparison, no reward. |
| Policy rollback restores state bit-exactly | **met** | Same file: after a rollback the state bytes and hash equal the checkpoint's, and the policy makes the same choice with the same scores and propensities. Re-applying the reward gives the earlier version's exact hash. |

**Main finding: with the example settings, the bandit does not beat uniform in a run of the planned length.** Regret
relative to uniform (1.00 = no better than choosing at random), and the runs in which it was lower, over 60 simulated
runs:

| Selector | 12 rounds | 30 rounds | 100 rounds |
|---|---|---|---|
| LinTS, prior variance 1.0 (example B4 config) | 0.99 (22/60) | 1.00 (30/60) | 0.95 (47/60) |
| LinTS, prior variance 0.1 | 0.98 (24/60) | 0.97 (36/60) | 0.79 (60/60) |
| LinTS, prior variance 0.01 | 0.96 (28/60) | 0.83 (50/60) | 0.45 (60/60) |
| LinUCB, alpha 1.0 | 1.00 (22/60) | 0.95 (43/60) | 0.71 (60/60) |
| LinUCB, alpha 0.5 | 1.01 (18/60) | 0.89 (52/60) | 0.44 (60/60) |
| Non-contextual TS | 0.99 (23/60) | 1.00 (25/60) | 0.99 (31/60) |

The example schedule has 12 generations, so at most 12 rewards. The environment is also kind: the best arm is worth 0.4
more reward than the others, with noise of 0.1. Real differences will probably be smaller. No setting helps at 12
rounds; a smaller prior variance helps from about 30. This is risk R5, now measured: as configured, H3 (the
meta-policy learns) would probably come out as "no effect" whether or not the idea works.

**Delivered** (ADR-026).
* **Bandit core** (`meta/bandit.py`, `meta/features.py`): LinTS, LinUCB, non-contextual TS, fixed arm and the uniform
  control (B3), with logged propensities.
* **Policy store** (`meta/policy.py`): versions, checkpoints, choices, updates, rollback, and replay of the chain.
* **Learning context** (`meta/history.py`): from the train batch's experiences, clusters and knowledge, and from past
  verified rewards.
* **Rewards** (`evaluation/reward_store.py`) and measured generation cost on candidates.
* **Database**: migration `0006_m7` (three tables, the episode view, guards on policies, choices, candidates and
  rewards).
* **CLI**: `evoloop policy show | history | episodes | verify | rollback`, and `candidates propose --choice`.

**Sensitivity check.** Each of 26 database guards and 21 Python defences was disabled in turn, and each makes a test
fail. One was missed at first: that environment faults do not count towards the dominant failure category. It got a
test, as did the similar rule for refuted diagnoses.

**Not done / known limitations:**
* No command runs whole generations. The integration test drives one cycle step by step; the loop is the M8 experiment
  manager's job.
* No real-provider cycle has been run: everything uses scripted candidates and graders. $0.805 is left.
* A choice whose candidates were all invalid teaches the policy nothing directly, only through the risk feature.
* Candidates are evaluated one after another against the active version. After a promotion the remaining siblings are
  dropped, so the reward's "max over candidates" may cover fewer candidates than were generated.
* A candidate left in `screening` or `confirming` by a crash blocks its choice's reward: M6 evaluations do not resume.
* The learner reports its own generation cost (ADR-026).

**Risks before M8:**
* **Run length and exploration (R5).** Before the experiments are pre-registered, choose a smaller prior variance (about
  0.01) and at least 30, better 100, rewards per run, or fewer arms. The choice must be made now, on simulations, not
  after seeing results.
* **Budget.** The remaining $0.805 cannot fund M8 (about $15 to $40 estimated earlier), and longer runs cost more.
* The pilot benchmark has no selection split and is at ceiling for the current model, so it cannot show learning.

## Milestone 8, offline part (2026-12-30)

**Status: the machinery is built and tested on scripted agents (approved and merged 2026-12-30); Milestone 8 itself is not complete.** None of its exit
criteria is met yet, because each needs real runs. No real model was called and nothing was spent.

Verified with every gate of `scripts/check.py`, run as parallel shards: 870 tests passed (all that
pytest collects; none failed or skipped), and ruff, mypy --strict, import-linter and schema drift are clean.

| Exit criterion of M8 | Status |
|---|---|
| EvoBench v1 frozen and calibrated | **started**: a first batch of 20 harder tasks is written and validated (`benchmarks/evobench-hard/`). One real run per task solved 8 of 20, inside the 30 to 60% target but only a rough estimate. A second batch of 20, meant to be somewhat easier, is written and validated too (`benchmarks/evobench-medium/`); one real run per task solved 12 of 20, at the upper edge of the target. That makes 40; the target is about 400 tasks |
| Pre-registration committed before runs | the study plan and its checks exist; no plan has been written |
| B0 to B4 and ablations run, all runs exported with manifests | works on scripted agents; no real run |
| Every number regenerated from exports | works on scripted agents (`evoloop experiment report`) |

**Delivered** (ADR-027).
* **Experiment manager** (`experiments/manager.py`): whole generations for B0 to B4 on one path, with fairness checks,
  budgets from the spend ledger, and test checkpoints.
* **Resume** (`experiments/journal.py`, `runtime/outage.py`): a crash, an outage, a spent budget or a candidate waiting
  for approval stops a run; the same command continues it. Tested with a crash after every single step, and in every
  29th model call: the result is the same as without interruptions.
* **Exports, statistics and report** (`experiments/export.py`, `metrics/inference.py`, `experiments/analysis.py`).
* **Database**: migration `0007_m8` (three sealed tables with guards; skill snapshots may move the active pointer).
* **CLI**: `evoloop experiment plan | run | export | report`. `run --dry-run` gives the worst-case cost.
* **Design simulations**: `scripts/simulate_study.py` (about a minute, free).

**Found and fixed on the way.** A policy's choices were not reproducible after its first reward (the random seed
depended on random ids, from M7). A run cut off by an outage could be recorded as a missing result.

**Findings from the simulations.** They describe the design under stated assumptions, not any agent.

1. *The planned test would have produced false positives.* If learning runs differ by luck, the permutation test over
   tasks calls equal arms different in 10 to 35% of studies. A result now also needs a test over runs, which keeps it
   at 5% or below.
2. *Three seeds are too few.* For a true gain of 10 points, runs that vary by 3 points, and one primary contrast:

| Design | Finds the gain |
|---|---|
| 3 seeds, 170 test tasks | 34% |
| 5 seeds, 170 test tasks | 76% |
| 8 seeds, 100 test tasks | 91% |

3. *The promotion rule is too strict.* On 80 selection tasks with 2 repeats, share of candidates promoted by true gain:

| Regression limit | no gain | +5 points | +10 points | +20 points |
|---|---|---|---|---|
| 10% (example configs) | 1% | 6% | 18% | 72% |
| 20% | 15% | 47% | 79% | 100% |

   Tasks that pass only sometimes look like regressions. The looser limit also lets through more candidates that change
   nothing.
4. *The bandit needs many rewards.* Regret relative to uniform choice (1.00 = no better), 5 arms, after 12 / 30 / 100
   rewards:

| Prior variance | best arm +0.4 | best arm +0.1 |
|---|---|---|
| 1.0 (example configs) | 1.01 / 0.96 / 0.90 | 1.00 / 0.97 / 0.96 |
| 0.01 | 0.98 / 0.78 / 0.37 | 1.02 / 0.94 / 0.79 |
| 0.001 | 0.88 / 0.74 / 0.38 | 1.02 / 0.90 / 0.68 |

**Cost of a real study.** At $0.0018 per run (measured on easy pilot tasks) to $0.0054 (a guess for harder ones), and 0.6
minutes per run, one at a time. Improver and extractor calls are small and left out.

| Design | Agent runs | Cost | Hours |
|---|---|---|---|
| B0 to B4, 5 seeds, 30 generations | 90,050 | $162 to $486 | 900 |
| B0 to B4, 5 seeds, 12 generations | 31,940 | $57 to $172 | 319 |
| B0 and B2, 8 seeds, 8 generations | 3,872 | $7 to $21 | 39 |
| B0 and B2, 5 seeds, 6 generations | 2,190 | $4 to $12 | 22 |

**Sensitivity check.** Each of 75 defences was disabled in turn, and each makes a test fail. Six were missed at first
(one in the retrieval log, five in the database); their tests were made specific.

**Not done / known limitations:**
* EvoBench v1 has a first batch of 20 tasks (`benchmarks/evobench-hard/`, with a selection split). gpt-6-luna solved 8 of 20 in
  one run each, for $0.0046 per run. A fifth of its steps were lost to edits without the required rationale. The initial
  agent now states that rule more clearly (ADR-030), which did not fix it: a repeated check solved 6 of 20, and a third of
  the edits were still refused. With the rationale first and strict tool schemas (ADR-031), none of 153 edits
  was refused in a third check, which solved 6 of 20 again: 30%, the lower edge of the 30 to 60% target. The pilot benchmark is at ceiling and has no selection split, so it can measure nothing.
* A second batch of 20 tasks (`benchmarks/evobench-medium/`, 2027-01-01) covers five new repositories, with the same kind of
  split. It is meant to be somewhat easier. All tasks are validated in the sandbox. One real run per
  task solved 12 of 20 (95% interval 39 to 78%) for $0.045. Two of the eight failures rest on a point the documents leave
  unclear; the benchmark's README lists them. They should be made clear before a version is frozen.
* Fixed after the M8 offline part (ADR-028): a benchmark's identity now also covers the task statements and the sealed
  bundles. The pilot keeps its old hash and can only be used for pilots.
* Ablation A3 cannot run, and off-policy estimates for H3 are not computed (ADR-027).
* Arms run one after another unless started side by side, so a model that changes in between would favour one arm.
* The example configs still have the old settings; nothing was changed before a decision.

**Risks:** the budget ($0.537 left after the difficulty checks) covers only calibration of some tasks; a full test of REPO costs hundreds of dollars
and weeks of machine time; and with four primary contrasts the chance of finding a real gain is lower than above.

## Milestone 9 report (2026-12-30)

**Status: built and tested; the exit criterion is met only in part.** It asks that all views render real data from M8
runs. Milestone 8 has not run a real study, so there are none. The views were checked on three databases instead: a
finished study by scripted agents (every view filled), an empty one, and the development database with the M4 pilot
(real runs, no study). The approval queue works end to end.

Verified: 929 Python tests passed (all that pytest collects; none failed or skipped); ruff, mypy --strict, 8 import
contracts and schema drift are clean. Dashboard: 12 unit tests and 44 browser tests passed; types, lint and build are
clean (`scripts/check_dashboard.py`).

**Delivered** (ADR-029).
* **API** (`evoloop api serve`): benchmarks, runs with events and files, experiences, memory, skills, versions, lineage,
  candidates, policies, experiments, study reports, metrics and two live streams. One write: an approval decision.
* **Blinding**: test results stay withheld until every planned run of a study is complete.
* **Dashboard** (`dashboard/`): evolution, lineage, experience, memory with a knowledge graph, learning lab, experiments,
  execution debugger, approvals. Light and dark, usable at phone width, with commands instead of numbers when empty.
* **Browser tests**: every page in three layouts (errors, overflow, WCAG A and AA rules that axe can check), sign-in,
  refused writes, empty states, study numbers equal to the report's, and an approval and a denial after which the real
  experiment manager continues.

**Found and fixed on the way.** Seven open tabs would have blocked the dashboard (one live connection each; a browser
allows six). Training runs were shown as ungraded, although the journal has their verdict. The run view claimed "no
events" while it was still loading. One browser test covered 12 pages under a single time limit and ran out of time
once; each page now has its own test.

**Sensitivity check.** Each of 16 defences (10 in the API, 6 in the dashboard) was disabled in turn, and each makes a
test fail.

**Not done / known limitations:**
* No view has shown a real study, because none exists.
* After a decision someone has to run the experiment's command again; the dashboard starts nothing.
* An abandoned study stays withheld in the dashboard for good.
* There is one shared token and no user accounts; the audit log names the database login.
* The dashboard checks are a separate command, not part of `scripts/check.py`.

**Risks:** R14 (seeing results early) and R15 (the API can hold the owner login) are new in risks.md.

## Milestone 10, free part (2026-12-30)

**Status: the reproducibility package is built and tested. The technical report is not started**, because there is no real
study to report. So the exit criterion is met only for scripted data: a clean machine reproduced the tables of the
scripted B0 to B4 study from its exports. The M4 pilot cannot be packaged: it ran before the export format existed.

Verified: 985 Python tests passed (one failed in the full run, over an error message that had become less clear; it was fixed
and its test group run again); ruff, mypy --strict, 8 import contracts and schema drift are clean.

**Delivered** (ADR-032).
* `evoloop experiment package` and `evoloop experiment verify`.
* An audit that recomputes each bundle from its raw records.
* Report sections "Null and negative results" and "Deviations from the plan", filled from the records.
* `scripts/check_clean_machine.py`: follows a package's own `REPRODUCE.md`, word for word, in a new Linux container that has
  only uv. The package was built on Windows, and the report recomputed on Linux was identical.

**Sensitivity check.** 24 kinds of forged or hidden records, each with correct new checksums, are all found. One was missed
at first: a removed rejection record, which is how failed attempts would be hidden. Six kinds of changed packages are
refused. Experiments that were interrupted at every step, had outages, denied changes, grading faults or a spent budget
pass the audit without a false alarm.

**Not done / known limitations:**
* The technical report, and a package of real results. Both need the real study (M8).
* The skill trials' decisions are not recomputed; their runs, costs and events are.
* The clean-machine check needs Docker and the network, so it is a separate command, not part of `scripts/check.py`.
* The dashboard does not show the two new report sections yet.
