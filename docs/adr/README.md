# Architecture Decision Records

Status values: Proposed → Accepted / Rejected / Superseded.

* ADR-001 to ADR-010: **Accepted** (approved 2026-12-26, together with the plan and its spec deviations).
* ADR-011 to ADR-013: **Accepted** (made during M0 implementation, 2026-12-26; listed in the M0 report for review).
* ADR-014 to ADR-017: **Accepted** (made during M1 implementation, 2026-12-26; listed in the M1 report for review).
* ADR-018: **Accepted** (EvoBench pilot, 2026-12-26; listed in the M1 report for review).
* ADR-019: **Accepted** (real-provider pilot, 2026-12-26; listed in the M1 report for review).
* ADR-020, ADR-021: **Accepted** (M2 persistence, 2026-12-26; approved with the M2 merge).
* ADR-022: **Accepted** (M3 analysis and memory, 2026-12-26; approved with the M3 merge). Amends ADR-007.
* ADR-023: **Accepted** (M4 baselines and skills, 2026-12-26; approved with the M4 merge).
* ADR-024: **Accepted** (M5 candidates and archive, 2026-12-27; approved with the M5 merge).
* ADR-025: **Accepted** (M6 evaluation and promotion, 2026-12-27; approved with the M6 merge).
* ADR-026: **Accepted** (M7 REPO meta-learner, 2026-12-30; approved with the M7 merge).
* ADR-027: **Accepted** (M8 experiment manager and analysis, 2026-12-30; approved with the merge).
* ADR-028: **Accepted** (benchmark identity, 2026-12-30; approved with the merge). Amends ADR-018.
* ADR-029: **Accepted** (M9 API and dashboard, 2026-12-30; approved with the merge).
* ADR-030: **Accepted** (clearer rationale rule in the initial agent, 2026-12-30; decided by the user).
* ADR-031: **Accepted** (rationale first, strict tool schemas, 2026-12-30; decided by the user).
* ADR-032: **Accepted** (M10 reproducibility package and audit, 2026-12-30; approved with the merge).

---

## ADR-001 Harness-as-data
**Context.** The spec requires identical execution conditions across experiments, and it forbids unrestricted
self-modification of the runtime.
**Decision.** An AgentVersion is an immutable `HarnessBundle` (JSON, content-hashed). The runtime is fixed code that
interprets it. Evolution may change only allow-listed bundle paths. Runtime code changes are made by humans through
normal review, outside the experiment loop.
**Consequences.** Safe, diffable and reproducible. The evolvable surface is limited to what the schema exposes, which
is a deliberate scope bound. It may be expanded later through a schema version bump.

## ADR-002 Declarative skills
**Context.** Skills must be executable, but generated code must not run in the production runtime.
**Decision.** A skill is a declarative procedure: trigger, input schema, and steps that reference existing tools, with
templated arguments. `invoke_skill` expands the steps into ordinary sandboxed tool calls.
**Consequences.** No new code-execution path. Skills that need arbitrary scripts are out of scope for v1. A future
extension could allow sandbox-only script skills.

## ADR-003 Train / selection / test split
**Context.** The reward needs independent evaluation. Reporting needs data that the selection loop never touched.
**Decision.** Splits are disjoint by repository. `selection` drives promotion and reward. `test` is sealed and used
only at pre-registered checkpoints for reporting.
**Consequences.** Fewer tasks are available to each role, but there is a clean separation and the winner's curse
becomes measurable.

## ADR-004 Sealed evaluation store
**Decision.** Separate Postgres schema `sealed`, separate DB roles, hidden tests mounted only into the grader
container, and `VerifiedReward` as the only channel back to the learning plane.
**Consequences.** Two DB connections and roles. Leakage is testable.

## ADR-005 State machine over LangGraph (initially)
**Decision.** The agent loop is a small explicit state machine driven by `WorkflowConfig`. A LangGraph adapter will be
added only if evolved workflows need graph topologies.
**Consequences.** Fewer dependencies and deterministic control flow. This deviates from "LangGraph where useful", which
is re-evaluated at M5.

## ADR-006 No Redis in v1
**Decision.** asyncio plus a Postgres job table (`SELECT … FOR UPDATE SKIP LOCKED`).
**Consequences.** One less service on an 11.7 GB machine. Revisit if workers span hosts.

## ADR-007 Local pinned embeddings
**Decision.** fastembed with `bge-small-en-v1.5` (ONNX, CPU). The model hash is recorded in the env manifest.
**Consequences.** Deterministic and free. Retrieval quality may be below hosted embeddings, which is acceptable because
the same embeddings are used for all configs.
**Amended by ADR-022 (proposed):** the M3 default is a deterministic hashing embedder; fastembed stays the planned
upgrade behind the same `Embedder` protocol.

## ADR-008 Git-backed harness store
**Decision.** `var/harness-store` is a git repo with one branch per candidate. Commit SHAs are stored alongside content
hashes. Task repos are materialised from pinned commits.
**Consequences.** Satisfies the requirement for Git-based candidate branches. The content hash, not the SHA, is the
identity.

## ADR-009 OpenTelemetry first, Langfuse optional
**Decision.** structlog plus the OTel SDK. A Langfuse exporter is enabled by config.
**Consequences.** Experiments never depend on an observability backend being up.

## ADR-010 Python pin
**Decision.** Python 3.12 or 3.13 managed by uv (the host has 3.14 as its system interpreter).
**Consequences.** Avoids wheel gaps. `.python-version` is committed.

---

## ADR-011 Model routing and execution limits are not harness fields
**Context.** The draft data model put `routing` and `limits` inside `HarnessBundle` as HIGH-risk fields. But both are
fairness-frozen experiment conditions: if a candidate could change them, B3/B4 could "improve" by buying a bigger
model or a larger budget.
**Decision.** `HarnessBundle` has no routing or limits fields. They live only in `ExperimentConfig.models` and
`ExperimentConfig.limits`, which the fairness checker compares across configs. No strategy arm can address
`/routing` or `/limits`; such a patch is rejected (M0-T5) and classified HIGH (M0-T6).
**Consequences.** An agent version's identity no longer depends on which model it runs on. Each trajectory records
the model config hashes it actually used, so provenance is kept.

## ADR-012 Run termination is separate from grading
**Context.** The runtime cannot know whether a task succeeded, because hidden tests run only in the grader.
**Decision.** `RunOutcome` records how a run *ended* (`finished`, `agent_error`, `env_error`, `budget_exceeded`,
`safety_stop`). Pass/fail exists only in `TaskEvaluation.passed`, and a validator enforces the methodology's success
definition: finished, all hidden tests passed, no regression-test failures, no security violation.
**Consequences.** The agent's own claims cannot be read as success anywhere in the data model.

## ADR-013 Strategy arms own disjoint-by-intent path allow-lists
**Decision.** Each REPO arm may only patch its allow-listed JSON-pointer prefixes (`evolution/patching.py`,
`ALLOWED_PATHS`). Prefix matching is segment-wise. System instructions (an approved target in spec section 9) belong
to the `planning_policy` arm at MEDIUM risk, and lessons belong to `semantic_consolidation`.
**Consequences.** Arms are distinguishable interventions, which the bandit needs so that rewards can be attributed.
Changing an allow-list changes what an arm means, so it is versioned with the experiment's code commit.

## ADR-014 Sandbox reset is done by PID 1, triggered from outside the container
**Context.** The first implementation reaped stray processes after each command with a fresh `docker exec` running
`kill(-1)`. The fork-bomb safety test showed that this fails exactly when it matters. Once the pids limit is reached,
no new process can start, so the reaper cannot run, and the failure was silent. The container's PID 1 was
`sleep infinity`, which never reaps zombies, so killed processes leaked pids permanently.
**Decision.** PID 1 is a small Python supervisor (`SUPERVISOR` in `runtime/sandbox/docker.py`). It reaps zombies
continuously, and on `SIGUSR1` it SIGKILLs every other process until it is alone. After every command the host sends
`docker kill --signal USR1`, which starts no process in the container, and polls `docker top` until one process
remains. If that does not happen within 20 s, the sandbox is destroyed and the run ends as `env_error`.
**Consequences.** Containment holds after fork bombs, memory bombs and detached daemons, verified in
`tests/safety/test_sandbox_safety.py`. Each command costs two extra host-side `docker` calls, about 0.1 to 0.3 s on
Docker Desktop. The supervisor runs as the same unprivileged uid as agent code. That is acceptable: agent code can
kill it, which only ends its own sandbox.

## ADR-015 Agent tool protocol
**Decision.** Native function calling (OpenAI-compatible `tools`), with 11 tools (`runtime/tools.py`). Every tool
requires a `rationale` argument; it is stored as the `tool_selected` event's rationale, never private reasoning.
Provider "reasoning" fields are discarded on parse. `run_command` takes an argv list checked by `runtime/policy.py`.
`finish` is gated: with `verify_before_finish`, finishing after unverified edits is declined, and finishing after
failed tests triggers one reflection call if reflection is enabled. Repeated no-tool replies, invalid calls or policy
violations end the run as `agent_error` or `safety_stop`. `invoke_skill` exists in the schema but refuses until M4
provides a validated skill library.
**Consequences.** The agent's view of its environment is defined by the harness bundle plus these tool schemas,
which are part of the runtime code commit recorded with every experiment.

## ADR-016 Two replay modes
**Context.** Strict replay, which serves a response only for a byte-identical request, cannot reproduce a run in the
real sandbox. Tool output varies between runs (pytest prints wall-clock durations), so later request hashes differ.
**Decision.** `ReplayProvider(mode="strict")` is for deterministic inputs (unit tests, fake sandbox).
`mode="sequential"` serves the i-th recorded response to the i-th request and lists requests whose hash diverged.
Running past the end of a recording is an error in both modes.
**Consequences.** The M2 exit criterion ("a ReplayProvider re-run reproduces an identical event sequence") is met in
sequential mode, with the event *shape* compared (types, tool arguments, test counts). The M1 integration test does
exactly that against Docker. Divergence indices are recorded so they can be inspected; the first request is always
identical.

## ADR-017 Pilot runs are their own purpose
**Decision.** `RunPurpose.PILOT` tags `evoloop run-task` runs (smoke tests, the budget pilot).
**Consequences.** Pilot trajectories can never be mistaken for training data or evaluation results. Learning and
evaluation code must select purposes explicitly; M3 adds a test that pilot trajectories are ignored.

## ADR-018 Benchmarks are built from a sealed source; only specs, manifest and lock are committed
**Context.** A task's base tree is public to the agent working on it. But the tasks of one repository are made by
applying different edits to the same solved upstream code, so the base trees of sibling tasks, taken together,
reveal every task's solution. Hidden tests and reference patches must never enter the public repository (ADR-004,
and pretraining contamination if the repository is ever published).

**Decision.**
* **Sealed source.** The source (`benchmarks/sealed/<bench>/source`: solved upstream repos, per-task edits, hidden
  tests) is gitignored.
* **Build.** `evoloop bench-build` (`evaluation/sealed/authoring.py`) builds deterministically:
  * committed public files: `tasks.yaml`, `manifest.yaml`, and `sealed.lock.json` (sha256 of each sealed bundle);
  * gitignored base trees under `repos/<repo>/<task>/`, pinned by tree digest in `tasks.yaml`;
  * sealed bundles: hidden tests, a git-format reference patch, and the test ids the hidden and regression suites
    must execute (collected at build time on the author's code).
* **Pilot grader** (`evaluation/sealed/grading.py`):
  1. It refuses a bundle whose hash differs from the lock.
  2. It applies the patch in a fresh sandbox.
  3. It reverts agent changes to `tests/`, any `conftest.py`, pytest/mypy/ruff/setuptools configuration,
     `sitecustomize.py` and the hidden-test directory.
  4. It runs the hidden and regression suites in separate pytest processes, with `python -P`, `--noconftest`, no
     plugin autoload, and a grader-owned ini.
  5. It reads results only from a JUnit report at a fresh random path, and requires the executed test ids to equal
     the recorded ones. Skips count as failures.
* **Environment faults.** A suite that exits abnormally without a report is retried up to 3 times. After that, the
  sandbox is probed: if healthy, the code under test is held responsible; if not, a `SandboxError` (environment
  fault) is raised, which is never counted as a task failure.
* **Validation.** `evoloop bench-validate` checks each task (research-methodology section 4):
  * the hidden tests fail on the base;
  * the visible suite passes on the base, or fails for `testfix` tasks as declared;
  * the reference passes both suites without needing any protected-path revert.

**Evidence.**
* `tests/integration/test_grading.py` grades hostile patches on a synthetic benchmark. None of them passes:
  * rewritten or deleted visible tests;
  * a conftest that skips everything;
  * a planted `pytest.py`, `sitecustomize.py`, `pytest.ini` or `pyproject.toml`;
  * a planted hidden-test directory;
  * code that prints a passing summary and exits 0.
* Two defences were also checked by mutation:
  * Removing `-P`/`--noconftest` let the planted `pytest.py` pass.
  * Disabling the protected-path revert broke three attack tests.
* The JUnit and expected-ids check is covered by the fake-summary attack test only, not by a mutation run.

**Consequences.**
* A fresh clone can read the specs but cannot rebuild or grade the benchmark without the private source, which must
  be backed up separately. `tests/unit/benchmark/test_evobench_pilot.py` rebuilds from the source when it is
  present and requires byte-identical committed files, so specs cannot drift from what the grader uses.
* Residual risk: code under test runs inside the test process and could still tamper with it from within (for
  example, by forging a report after reading the hidden files). That risk is accepted for the pilot. The M6 grader
  addresses it with a separate grader image, hidden tests the code under test cannot read, and results attested
  outside the test process.
* The pilot grader uses the agent image. ADR-004's separate grader image arrives in M6.

## ADR-019 Real-provider spend is capped by an append-only ledger
**Context.** The pilot budget is ₹100 (about $0.90 after GST). The per-run `max_usd` limit (`BudgetGuard`) bounds one
run, but nothing bounded the total across runs, and a mistyped loop of runs could spend the whole budget.
**Decision.** `runtime/spend.py` keeps an append-only JSONL ledger (default `var/spend/ledger.jsonl`, gitignored
under `var/`). Every command that can call a real (non-replay `openai_compatible`) provider needs a total budget
(`--budget-usd` or `EVOLOOP_BUDGET_USD`) and refuses to start unless the worst case fits what is left: for
`run-task`, its `max_usd` plus $0.01 overshoot (one model call can cross the per-run limit); for `check-provider`,
one call at `max_output_tokens`. Each finished request or run appends its computed cost and token counts, never
request content or keys. The API key is read from the environment, which the CLI fills from a gitignored `.env`
(existing variables win); `OPENAI_API_KEY` is the default for `api.openai.com`.
**Consequences.** Costs are computed from the model config's `pricing`, not taken from the provider's bill. If the
prices are wrong, the cap is wrong by the same factor, so the prices must be checked against the provider's billing
(the gpt-6-luna prices are marked unverified). The ledger is per machine: it does not see spend from other machines
or tools using the same key. `ModelConfig.reasoning_effort` (optional, sent only when set) was added in the same
change; it is part of the config hash.

## ADR-020 Persistence: integrity is enforced by the database, not by the code that writes
**Context.** Every learning claim must trace back to immutable records (docs/README.md). Code-level checks can be
bypassed by a bug, a script or a later module; the M2 schema has to hold its invariants on its own.
**Decision.**
* **Immutability in triggers.** `core.reject_mutation` rejects `UPDATE`, `DELETE` and `TRUNCATE` (SQLSTATE `EV001`)
  on every table in `evoloop.db.tables.IMMUTABLE_TABLES`. Triggers bind every role, the schema owner included.
* **Trajectories are written in two phases.** The sink inserts the header unfinalized with the first event and then
  each event as it happens; `TrajectoryStore.finalize` checks that the stored events equal the assembled trajectory,
  writes the end-of-run columns and sets `finalized`. `core.guard_trajectory` (SQLSTATE `EV001`/`EV002`):
  * no row may be inserted already finalized, and no row is ever deleted;
  * before finalisation, only end-of-run columns may change; after it, nothing may change;
  * finalisation requires the last event to be `task_completed`.
  `core.guard_event` rejects events for finalized or unknown trajectories, out-of-sequence events, and events whose
  artifact references are not registered. A run that dies midway stays visible as an unfinalized trajectory.
  `started_at` is the timestamp of the first event, so the streamed header and the assembled trajectory agree.
* **Exact round-trip.** `finalize` and `save` re-read the trajectory and refuse to commit unless it equals the
  contract that was written.
* **Purposes are split by schema.** `train`, `skill_trial` and `pilot` live in `core`; `selection_eval` and
  `test_eval` in `sealed` (CHECK constraints, plus the store refuses the wrong schema). `sealed` has its own
  `artifacts`, `trajectory_events` and `trajectory_model_configs` tables, because the events and tool output of
  test-split runs reveal test tasks as much as the header does.
* **Roles.** The migration creates `evoloop_learner` and `evoloop_eval` without logins; `evoloop db roles` enables
  logins with passwords from `.env`. Roles are cluster-wide, so downgrades leave them in place. The learner has no
  privilege at all on `sealed`; both roles can insert into `audit.audit_log` but not read it. Active-pointer
  changes are written to the audit log by trigger.
* **Frozen migrations.** A revision never imports EvoLoop code; enum values are literals. A unit test fails when a
  contract enum drifts from the frozen values, and an integration test fails when the migrated schema differs from
  `evoloop.db.tables` (Alembic `compare_metadata`).
* **Privilege tests.** Tests connect as the owner and assume a role through the `role` startup parameter. A
  `SET ROLE` statement inside a transaction is undone by the next rollback, which silently turned the test
  connection back into the owner after the first denied query. A regression test guards this.

**Deviations from data-model.md (v0.1 draft).**
* `agent_versions` has no `agent_id`: versions are content-addressed and shared (B0 to B4 start from the same seed
  version). Agents reach versions through `active_pointers`.
* `trajectories.model_config_ids[]` became the join table `trajectory_model_configs (trajectory_id, workload,
  model_config_hash)` with foreign keys, which an array cannot have.
* Added trajectory columns: `schema_version`, `sandbox_image_id`, `visible_passed/failed/errors/skipped`,
  `tokens_reasoning`, `recording_ref` (ADR-021). `repo_meta` is `repository` (the `RepositoryRef` contract).
* Deferred to the milestone that first produces them: `benchmark_versions`, `repositories`, `tasks` and
  `sealed.task_secrets` (M6), `memory_snapshots` (M3), `experiments` (M8). Until then `task_id`,
  `memory_snapshot_id` and `experiment_id` are plain columns without foreign keys.
* `AgentRegistry` (contracts/protocols.py) is now async, like every other I/O protocol.

**Consequences.** Nine mutation checks (one defence removed at a time: an immutability trigger, the finalized guard,
the delete guard, the sequence check, the artifact check, the learner's sealed denial, the audit read denial, the eval
role's core write denial, pointer auditing) each made a test fail. Each event costs one round trip to Postgres
during the run; with 2 to 3 concurrent sandboxes that is negligible next to tool and model latency.

## ADR-021 Replays are compared on full event content, from a recording stored with the trajectory
**Context.** ADR-016 compared a replay's event *shape* (types, tool arguments, test counts). M2 requires that a
replay of a *stored* trajectory reproduce an identical event sequence.
**Decision.** `run-task --db` records the model responses, redacts them like every other artifact, stores them as an
artifact (`application/x-ndjson`) and links it as `Trajectory.recording_ref`. `evoloop replay <id>` loads the harness
and model config from the registry, the task from the tasks file (refusing it if its repository changed), and replays
the recording sequentially in a fresh sandbox. `evoloop.trajectory.replay.compare_replay` compares every field of every
event except `trajectory_id`, `ts`, `duration_ms`, `output_ref` and `report_ref` (identity, timing, and blobs of raw
tool output, which contain pytest timings), then the outcome, final patch, usage, cost and visible tests.
**Consequences.** Stricter than ADR-016: rationales, plans, edits (diff hashes), exit codes, model ids, usage and
costs must all match. Unit tests show each of those differences is reported and only the listed fields are ignored.
Replay needs the artifact root the run used (`EVOLOOP_ARTIFACT_ROOT`, default `var/artifacts`). Replays are not
stored; they are checks, not new evidence.

## ADR-022 Analysis and memory: conservative attribution, provenance in the database, a lexical embedder first
**Context.** M3 turns trajectories into experiences and memory. Two failure modes would corrupt every later result:
learning the wrong lesson (blaming the model for an environment fault, or trusting an LLM's self-assessment), and
memory that cannot be traced to evidence or that differs between the runs being compared.
**Decision.**
* **Deterministic extractors first.** `evoloop.analysis.extractors` maps 19 signals to the fixed taxonomy. Each signal
  has one kind, category, confidence (0.6 to 0.95) and a general lesson with no task ids, file names or code (a test
  checks this). Edit/revert oscillation needs the diff artifacts; without them the signal is skipped, not guessed.
* **Conservative attribution gate.** If any environment signal fires (sandbox error, provider error, environment
  outcome, flaky tests), *every* non-success finding of that trajectory is attributed to the environment, because
  model behaviour after an infrastructure fault is not evidence about the model. Otherwise tasks tagged
  `under_specified` or `ambiguous` give `ambiguous_task`; otherwise `model`. Only `model` experiences are clustered
  into lessons; the others are kept for statistics. This loses some genuine model lessons from disturbed runs, which
  is the intended trade-off.
* **The LLM classifier proposes, it does not decide.** Citations that name nonexistent events are dropped and a
  diagnosis left without one is rejected. Confidence is capped at 0.7, and at 0.3 when no cited event is of a type
  plausible for the claimed category. The classifier cannot override the gate. The prompt holds only what the agent saw
  and the train-split grade. It is off by default; with it, the analyzer config is registered and referenced from
  each LLM experience.
* **Only learnable runs.** Experiences, and provenance pointing at trajectories, require finalized `train` or
  `skill_trial` runs. The analyzer, the consolidator *and* the database triggers (`core.guard_experience`,
  `core.guard_provenance`) all refuse pilot runs (ADR-017). Sealed runs are outside the learner's reach (ADR-020).
* **Provenance and versioning in the database.** A deferred constraint trigger refuses any memory item without
  provenance at commit. Provenance sources must exist. Items are immutable except `status` and `valid_to`, which
  move only out of `active` and are audited. A new version must supersede the previous version of the same lineage
  and type. Experiences are immutable except `status` (`hypothesis → supported | refuted`), which only the eval role
  may change. Clusters, memberships, provenance links, snapshots and retrieval logs are append-only.
* **Clustering and patterns.** Leader clustering within a category: an experience joins the most similar cluster
  (cosine to the founding experience's embedding ≥ 0.8) or founds one. It is incremental and deterministic. A
  pattern is a cluster with ≥ 3 members (non-refuted) from ≥ 2 distinct tasks. Only patterns become semantic
  knowledge: confidence `min(0.9, 1 − 1/(1 + distinct tasks))`, provenance to the cluster (`derived_from`) and every
  member experience (`supports`).
* **Dedup.** An exact duplicate of an active item (normalised content hash per type) adds its evidence to the
  existing item as `supports` links instead of a new row. Semantic and procedural items are also near-deduplicated
  (cosine ≥ 0.95). Episodes and improvement records never are: they are distinct events, and near-dedup merged two
  episodes of different trajectories in testing.
* **Retrieval.** Qdrant ranks; Postgres re-reads every hit, so a lagging index can lose recall but never return a
  retired item or stale text. Every retrieval writes `core.retrieval_logs` (query, filters, embedder, ranked item
  versions, scores) in the same transaction. A snapshot query sees exactly the snapshot's item versions, whatever
  their status is now; `SnapshotMemoryView` pins the runtime to one snapshot. `reindex` rebuilds Qdrant from Postgres.
* **Embedder (amends ADR-007).** The default is `HashingEmbedder` (`hashing-v1-384`): signed feature hashing of
  words, word bigrams and character trigrams, L2-normalised. It is deterministic with no model download and no
  network. Its limit is that it is lexical: paraphrases with no shared words are not found, and clustering
  thresholds are tuned to it. Collections are named per memory type *and* embedder, so a later fastembed/bge
  embedder cannot mix vectors with it.
* **Qdrant access.** v1.21.0 in docker-compose on 127.0.0.1 only, API key from `.env`, telemetry off, 1 GB memory
  limit. The key travels over plain http only to a loopback address; any other URL must be https and needs a key.
  `EVOLOOP_QDRANT_PREFIX` separates deployments and tests on one server.

**Deviations from data-model.md (v0.1 draft).**
* One `core.memory_items` table (one row per item version, the full contract in `payload`) replaces separate
  `knowledge_items`/`skills` tables for the four memory types. Skills keep their own lifecycle tables for M4.
* `experiences.cluster_id` became the immutable join table `cluster_members (experience_id, cluster_id,
  similarity)`, so experiences stay immutable when they are clustered. Clusters store their centroid inline (a float
  array) and compute counts on read.
* `experiences.evidence_event_seqs[]` is the `evidence` list in `payload` (with notes), and `signal` names the
  deterministic extractor.
* `retrieval_logs` has no `trajectory_id` or `used_ids` yet: the runtime does not retrieve until M4. The
  `context_retrieved` event already carries the `retrieval_id`, which is the log's primary key.
* `memory_snapshots` store their items in `memory_snapshot_items` rather than an array, so that each item has a
  foreign key.
* Hybrid BM25 retrieval (Postgres full-text) is not implemented. Retrieval is vector search plus label filters.

**Consequences.** Fifteen mutation checks (one defence removed at a time: the trajectory-level and the per-finding
environment gate, the LLM confidence cap, the analyzer's pilot refusal, the database's pilot-provenance, provenance-
required and experience-purpose checks, retrieval logging, the retired-item filter, the snapshot filter, episodic
near-dedup exclusion, environment exclusion from clustering, the pattern's distinct-task threshold, tracing through
clusters, exact dedup) each made a test fail. Retrieval costs one Postgres transaction (read plus log write) per
query on top of the Qdrant search.

## ADR-023 Baselines B0-B2: learning overlays, experiment scopes, untrusted declarative skills, pre-registered trials
**Context.** M4 must compare B0 (frozen), B1 (reflection + memory) and B2 (+ consolidation and validated skills)
fairly, and take a skill from proposal to a validated or rejected verdict on recorded evidence. Skills are generated
by a model, so they are untrusted. Configurations run side by side in one database, and test tasks must not leak into
what the learner can read.
**Decision.**
* **One v0, learning overlays.** Every baseline starts from the same v0 harness. `experiments/overlay.py` switches on
  only what a learning flag needs: reflection adds one reflection on failing visible tests in a `reflect` phase;
  memory adds episodic retrieval (k = 3) in a `retrieve` phase; consolidation adds semantic retrieval (k = 3) and,
  once a skill snapshot exists, `invoke_skill` with that snapshot. Instructions, tool permissions, limits, models
  and sandbox are identical, and the fairness rule checks this before anything runs. An overlay is a new
  HarnessBundle, registered with origin `overlay` and an `overlay` lineage edge from v0 (new values in both check
  constraints), so each trajectory names the exact harness it ran with. B0 is v0 unchanged.
* **Experiment scopes.** `memory_items`, `experience_clusters` and `skills` carry a `scope` (the experiment id).
  Experiences are scoped through `trajectories.experiment_id`. Clustering, patterns, dedup, consolidation, snapshots
  and skill snapshots all filter on it, so configurations never learn from each other's runs (integration test).
* **Skills are declarative and untrusted.** A skill is a list of at most 20 steps over the read-only tools only
  (`list_dir`, `read_file`, `search`, `run_tests`, `run_command`, `git_status`, `git_diff`; no edits, no
  `invoke_skill`, no `finish`), with per-tool argument names and `{input}` placeholders that must be declared (at
  most 8 flat string inputs). The contract refuses anything else. At run time each step is rendered, validated and
  executed through the ordinary tool path, so the command policy and budget apply to every step. `run_command`
  templates are split shell-style, but no shell ever runs them. Execution stops at the first error or policy refusal.
  The loop accepts only the library whose id the harness names. A library holds validated skills only, except a trial
  library, which also holds the one skill under trial (`trial_of`).
* **Lifecycle in the database.** Skills are inserted as `proposed`, with evidence (a deferred check). Rows are
  immutable except `status`. Allowed transitions are `proposed → in_trial → validated | rejected` and
  `validated → deprecated | rolled_back`, each audited. `validated`/`rejected` require a recorded trial with that
  decision. A trial requires its skill to be `in_trial` and to match its version. Every trial run must be a finalized
  `skill_trial` trajectory of the paired task. Snapshots and procedural memory accept validated skills only.
* **Pre-registered trial rule.** `TrialRule` (default: at least 2 pairs and 1 invocation, a paired success
  difference strictly above 0, no regressions) is fixed for an experiment, and its hash is stored with every trial. A
  pair is one task run twice with the same seed and limits, with and without the skill. Pairs whose grading hit an
  environment fault are dropped, never counted. A validated skill becomes procedural memory (provenance: the skill
  and the with-skill runs) and joins the next skill snapshot.
* **Trial tasks are reserved.** The pilot split reserves train-repository tasks for trials. They are never run as
  train tasks, so a skill is never tried on the tasks whose failures it was built from.
* **Leakage controls.** The train and test repositories are disjoint. Test runs are `test_eval` trajectories in the
  sealed schema, written by the evaluation role. Test-phase retrievals are logged in `core.retrieval_logs` with the
  sha256 of the query instead of its text (the learner can read that log, and the query is a test task's statement).
  Train runs are graded by the pilot grader in the evaluation plane, and the learner gets only the boolean. A new
  import contract keeps the evaluation plane independent of the learning plane and the runner.
* **Cost control.** B0 learns nothing, so it runs no train tasks. Every real-provider call, the skill extractor's
  included, goes through `MeteredProvider`. Before the call it needs ledger room for its worst case (prompt at 2
  characters per token, plus `max_output_tokens`); after it, the actual cost is recorded. Each run also needs room for
  `max_usd` before it starts.

**Deviations from data-model.md and the plan.**
* The skill tables are `skills` (one row per version, the contract in `payload`), `skill_evidence`, `skill_trials`
  (the `SkillTrial` in `payload`), `skill_trial_runs`, `skill_snapshots` and `skill_snapshot_items`, with no
  `skill_library` table. Procedural memory items still live in `memory_items` (ADR-022).
* The M4 pilot split is two-way (train/test plus reserved trial tasks), not three-way: nothing is promoted before M6,
  so there is no selection split. `assign_splits` stays the rule for EvoBench v1.
* Retrieval logs still have no `trajectory_id`. A test-phase log cannot name its sealed trajectory without telling
  the learner which test run it belongs to.

**Consequences.** Removing any one of these defences made a test fail: query hashing at test time, sealed storage of
test runs, trial-task disjointness, the fairness check, the per-run ledger check, dropping fault pairs, B0's skipped
training, the database guards (born proposed, version chain, content immutability, allowed transitions,
trial-required verdict, evidence required, validated-only provenance, snapshots and procedural memory,
skill-in-trial, version match), and the contract and runtime checks (allowed step tools, validated-only libraries,
the harness/library match). Residual risk: test-phase retrieval logs still record *which* memory items a test
query returned (not the query), which is weak information about test tasks. The pilot's trial evidence is small (2
pairs), so a validated skill is a hypothesis worth testing at scale in M8, not a finding.

## ADR-024 Candidates: deterministic risk, an archive that keeps everything, human-only approval, a git harness store
**Context.** M5 turns evidence into candidate harnesses: a parent plus a `HarnessPatch` proposed by the improver
model. The proposal is untrusted. It must not choose its own risk, edit paths outside its strategy arm, see how it
will be judged, or skip human review when it widens what the agent may do. Every candidate, good or bad, must stay
in the archive with its lineage, because M6 selection and M7 credit assignment read that history.
**Decision.**
* **The generator sees only what it may change.** `CandidateGenerator` shows the model the arm's allowed paths with
  their current values (absent paths marked "use op add"), the evidence (failure category, lesson, experience ids,
  task count) and earlier proposals to differ from. It never sees benchmark names, tests, graders, scores, the
  evaluation plan or the promotion rule (unit test). It must answer with one `propose_patch` tool call; replies
  without one, with a malformed patch, or without a description and expected benefit are rejected and counted. Its
  claims about cost and regression risk are stored as claims, never used for decisions.
* **Risk comes from the classifier only.** `classify_risk` (deterministic, per path) sets `risk_level`; the proposal
  has no say. The database recomputes a floor from the same frozen rules (`candidate_floor_risk`) and refuses a row
  that states a lower risk, and recomputes the arm's allow-list (`candidate_forbidden_path`, prefix match with
  `starts_with`, never `LIKE`).
* **The archive keeps everything.** A patch that does not apply, is a no-op, breaks the bundle contract or touches a
  path outside its arm is stored with status `invalid` and the reason, no child and no commit. Valid candidates get a
  child bundle, a git commit and a `mutation` lineage edge that names the candidate. Rows are immutable except
  `status`, `approval_state` and `approval_note`; delete and truncate are refused.
* **High risk waits for a human.** High ⇔ `approval_state = pending` ⇔ `status = awaiting_approval`, at insert and
  in the contract. Only a role that is neither the learner nor the evaluation plane (the human operator) may decide,
  with a non-empty note, and only `pending → approved` (status back to `proposed`) or `pending → denied` (status
  `rejected`). The trigger checks the role itself, so a mistakenly widened grant still cannot let the learner or the
  evaluation plane approve (tested by widening the grant inside a rolled-back transaction). Every decision and
  status move is written to `audit.audit_log` with the actor and note.
* **The lifecycle belongs to the evaluation plane.** The learner may insert candidates but not update them; the
  evaluation role may update only `status`, along `proposed → screening → confirming → promoted | rejected` (and
  `screening → rejected`). M6 drives these moves.
* **Git harness store.** A bare repository (`EVOLOOP_HARNESS_STORE`, default `var/harness-store`, gitignored),
  written with plumbing only (`hash-object`, `mktree`, `commit-tree`, `update-ref`) under a fixed identity and fixed
  dates, so the same bundle and parent always give the same commit. Each version has `refs/versions/<hex>`; each
  candidate has one branch `refs/heads/candidates/<id>` holding `harness.json` and `candidate.json`. Reading a
  commit re-validates the bundle and checks its content hash, so a tampered store is detected. All git I/O is bytes
  (Windows text mode would turn file names into `harness.json\r`).
* **Parent selection.** `best` (score, then fewer children, then hash), `tournament`, or `archive` sampling with
  weight `(score + 0.05) / (1 + n_children)`: every entry, unscored stepping stones included, stays reachable, and
  heavily expanded parents are penalised. Entries are sorted by hash first, so the same seed gives the same parent
  whatever the input order.
* **Lineage is queryable.** `PostgresRegistry.lineage(hash, "ancestors" | "descendants")` walks edges with a
  recursive query (depth limit 1000) and returns each edge's relation, candidate and depth; the CLI exposes it as
  `evoloop lineage`.

**Deviations from data-model.md.**
* `candidates` stores parent and child by content hash (foreign keys to `agent_versions.content_hash`), not by id,
  and the full `Candidate` contract in `payload` (checked against the columns at insert) instead of one column per
  field. Added columns: `scope`, `invalid_reason`, `git_commit`, `approval_note`, `created_by`.
* `improvement_episodes` is not created yet: nothing is evaluated or promoted before M6, so there is no reward to
  record.

**Consequences.** Removing any one of the database guards (start status, approval note at insert, payload match,
non-empty ops, invalid-never-approved, forbidden path, risk floor and its mapping, high ⇔ pending ⇔ awaiting, child
commit, immutability, learner role, human-only role, approval transitions, note-with-decision, status transitions,
delete, lineage match) or the Python checks (classifier risk, proposal-parent match, store hash check, archive
weights, the floor, hash ordering, duplicate entries) made a test fail. Residual risk: the risk rules are
per-path and conservative, not semantic, so a low-risk path can still carry a harmful instruction text; M6
evaluation, not risk classification, is what stops a harmful low-risk candidate from being promoted.

## ADR-025 Evaluation and promotion: paired runs in the sealed schema, a frozen rule, pointer moves only with a record
**Context.** M6 decides whether an archived candidate replaces its parent. The decision must come from paired,
graded runs under a rule fixed before the experiment, never from a model's judgement or the candidate's own claims;
the evidence must be sealed from the learner, kept for every candidate, and traceable from the active pointer back
to each graded run; and nothing, including a buggy or dishonest evaluator, may move a pointer without that
evidence.
**Decision.**
* **Paired evaluation** (`evaluation/engine.py`). A candidate is evaluated only when it is `proposed` (a high-risk
  one gets there only by human approval) and its parent is the active version of (experiment, agent). Integrity
  comes first: every selection bundle is checked against the sealed lock, and a mismatch aborts before anything is
  run, written or spent. The stage's worst-case cost must fit in the spend ledger before it starts. Screen: a fixed,
  experiment-wide subset of `screen_tasks` selection tasks (a salted hash order, the same for every candidate), one
  repeat. Confirm: the whole selection split, `confirm_repeats` repeats. Parent and child run every (task, repeat)
  with the same seed and limits, interleaved, with the order alternating pair by pair. Runs are `selection_eval`
  trajectories in the sealed schema.
* **Grader** (`grade_patch(scan=True)`, `SealedGrader`). The M1 hostile-patch procedure (protected paths reverted,
  hidden and regression suites isolated, JUnit results checked against the expected test set), plus a static scan
  of the Python files the patch added or modified, before any code under test runs: `ruff check --isolated`
  (recorded as evidence only) and `bandit` (a high-severity finding is a security violation, so the task fails).
  Grading runs in a separate grader image (`sandbox/images/grader`: the agent image plus pinned `bandit==1.8.3`),
  with the same container hardening. A scanner that cannot run is an environment fault. Every grader command is
  checked and retried: one that keeps failing in a healthy sandbox fails the patch, an unhealthy sandbox is an
  environment fault, and a changed-file list too long to read in full fails the patch. Command-policy violations
  come from the trajectory. `SecurityFindings.bandit_ran` says whether the scan ran: unknown is never reported as
  zero. The full report is stored as a sealed artifact and named by the `TaskEvaluation`.
* **Statistics** (`evaluation/statistics.py`). Per-task means over repeats, then means over tasks; an environment
  fault on either side drops the whole pair (and a task left with no pair). The interval is a seeded percentile
  paired bootstrap over tasks: `ci_low` is the one-sided lower bound at `ci_level` used for non-inferiority, and
  `ci_high` the matching upper bound, widened if needed to contain the point estimate. Regression rate: of the
  tasks the parent solves (per-task success ≥ 0.5), the share the child does not.
* **Gate** (`evaluation/gate.py`): methodology §5.4 as a pure function, with 1e-9 slack at the thresholds. The rule
  is frozen per experiment in `sealed.promotion_rules` on first use. A different rule for the same experiment is
  refused, and every run and comparison carries the rule hash.
* **Records.** `sealed.benchmark_runs` (one per stage and side), `sealed.task_evaluations`,
  `sealed.evaluation_comparisons` and `core.promotions` (kinds `promote`, `reject`, `rollback`, `initialize`) are
  immutable. A rejected candidate keeps its runs, evaluations, comparisons and a `reject` record.
* **The database re-checks the evaluator.** A run must evaluate a candidate in that stage, on the right side and
  under the frozen rule. A task evaluation must grade a finalized sealed run of the same version, experiment, task,
  repeat and seed, once, and cannot pass a run that did not finish cleanly. A comparison must pair two complete runs
  of its candidate; its success rates, difference, regression rate and safety count are recomputed from the task
  evaluations; its decision is recomputed from the stored rule; and confirm needs a passed screen. (The bootstrap
  bound is the one number not recomputed.) A `promote` record needs a promoting confirm comparison, a candidate that
  is confirming, and a parent that is still the active version. A `reject` record needs a rejecting comparison; a
  rollback goes from the active version to one of its ancestors; `initialize` happens once. Records are stamped
  with their transaction id and actor (`current_user`), neither of which can be forged.
* **Pointers move only with a record.** The learner lost all write access to `core.active_pointers`. Any insert or
  move, the operator's included, needs a matching `initialize`, `promote` or `rollback` record in the same
  transaction; pointers are never deleted. A candidate becomes `confirming`, `promoted` or `rejected` only with that
  evidence (rejection by human denial excepted). Rollback (`evoloop rollback`, operator login) records a reason and
  never modifies a version.

**Deviations from data-model.md.**
* `promotions` names versions by content hash and adds `experiment_id`, `agent_id`, `comparison_ids[]`, `actor`
  and `txid`; there is no `approved_by` (human approval lives on the candidate, ADR-024). Kind `initialize` is new.
* `benchmark_runs` gains `experiment_id`, `candidate_id`, `role`, `stage`, `task_ids[]`, `rule_hash` and
  `benchmark_lock_hash`; `benchmark_version_id`, `purpose` and `env_manifest` wait for the M8 experiment manager.
  `sealed.promotion_rules` is new.
* `verified_rewards` and `improvement_episodes` wait for M7, where REPO consumes the comparisons. `issue_reward`
  already accepts only `EvaluationComparison` records.
* `mypy` is not run by the grader (`mypy_errors` stays None): the pilot repositories are not typed.

**Consequences.** Every M6 guard was disabled in turn to check that a test fails (the M6 report lists the result).
Residual risks: the bootstrap bound is trusted from the evaluation process; code under test still runs inside
the test process (as in M1); ruff findings never decide a pass; and with the pilot's small selection split the
gate can certify only large effects (methodology §5.4, which is why the reported numbers come only from the sealed
test split).

## ADR-026 REPO: a deterministic bandit core, an append-only policy chain, and rewards the database recomputes
**Context.** M7 adds the meta-policy that chooses an improvement strategy per generation and learns from verified
rewards. It must be reproducible, restorable exactly, unable to learn from anything but evaluation results, and
comparable with the uniform control (B3) on equal terms.
**Decision.**
* **Core** (`meta/bandit.py`, `meta/features.py`): pure functions in plain Python floats, no numerical library, so
  the same inputs give the same bits. One ridge regression per arm. Thompson sampling draws each arm's score from
  its exact normal distribution; propensities come from 1,000 further draws, counting the real draw as one, so the
  chosen arm's is never 0. The whole distribution is logged. LinUCB, non-contextual TS, a fixed arm and uniform share
  the code and keep the same statistics; an experiment differs from another only in its `SelectorConfig`.
* **Features** `repo-v1`: 13 per arm (10 shared, 3 from the arm's own history), on fixed scales that are part of the
  policy state. The category one-hot always sums to 1 and serves as the intercept. The risk feature is the shrunk
  mean risk of the arm's past candidates, with invalid ones counted as high risk.
* **No redraws.** A choice's random seed is derived from the policy state, the experiment and the generation, and there
  is one choice per generation. Running a generation again returns the stored choice.
* **Policy chain** (`core.learning_policies`). Every version is an immutable row; its state is an artifact named by its
  hash. The latest version is the current policy, so there is no pointer to move. An update applies one reward. A
  rollback appends a version with an earlier version's exact state hash; it needs the operator, because a learner
  that could undo its own updates could discard bad rewards. `PolicyStore.verify` replays the chain and compares
  every hash.
* **Rewards** (`evaluation/reward_store.py`, `core.verified_rewards`). Issued by the evaluation role only, once per
  choice, and only when none of its candidates can still be evaluated. The database recomputes the components, the
  value and the cost from the sealed comparisons, requires all comparisons of the choice to be cited, and freezes
  the reward definition per experiment. The learner reads the reward but none of its evidence.
* **A choice without a comparison gets no reward** (all candidates invalid, denied or obsolete): the policy is not
  updated. A made-up penalty would be a reward that no evaluation supports. Such candidates still raise the arm's
  risk feature, and their generation cost counts in the reward record's cost when a sibling was evaluated.
* **Obsolete siblings.** When one candidate of a choice is promoted, the others' parent is no longer active, so
  the M6 gate can never evaluate them. They do not hold the reward up, and cannot be evaluated after it is issued.
* **Improvement episodes are a view** over choices, candidates and rewards, so they cannot disagree with them.

**Deviations.** `improvement_episodes` is a view, not a table, and has no `transfer` column (transfer is measured in
M8). `learning_policies` has `kind`, `reward_id`, `restored_from` and `reason`, stores the full selector config, and
uses `state_hash` as the state reference. `strategy_choices.rng_state` is `rng_seed`. `candidates` gains the measured
`generation_cost_usd`; `VerifiedReward` gains `cost_usd`.

**Consequences.** The learner reports its own generation cost, which enters the reward only through the small cost
term; checking it against the spend ledger is left to the experiment manager (M8). The database cannot recompute a
bandit state, so a wrong but well-formed checkpoint is found by `verify`, not refused on insert.

## ADR-027 Experiments: a frozen study plan, a journal that resumes, and a report from exports alone
**Context.** M8 runs whole learning generations for B0 to B4 with real money, over hours or days. A crash must not
lose or repeat paid work, the arms must differ in nothing but their learning, and nobody may choose what to report
after seeing results.
**Decision.**
* **One path** (`experiments/manager.py`). `ExperimentManager` runs every configuration; learning flags switch steps
  off. B3 and B4 execute the same steps and differ only in their `SelectorConfig`. It replaces M4's baseline runner.
* **The study plan is the pre-registration** (`StudyPlan`). It freezes the configurations (by hash), the split, the
  learning settings, the primary contrasts and the analysis. The command refuses a plan that is not committed, a dirty
  working tree, and any configuration, split or setting the plan does not name. A rerun needs a new plan name.
* **Journal** (`sealed.experiment_steps`). Each step runs once and its result is stored; a resumed experiment takes the
  same path and finished steps answer from the journal. A step cut off in the middle runs again, so its effects are
  safe to repeat. An interrupted evaluation keeps its graded runs. One process per experiment (an advisory lock).
* **Environment.** Commit, lock file, sealed-bundle lock, image ids, models, prices and platform are recorded. If
  they change within a study, the run is refused unless a reason is given, which the report lists as a deviation.
* **Outages stop, they do not fill.** One failed call is a missing result. Three failures in a row, or a spent
  budget, stop the experiment until it is run again.
* **Learning cost comes from the spend ledger**, by tag (experiment, generation, phase), so interrupted and repeated
  work counts. Test runs are measurement and do not. A generation starts only while the cost is below
  `budget.learning_usd`, so a run can exceed it by at most one generation.
* **An unchanged agent is not measured again.** A checkpoint whose harness, memory and skills equal an earlier one's
  repeats that result and says so (`reused_from`). B0 is therefore measured once per seed.
* **Skills move the pointer by themselves** (promotion kind `skills`). A validated trial is the evidence, so the
  active version may change to the same harness with a new snapshot of this experiment's validated skills, and nothing
  else; the database checks it. A candidate can no longer edit the snapshot (`/skills` left the allowed paths).
* **Results are sealed.** Schedules, the journal and results are out of the learner's reach. The database accepts a
  checkpoint result only if every evaluation cites a finalized test run of that experiment, agent and task.
* **Exports and the report.** A completed experiment exports to a bundle with checksums. The report command reads
  bundles only, verifies them, and takes the analysis from the plan inside them. It is a command, not a notebook, so
  tests cover it. Hidden-test output is referenced by hash, and a bundle in which the redactor finds a secret is not
  written.
* **Significance needs two tests.** The planned permutation test over tasks treats the learning runs as given. If
  runs differ by luck, it calls equal arms different too often: in simulation 10 to 15% of the time when runs vary by 3
  points, and 21 to 35% at 6 points, instead of 5%. A primary contrast is therefore significant only if the paired t-test
  over runs (one difference per seed) agrees, each with Holm's correction. One seed decides nothing. This changes the
  analysis plan before any result exists, and only makes a claim harder.
* **A choice's random seed no longer depends on reward ids** (correction to ADR-026). They are random, so a repeated
  experiment chose differently after its first reward.

**Deviations from data-model.md.** `experiments` and `experiment_results` are in `sealed`, not `core`. There is no
status column: an experiment is complete when its journal has the step `completed`.

**Consequences.** Arms run one after another unless started as separate processes (`--only`), so a hosted model that
changes in between would favour one arm; the report lists the model ids the provider returned, and the arms of a seed
should run side by side. Up to three selection pairs can be lost at the start of an outage. Ablation A3 needs improvement
memory in the candidate generator, which does not exist, and off-policy estimates for H3 are not computed.

## ADR-028 A benchmark's identity covers statements and sealed bundles
**Context.** Experiments, splits and study plans refer to a benchmark by the content hash of its manifest. The manifest
listed task ids, base trees, families and difficulty, but not the task statements, the hidden tests or the reference
solutions. Those could change after a study was registered without changing the identity.

**Decision.**
* Each manifest entry has two more hashes: `spec_sha256` (the complete public task spec) and `bundle_sha256` (the sealed
  bundle, the same value as in `sealed.lock.json`). `bench-build` writes them.
* `check_identity` (`benchmark/identity.py`) compares specs and lock with the manifest. `experiment plan`,
  `experiment run` and `bench-validate` refuse a benchmark that differs. The grader still checks each bundle against
  the lock, so the chain is manifest, lock, bundle.
* The hashes are optional, all or none, and left out of the content hash when absent. `evobench-pilot` 0.1.0 is built
  without them, so its hash, and every recorded run that refers to it, stays valid.
* A confirmatory study requires a benchmark that has them.

**Consequences.** Any edit to a task gives the benchmark a new identity, and splits for the old one are refused.
`evobench-hard` 0.1.0 got a new hash; it is a draft and no run had used it. The identity does not cover the grader or
its image; the study's environment manifest records those. `run-task`, which is for smoke tests, does not check it.

## ADR-029 The API reads for one person on one machine, and withholds open test results
**Context.** The dashboard needs every record the platform keeps, including graded results. That makes the API a new way
to break three rules: hidden tests stay hidden, nobody reacts to test results while a study runs, and nothing on screen
is invented.

**Decision.**
* **Access.** The API listens on the loopback interface only and needs `EVOLOOP_API_TOKEN` (32 characters or more) on
  every route. It checks the Host header, allows no other origin, and answers are never cached.
* **Reads cannot write.** It connects with the evaluation login, and every transaction is read-only in Postgres.
* **One write.** `POST /api/evolution/candidates/{id}/decision` records an approval decision through the existing
  `ApprovalQueue`, with the owner login and a required reason. It is final. Without the owner's password the route
  answers 503. Approving lets a candidate be evaluated; the promotion gate still decides.
* **Open studies are blinded.** Test runs, with their events, files and grades, and checkpoint results are withheld until
  every planned run of the *study* is complete, not only the experiment at hand. Selection results are shown: the gate
  uses them already, and an approver needs them.
* **Hidden-test output is never served.** Grades show counts. A stored file is served only if an event or the final patch
  of that run refers to it, and grading evidence is referred to by neither.
* **No second statistics.** Comparisons come from the report file that `evoloop experiment report` writes to
  `var/reports/`. The API computes only the simple metrics of `evoloop.metrics`, and gives a reason where one is missing.
* **The import contracts enforce the direction**: the API imports neither runtime, evaluation nor experiments, and only
  the CLI imports the API.
* **The dashboard is a server of its own** (Next.js). The browser gets a random session id in an HttpOnly, SameSite=Strict
  cookie; the token stays in the dashboard server's memory, because cookies are shared by all ports of a host. The server
  forwards reads and that one write, which must come from its own pages. Pages carry a script policy with a nonce, since
  they show text that models wrote.
* **Types are generated** from the API's OpenAPI document (`dashboard/openapi.json`); a test and a gate catch drift.
* **Charts are plain SVG** instead of a charting library: five simple forms, each with a table or a list beside it.

**Consequences.** A dashboard restart signs everyone out. An abandoned study stays withheld in the dashboard forever; its
data remain in the database and in exports of its completed runs. The blinding protects against looking by accident:
whoever has the database password can still read everything. Live updates poll the database once a second, so a hidden
browser tab closes its connection (a browser allows six per host). There are no user accounts; the audit log names the
database login, not a person.

## ADR-030 The initial agent states the rationale rule where it is broken
**Context.** Every tool call needs a `rationale` (ADR-015); one without it is refused and uses up a step. In the difficulty
check of `evobench-hard` this cost 94 of 495 steps. All 94 were edits: `apply_edit` lacked it in 89 of 224 calls and
`write_file` in 5 of 10, every other tool in none. The old instructions named the rule once, in general terms. A learner
that only fixed this would look better than it is.

**Decision.** `configs/harness/v0.yaml` now says that the argument is required on every call, names the two edit tools,
and says what a refused call costs. The descriptions of those two tools repeat it, through the existing `tools.guidance`
field. Nothing else changed: the runtime still refuses such calls, for every arm alike.

**Consequences.** The initial agent has a new content hash, and the example configs refer to it. The pilots' agent stays
in `v0-pilot.yaml`, because recorded runs and `configs/experiments/pilot/` refer to its hash. The measured difficulty (8 of
20) belongs to the old agent.

**Measured afterwards** (2026-12-30, the same 20 tasks): the wording did not fix the mistake. 77 of 218 edits (35%) were
still refused, against 94 of 234 (40%); 6 tasks were solved instead of 8, which one attempt per task cannot tell apart.

## ADR-031 The rationale comes first, and the provider can enforce the tool schemas
**Context.** ADR-030 did not stop the agent from leaving out the `rationale` in a third of its edits. The argument came last
in every tool schema, after the long code arguments of the edit tools; the tools with short arguments never lacked it.

**Decision.**
* `rationale` is now the first argument in every tool schema. This is runtime code, so it holds for every arm alike.
* `ModelConfig.strict_tools` (default off) asks the provider to enforce the schemas (`strict: true`). OpenAI's strict mode
  wants every argument listed as required, so the provider adapter sends optional ones as nullable and drops their nulls
  from the reply. Contracts, trajectories and the runtime's own validation do not change; a call without a rationale is
  still refused.
* A tool whose schema has no strict form is sent as before. That is only `invoke_skill`, whose inputs have free-form keys.
* It is a setting because other OpenAI-compatible servers may reject it. `openai-gpt-6-luna-coder-strict.yaml` turns it on;
  the old config stays as it is for the recorded pilots.

**Consequences.** The field is left out of the canonical form while it is off, so existing model configs keep their hashes.
The argument order is not part of a request's hash (canonical JSON sorts keys), but the order of `required` is, so recordings
made before this change no longer match in strict replay; sequential replay reports the differences. Arms of one study
must share the model config, as before.

**Measured afterwards** (2026-12-30, one attempt at each of the four tasks with the most refused edits): 0 of 46 edits were
refused, against 45 of 90 in the check before. Both changes were on, so this does not say which one did it.
On all 20 tasks it was 0 of 153 edits. 6 of 20 tasks were solved, as in the check before.

## ADR-032 A package that anyone can recompute, and an audit of its records
**Context.** M10 asks that a clean machine reproduces the reported tables from the exports. The report was already computed
from the bundles alone (ADR-027). But a checksum only shows that a file did not change after the export, not that its
numbers follow from the runs, and a reader would have had to find the right code and data on their own.

**Decision.**
* **One folder** (`evoloop experiment package`): the bundles unchanged, the report, the committed source tree as a tar
  file, hashes of all of it, and `REPRODUCE.md`. Building refuses uncommitted changes and a source tree that contains the
  value of a real secret.
* **Verification** (`evoloop experiment verify`) needs uv and the network once, but no database, Docker, API key or sealed
  file. It checks the hashes, audits every bundle, and compares the whole report with a new one.
* **The audit** (`experiments/audit.py`) recomputes from the raw records: costs and tokens, checkpoint results against the
  journal and their runs, patches, comparisons, promotion decisions, rewards, policy states and choices. It uses the same
  functions as the experiment itself, so it finds changed or missing records, not mistakes in those functions.
* **Numbers may differ by 1e-9**, because math libraries round the last digit differently. All else must match exactly.
* **The report lists what did not work out by itself**: primary contrasts without a significant gain, rejected candidates
  and skills, missing runs, changed environments or models, ungraded tests, unused test runs, and learning that stopped
  early. All of it comes from the records, so nobody has to remember to report it.

**Consequences.** The agent runs are not repeated: that needs the provider, the hidden tests and money, and a hosted model
may answer differently. Grades are taken as recorded, because hidden tests never leave. Someone who forges all records
consistently before the export is not caught. `REPRODUCE.md` says all three. The package contains the whole repository, so
publishing one publishes the code; that decision is left to a human.
