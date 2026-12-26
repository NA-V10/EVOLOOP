# Architecture Decision Records

Status values: Proposed → Accepted / Rejected / Superseded.

* ADR-001 to ADR-010: **Accepted** (approved 2026-12-26, together with the plan and its spec deviations).
* ADR-011 to ADR-013: **Accepted** (made during M0 implementation, 2026-12-26; listed in the M0 report for review).
* ADR-014 to ADR-017: **Accepted** (made during M1 implementation, 2026-12-26; listed in the M1 report for review).
* ADR-018: **Accepted** (EvoBench pilot, 2026-12-26; listed in the M1 report for review).
* ADR-019: **Accepted** (real-provider pilot, 2026-12-26; listed in the M1 report for review).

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
