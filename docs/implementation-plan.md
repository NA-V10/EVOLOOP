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
| 8 | EvoBench v1 freeze, calibration, pre-registration, B0–B4 plus ablation runs | Pre-registration committed before runs. All runs exported with manifests. The analysis notebook regenerates every number from exports. |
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

**Status: partially complete. Not done.** Everything that can be verified without a real model passes. The two
real-provider exit criteria are **blocked** on decision 1 (provider and budget). M1 must not be treated as complete
until they are met.

Verified with `python scripts/check.py` after the EvoBench pilot was added: ruff, ruff format, mypy `--strict` on
67 source files, import-linter (4 kept, 0 broken), schema drift (32 schemas), and pytest (**550 passed**, including 38
Docker-marked tests against image `evoloop/agent-sandbox:1`, `sha256:4b36ed52…6ff3df`). With no engine reachable, all 38
Docker tests skip cleanly and the 4 non-Docker integration tests pass. The
runtime work was committed as `a5b2f85` and the pilot in a separate commit.

| Exit criterion | Status | Evidence |
|---|---|---|
| Fake-provider agent solves 3 scripted toy tasks end-to-end in the sandbox | **met** | `tests/integration/test_toy_end_to_end.py`. For each of `toy-ranges`, `toy-textstats` and `toy-inventory`: the run finishes, visible tests fail before the fix and pass after, and the extracted patch, applied to a *fresh* sandbox, makes the hidden check pass. The hidden check is also shown to fail on the unpatched repo. |
| A real-provider agent solves at least one EvoBench pilot task | **blocked** (tasks ready) | The 12 EvoBench pilot tasks now exist and are validated (below). No provider, model or API key has been chosen (decision 1). The OpenAI-compatible provider is unit-tested against a mock HTTP transport only. `evoloop run-task --sealed …` will run and grade a pilot task as soon as a provider is configured. |
| Sandbox safety tests pass | **met** | `tests/safety/` (15 tests): network unreachable (loopback only), rootfs read-only (mount table checked), uid 10001 with zero capabilities and `NoNewPrivs`, no host env or canary secret in the container, hard timeout kill (SIGTERM ignored), fork bomb contained *and* the sandbox recovered, memory bomb killed with the sandbox surviving, detached daemons reaped, stdout and stderr capped, workspace size capped, containers removed. Agent-loop tests: step budget stops an unbounded agent, a long command is killed at the command timeout, shells and wrappers are blocked and never executed, and a secret the agent writes, prints and puts in its summary is redacted from every event and artifact. Path escapes (`..`, absolute paths, planted symlinks) and writes into `.git` are refused. |
| Measured tokens/run and $/run from 10 pilot runs | **blocked** | Needs the real provider. `evoloop run-task` is ready for it (below). |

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
  * Calibration (three B0 runs per task) needs the real provider.
  * Difficulty labels are the author's judgement until calibrated.
  * Tasks were drafted by Claude Opus 5.5, so same-family bias applies if the pilot model is a Claude model
    (research-methodology section 9).
* **Burned for reporting:** pilot tasks and their repositories must never appear in a reported EvoBench split.
* **Back up the source:** the sealed source (`benchmarks/sealed/evobench-pilot/source/`) exists only on this
  machine. It is gitignored by design, and **must be backed up privately**; without it the pilot can be neither
  rebuilt nor graded.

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
  records model responses, and writes the trajectory and artifacts under `--out`. API keys come only from
  `--api-key-env` and are redacted. Example: `configs/models/examples/openai-compatible-coder.example.yaml`.

**Design changes (ADRs 014–018):**
* ADR-014: the PID-1 supervisor resets the sandbox, triggered from outside the container. The fork-bomb test found
  the earlier exec-based reaper silently failing.
* ADR-015: the tool protocol.
* ADR-016: strict and sequential replay. Strict replay cannot reproduce real-sandbox runs, because pytest timings
  change tool output.
* ADR-017: `RunPurpose.PILOT`.
* ADR-018: benchmarks are built from a sealed source. Only the specs, the manifest and a sha256 lock are committed.
  The pilot grader is hardened against hostile patches.

**Contract changes:**
* `ChatMessage.tool_calls`, with a validator for tool messages.
* `PolicyViolation` event.
* `SandboxSpec`, which `ExperimentConfig.sandbox` now uses.
* `RetrievedItem.text`, `Trajectory.sandbox_image_id`, and the `ArtifactStore` protocol.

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
* R1/R2 (budget, provider) are still open, and they now block M1 itself.
* The pilot's sealed source has a single copy on this machine (see above).
* Real models may drive the loop differently from scripts: malformed tool calls, rationale omissions, long outputs.
  The pilot will show whether the `LoopSettings` limits need tuning before any experiment.
