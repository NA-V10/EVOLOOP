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
