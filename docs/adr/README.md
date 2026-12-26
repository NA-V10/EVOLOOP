# Architecture Decision Records

Status values: Proposed → Accepted / Rejected / Superseded.

* ADR-001 to ADR-010: **Accepted** (approved 2026-12-26, together with the plan and its spec deviations).
* ADR-011 to ADR-013: **Accepted** (made during M0 implementation, 2026-12-26; listed in the M0 report for review).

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
