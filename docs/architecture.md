# EvoLoop Architecture (v0.1 draft)

## 1. Design stance

EvoLoop is an **experimental apparatus**, not a product. The architecture is shaped by three requirements that override
convenience:

1. **Identical execution conditions.** The thing that solves tasks (the runtime) must be the same code for every
   baseline and every generation. Only *data* may differ: the harness bundle, memory contents, and the skill library.
2. **No evaluation leakage.** The components that learn must be unable to read selection- or test-split evidence,
   hidden tests or reference solutions. This is enforced structurally (DB roles, mounts, types), not by convention.
3. **Every improvement is a hypothesis.** A change counts only when the evaluation plane verifies it against its parent
   under paired, identical conditions. LLM self-assessment never feeds promotion or reward.

## 2. Three planes

```
+--------------------------------------------------------------------------------------+
|                   EXPERIMENT MANAGER (I)  config -> run plan, seeds, budgets          |
+--------------------------------------------------------------------------------------+
        | train tasks                                         | evaluation requests
        v                                                     v
+-----------------------------+   trajectories   +-----------------------------------+
| EXECUTION PLANE             | ---------------> | LEARNING PLANE                    |
|  A Agent Runtime            |                  |  C Experience Analyzer            |
|    - provider router        |   MemoryView     |  D Memory (4 types) + Consolidator|
|    - tool registry          | <--------------- |  F REPO meta-learner              |
|    - sandbox driver(Docker) |   HarnessBundle  |  E Evolution Engine               |
|  B Trajectory Collector     | <--------------- |                                   |
+-----------------------------+                  +-----------------------------------+
        ^                                              | Candidate        ^
        | same runtime, fresh sandboxes                v                  | VerifiedReward
+--------------------------------------------------------------------------------------+
| EVALUATION PLANE (sealed)                                                             |
|  G Evaluation Engine: paired runs, grader container (hidden tests, regression tests,  |
|    ruff, mypy, security scan) -> TaskEvaluation evidence -> EvaluationComparison       |
|  H Agent Version Registry: immutable versions, lineage, promotion gate, rollback      |
+--------------------------------------------------------------------------------------+
        |
        v
  J API + Dashboard (read-mostly; approval queue is the only write path for humans)
```

* **Execution plane** knows nothing about learning. Input `(TaskSpec, HarnessBundle, MemoryView, ExecutionLimits)`,
  output a `Trajectory`. It is used both for training runs and evaluation runs.
* **Learning plane** reads only *train-split* trajectories (including their graded outcomes — that is the experience
  signal) and its own memory. It writes knowledge, skills, candidates and policy updates.
* **Evaluation plane** owns benchmark data, hidden tests, grading and promotion. It gives the learning plane exactly one
  thing back: a `VerifiedReward` (a scalar plus coarse aggregates, linked to immutable evaluation record IDs).

## 3. Key decisions (full text in `adr/`)

| ADR | Decision | Why |
|---|---|---|
| 001 | **Harness-as-data.** An `AgentVersion` is an immutable, content-addressed `HarnessBundle` (instructions, planning policy, tool policy, retrieval policy, workflow config, skill-library snapshot). Model routing and limits are experiment conditions, not bundle fields (ADR-011). The runtime is fixed code that interprets it. | Evolution can only change approved components; diffs are reviewable; identical runtime code across all experiments. |
| 002 | **Skills are declarative procedures** (trigger, input schema, steps that call existing tools, expected outcome). They are not Python executed in the runtime. | "Generated code never executes in the production runtime." Skills run only through the sandboxed tool layer. |
| 003 | **Three-way split**: `train` / `selection` / `test`, disjoint by repository; a family-held-out slice inside `test`. | Reward and promotion use `selection`; `test` is sealed and only used for reporting. Avoids reporting on data the selection loop overfitted. |
| 004 | **Sealed evaluation store**: separate Postgres schema plus a DB role the learning plane cannot read; hidden tests are never mounted into agent containers. | Leakage prevention is enforced by structure. |
| 005 | **Explicit state machine** for the agent loop. LangGraph is deferred until a workflow genuinely needs a graph. | Determinism, simple trajectory capture, one fewer dependency in the control path. |
| 006 | **No Redis in v1.** asyncio plus a Postgres job table (`FOR UPDATE SKIP LOCKED`). | One machine, low concurrency (2–3 sandboxes). Revisit if we move to a multi-host cluster. |
| 007 | **Local, pinned embeddings** (fastembed / `bge-small-en-v1.5` ONNX on CPU). | Deterministic, free, and independent of the frozen task model. |
| 008 | **Git-backed harness store.** One branch per candidate in `var/harness-store`; task repos are materialised from pinned commits via worktrees. | Meets the "Git-based candidate branches" requirement. The content hash remains the primary identity. |
| 009 | **OpenTelemetry first**, with Langfuse as an optional exporter. | Observability must not be a runtime dependency. |
| 010 | **Python 3.12 or 3.13 pinned via uv**, not the system 3.14. | Wheel availability for asyncpg, qdrant-client and onnxruntime. |

## 4. Modules

Dependency rule: every module depends only on `evoloop.contracts` and on interfaces of the modules listed in its
"uses" column. This is enforced with `import-linter` in CI. In particular, `runtime` must not import any learning
module, and `analysis`, `memory`, `evolution` and `meta` must not import `evaluation.sealed`.

| Module | Responsibility | Uses |
|---|---|---|
| A `runtime` | Agent loop, provider router, tools, sandbox driver, budget guard | contracts, trajectory (EventSink) |
| B `trajectory` | Event sink, persistence, artifact store, retrieval | contracts, db |
| C `analysis` | Deterministic extractors, environment-fault detector, LLM classifier, similarity, pattern detection | trajectory (read), memory |
| D `memory` | Episodic, semantic, procedural and improvement stores; retrieval; dedup; supersession; consolidation pipeline | contracts, db, vector |
| E `evolution` | Candidate generation (`HarnessPatch`), risk classification, archive, parent selection | memory, registry (read) |
| F `meta` (REPO) | Learning-context features, strategy selection, policy update, checkpoints | memory (improvement), contracts |
| G `evaluation` | Paired evaluation, grader, statistics, `VerifiedReward` construction | runtime, registry, sealed store |
| H `registry` | Immutable agent versions, lineage, promotion gate, active pointers, rollback | db |
| I `experiments` | Config loading, fairness invariants, orchestration, export | all public interfaces |
| J `api` / `dashboard` | REST + SSE, auth, approval queue, research views | read models |

### 4.1 Interfaces (indicative; finalised as Protocols in M0)

```python
class ModelProvider(Protocol):
    async def complete(self, req: ChatRequest) -> ChatResponse: ...  # ChatResponse carries Usage + latency


class AgentRuntime(Protocol):
    async def run(
        self,
        task: TaskSpec,
        harness: HarnessBundle,
        memory: MemoryView,
        limits: ExecutionLimits,
        sink: EventSink,
        seed: int,
    ) -> RunResult: ...


class EventSink(Protocol):
    async def emit(self, event: TrajectoryEvent) -> None: ...
    async def finalize(self, outcome: RunOutcome) -> TrajectoryRef: ...


class ExperienceAnalyzer(Protocol):
    async def analyze(self, traj: TrajectoryRef) -> list[Experience]: ...


class MemoryStore(Protocol):
    async def retrieve(self, q: RetrievalQuery) -> RetrievalResult: ...  # always logged as an event
    async def upsert(self, item: MemoryItem, provenance: list[ProvenanceRef]) -> MemoryItemRef: ...


class CandidateGenerator(Protocol):
    async def propose(
        self, parent: AgentVersionRef, strategy: StrategyArm, ctx: LearningContext
    ) -> list[Candidate]: ...


class StrategySelector(Protocol):  # REPO
    def select(self, ctx: LearningContext) -> StrategyChoice: ...
    def update(self, choice: StrategyChoiceRef, reward: VerifiedReward) -> LearningPolicyRef: ...


class Evaluator(Protocol):
    async def compare(self, req: EvaluationRequest) -> EvaluationComparison: ...


class Registry(Protocol):
    def register(self, bundle: HarnessBundle, parent: AgentVersionRef | None) -> AgentVersionRef: ...
    def promote(self, candidate: CandidateRef, comparison: EvaluationComparisonRef) -> Promotion: ...
    def rollback(self, pointer: ActivePointerRef, to: AgentVersionRef, reason: str) -> Promotion: ...
```

`VerifiedReward` can only be constructed inside `evaluation` (a module-private factory, checked by a test). It carries
the IDs of the `EvaluationComparison` it derives from, so a reward can never come from a predicted improvement.

### 4.2 A — Agent runtime

* **Loop phases** (a state machine interpreting `WorkflowConfig`): `orient → retrieve → plan → act/observe* → verify →
  finish`, with optional `reflect` on failed verification. Each phase's prompts, budgets and on/off flags come from the
  harness bundle.
* **Tools** (each a typed schema; all execute inside the sandbox): `list_dir`, `read_file`, `search` (ripgrep),
  `apply_edit` (search/replace with validation), `write_file`, `run_command` (policy-checked), `run_tests` (visible tests
  only), `git_status`, `git_diff`, `invoke_skill`, `finish`.
* **Rationale capture**: every tool call schema has a required `rationale` field (one or two sentences). We store that,
  not chain-of-thought. Provider "reasoning" content is dropped and only its token count is kept.
* **Provider router**: `workload → ModelConfig` for `coder`, `analyzer`, `skill_extractor`, `improver` and
  `meta_worker`. Implementations: `OpenAICompatibleProvider` (covers OpenAI, vLLM, OpenRouter, Together and Ollama's
  `/v1`), `FakeProvider` (scripted, deterministic), and `ReplayProvider` (replays recorded responses for exact
  reproduction of a trajectory).
* **Cost accounting**: a versioned pricing table, with per-call `Usage{prompt, completion, cached, reasoning}`, latency
  and `cost_usd`. Sandbox wall-time is tracked separately.
* **Budget guard**: max steps, tokens, wall-clock and USD per run. Exceeding any limit produces the outcome
  `budget_exceeded`, which is not graded as success.

### 4.3 B — Trajectory collector

Append-only events `(trajectory_id, seq)` with a discriminated-union payload (see data-model.md §3). Large payloads
(tool output, diffs, file snapshots) go to a content-addressed artifact store (`sha256`, local FS with an
S3-compatible interface later); events hold references. A finalised trajectory is immutable (DB trigger). Secrets are
redacted at the sink: known key patterns plus the exact values of configured secrets.

### 4.4 C — Experience analyzer

1. **Deterministic extractors**: parsed pytest failures, exit codes, repeated identical tool calls, edit/revert
   oscillation, unread files that were edited, tests never run before `finish`, budget exhaustion, files touched.
2. **Attribution gate**: sandbox or provider errors, timeouts outside agent control and non-deterministic test
   behaviour are classified as `environment`. Task specs flagged as under-specified are classified as `ambiguous_task`.
   Both are excluded from "model failure" statistics.
3. **LLM classifier** (structured output against a fixed taxonomy). It must cite event IDs. Citations are validated:
   events must exist and be of a plausible type, otherwise confidence is capped. It produces category, root-cause
   hypothesis, alternatives, confidence and a candidate lesson.
4. **Similarity**: retrieves prior experiences (embedding plus category filter).
5. **Pattern detection**: a recurring pattern is a cluster with ≥ k members across ≥ 2 distinct tasks.

Status lifecycle: `hypothesis → supported | refuted`. Only an evaluation outcome can change the status, for example
when a candidate targeting that pattern is promoted.

### 4.5 D — Memory and consolidation

All memory items share a base: `id, lineage_id, version, status (active|superseded|expired|deprecated), confidence,
provenance[], created_by, valid_from/valid_to`. Postgres is authoritative. Qdrant holds one collection per memory type,
with filterable payload fields mirrored. Retrieval is hybrid (vector plus metadata filters, with optional BM25 via
Postgres full-text search) and every retrieval is logged so we can compute KU and retrieval quality.

Consolidation pipeline: `trajectory → experience → cluster → pattern → knowledge item → skill candidate → skill trial →
procedural memory`. A **skill trial** runs paired with/without-skill episodes on *train-split* tasks that match the
trigger and are disjoint from the tasks the skill was mined from. Skill states: `proposed → in_trial → validated |
rejected`, then `deprecated | rolled_back`.

### 4.6 E — Evolution engine

* **Candidate** = parent version plus a typed `HarnessPatch` (a restricted JSON patch over allow-listed paths of the
  `HarnessSchema`, with per-field size limits) and the required metadata (target category, supporting experiences,
  expected benefit/cost, risks, evaluation plan).
* **Risk classifier** (deterministic, `evolution/patching.py`): patches that touch `/tools/permissions` (the command
  allowlist) or `/tools/enabled` are `high` and go to the human approval queue before evaluation. `/instructions/system`,
  `/workflow` and `/skills` are `medium`. Everything else is `low`. Execution limits and model routing are not
  addressable at all (ADR-011): any path outside the strategy allow-lists is rejected and classified `high`.
* **Archive**: all candidates are kept, including rejected ones. Parent selection is configurable: `best`,
  `tournament`, or archive sampling ∝ score × 1/(1+n_children), which keeps stepping-stone lineages alive.
* Each candidate bundle is committed to its own branch in the harness store, and its commit hash is recorded.

### 4.7 F — REPO meta-learner

See research-methodology.md §6. Strategy arms map to candidate-generator modes (episodic retrieval, semantic
consolidation, skill extraction, planning-policy edit, tool-policy edit, workflow edit, retrieval-policy edit). Policy
state is versioned independently (`LearningPolicy`), checkpointed after every update, and can be rolled back.

### 4.8 G — Evaluation engine

1. `EvaluationRequest(candidate, parent, split=selection, task_ids, seeds, repeats)`.
2. Paired runs: same tasks, seeds, limits, image digests and model configs. Runs are interleaved (parent/child
   alternating) to cancel time-varying provider effects.
3. **Grader container** (separate, fresh): apply the final patch to a pristine repo, then run hidden tests, the repo's
   regression tests, `ruff`, `mypy` (when the repo is typed), a security scan (bandit), and the trajectory command audit.
4. Output: a `TaskEvaluation` per (task, repeat) with structured evidence, plus an `EvaluationComparison` with paired
   statistics. Both are immutable.
5. The promotion gate (in H) applies a pre-registered rule (methodology §5.4).

### 4.9 H, I, J

* **Registry**: `agent_versions` rows are immutable (trigger). "Current version per experiment arm" is a separate
  pointer table with an audit log. Rollback moves the pointer and never mutates versions.
* **Experiment manager**: validates fairness invariants (methodology §3.2) before any run. It records the environment
  manifest (code commit, `uv.lock` hash, image digests, model IDs as returned by the provider, pricing version,
  benchmark manifest hash) and exports JSONL bundles.
* **API** (`evoloop.api`, ADR-029): FastAPI with Pydantic schemas, cursor pagination, filter params, RFC 7807 errors,
  a single-user token, loopback only, and SSE for live runs. It reads with a read-only connection, withholds test results
  of unfinished studies, never serves hidden-test output, and can write one thing: an approval decision.
* **Dashboard** (`dashboard/`): Next.js plus TypeScript plus Tailwind. Views: evolution, lineage, experience, memory,
  learning lab, experiments, execution and approvals. Every view has a real empty state
  and no seeded or fake metrics.

## 5. One learning generation (B4)

1. Experiment manager samples a batch of train tasks and runs the active version, collecting trajectories.
2. The grader scores the train runs. Train outcomes are visible to the learner.
3. The analyzer produces experiences, and the memory layer updates the episodic store and runs consolidation.
4. REPO builds `LearningContext` features from memory and improvement history.
5. REPO selects a strategy arm. The decision, scores and propensity are logged.
6. The evolution engine proposes N candidates using that strategy, parent selection and the risk classifier. High-risk
   candidates wait in the approval queue.
7. The evaluation engine runs a paired comparison on the selection split (screening subset first, then the full
   selection set).
8. The promotion gate promotes the candidate or rejects it. Either way the result is recorded as an
   `ImprovementEpisode`.
9. A `VerifiedReward` is computed from the comparison, REPO updates its policy, and a new `LearningPolicy` version is
   checkpointed.
10. At pre-registered checkpoints the experiment manager runs the **test split** with the active version. The learner
    never sees those results.

B0–B3 run the same loop with steps disabled or replaced (methodology §3.1). Every step is journaled, so an interrupted
experiment continues where it stopped (ADR-027).

## 6. Sandbox and security model

| Control | Mechanism |
|---|---|
| Isolation | One fresh container per run (`agent` image) and per grading (`grader` image). Images are pinned by digest. |
| Network | `--network none` for agent and grader containers. The orchestrator makes LLM calls outside the sandbox. |
| Filesystem | `--read-only` root, tmpfs `/tmp`, and a tmpfs `/workspace` (size-capped). The task repo is streamed in as a deterministic tar via `docker exec -i tar`, so there are no host bind mounts or volumes at all. File tools go through an in-container helper that resolves paths with `realpath` and refuses anything outside `/workspace` and any write into `.git`. The harness runs git with hooks and fsmonitor disabled. |
| Privileges | Non-root UID, `--cap-drop ALL`, `--security-opt no-new-privileges`, `--pids-limit 256`. |
| Resources | `--cpus 1 --memory 1g` (configurable, `SandboxSpec`), per-command `timeout -s KILL` inside the container plus a host-side deadline that destroys the sandbox, per-run wall-clock and step budgets (`BudgetGuard`), capped stdout and stderr. |
| Commands | Argument vectors only (no shell). Allowlist of executables (`python`, `pytest`, `ruff`, `mypy`, `git`, `rg`, `ls`, `cat`…). Shells and wrappers (`sh`, `bash`, `env`, `xargs`, `nohup`…) are denied, along with argument checks and deny patterns. A blocked command is a `policy_violation` event and never executes. Every command is audited as an event. |
| Processes | PID 1 is a small supervisor that reaps zombies. After every command the host signals it (`docker kill -s USR1`, which needs no new process in the container) to kill every other process, then waits via `docker top` until it is alone. A sandbox that cannot be reset is destroyed (ADR-014). |
| Secrets | API keys exist only in the orchestrator process and are never passed to containers. Redaction happens at the event sink. A safety test plants canary secrets and asserts they never appear in trajectories or artifacts. |
| Benchmark integrity | Hidden tests and reference solutions live in `benchmarks/sealed/`, mounted read-only into grader containers only. A sha256 manifest is verified before every evaluation, and a mismatch aborts the evaluation. |
| Evaluation criteria | Not part of `HarnessSchema`, so candidates cannot express a change to them. Promotion thresholds live in experiment config, which is frozen at experiment start (its config hash is checked at every gate). |
| Human approval | High-risk patches go to an approval queue in the dashboard. Decisions are written to the audit log. |
| Audit | Append-only `audit.audit_log` covering promotions, rollbacks, approvals, pointer moves and config freezes. |

Windows note: Docker Desktop runs on the WSL2 backend. Workspaces live in container tmpfs (not NTFS bind mounts) for
speed and to avoid permission quirks.

Every row above that concerns the agent sandbox is exercised against the real image by `tests/safety/` (M1). Removing
`--network none`, `--read-only`, or the privilege flags, or leaking an env var into the container, makes a safety test
fail; this was checked by mutation.

## 7. Repository layout

```
EvoLoop/
  pyproject.toml  uv.lock  .python-version  ruff.toml  mypy.ini  .importlinter
  docker-compose.yml               # postgres, qdrant (dev); redis absent by design
  docs/  docs/adr/
  src/evoloop/
    contracts/                     # Pydantic models + Protocols (the only shared dependency)
    runtime/{loop,providers,tools,sandbox,budget}/
    trajectory/
    analysis/
    memory/{episodic,semantic,procedural,improvement,consolidation}/
    evolution/
    meta/                          # REPO: features, bandits, policy store
    evaluation/{runner,grader,stats,sealed}/
    registry/
    experiments/
    db/{models,migrations}/        # SQLAlchemy 2.x + Alembic
    api/
    cli/                           # `evoloop run|eval|experiment|export`
  sandbox/images/{agent,grader}/Dockerfile
  benchmarks/
    evobench/{repos,tasks}/        # public part: task specs, visible tests
    sealed/                        # hidden tests, reference solutions (gitignored + separate store)
  configs/{experiments,models,pricing}/
  dashboard/                       # Next.js app
  tests/{unit,integration,safety}/
  var/                             # artifacts, harness-store git repo, exports (gitignored)
```
