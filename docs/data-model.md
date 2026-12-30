# Database Schema and Data Contracts (v0.1 draft)

PostgreSQL 16, SQLAlchemy 2.x (typed, async via asyncpg), Alembic. Primary keys are UUIDv7 (time-ordered). Timestamps
are `timestamptz`. JSON columns are `jsonb`, validated by the Pydantic contract named in the column comment.

## 1. Schemas and access roles

| Postgres schema | Contents | `evoloop_learner` role | `evoloop_eval` role |
|---|---|---|---|
| `core` | agents, versions, trajectories (train runs), experiences, memory, candidates, policies | read/write | read |
| `sealed` | sealed task refs, selection- and test-split trajectories and task evaluations, comparisons | **no access** | read/write |
| `audit` | append-only audit log | insert only | insert only |

The learning plane connects as `evoloop_learner`. It gets rewards through `core.verified_rewards`, which the evaluation
plane writes. A safety test asserts that `evoloop_learner` gets a permission error on every `sealed` table.

## 2. Tables

Immutability: tables marked **(I)** have a trigger that rejects `UPDATE`/`DELETE`. Status changes go into separate
event tables.

**Implemented so far (M2):** the trajectory, artifact, registry and audit tables, in `core` and `sealed`
(`src/evoloop/db/tables.py`, migration `0001_m2`). Where the implementation departs from this draft (no `agent_id`
on versions, a join table instead of `model_config_ids[]`, extra trajectory columns, sealed copies of the event and
artifact tables, and tables deferred to later milestones) is listed in ADR-020.

### Benchmark and tasks
* **benchmark_versions (I)**: `id, name, version, manifest_sha256, task_count, frozen_at, notes`
* **repositories (I)**: `id, benchmark_version_id, name, origin_url, commit_sha, license, test_cmd`
* **tasks (I)**: `id, benchmark_version_id, repository_id, family, split{train,selection,test}, slice{default,family_heldout}, difficulty, spec_md, visible_tests_ref, base_commit, tags[]`
* **sealed.task_secrets (I)**: `task_id, hidden_tests_ref, reference_patch_ref, sha256`

### Agents, versions, lineage
* **agents**: `id, name, description, experiment_id NULL`
* **model_configs (I)**: `id, content_hash UNIQUE, workload, provider, model_id, params jsonb, pricing_version`
* **agent_versions (I)**: `id, agent_id, content_hash UNIQUE, harness_schema_version, harness_bundle jsonb (HarnessBundle), git_commit, skill_snapshot_id, origin{seed,evolution,manual,rollback}, generation, created_at`
* **agent_lineage (I)**: `parent_version_id, child_version_id, candidate_id NULL, relation{mutation,manual,rollback}`
* **active_pointers**: `experiment_id, agent_id, version_id, updated_at`. Mutable, and every change is mirrored to the audit log.

### Trajectories
* **trajectories**: `id, task_id, agent_version_id, learning_policy_id NULL, model_config_ids[], memory_snapshot_id, experiment_id, purpose{train,skill_trial,selection_eval,test_eval}, seed, repeat_idx, repo_meta jsonb, limits jsonb, started_at, ended_at, outcome{finished,agent_error,env_error,budget_exceeded,safety_stop} (termination reason only; pass/fail lives in task_evaluations.passed, ADR-012), final_patch_ref, tokens_prompt, tokens_completion, tokens_cached, cost_usd, wall_ms, sandbox_ms, finalized bool`. Finalised rows are immutable. `selection_eval` and `test_eval` rows live in `sealed.trajectories`, which has the same shape.
* **trajectory_events (I)**: `trajectory_id, seq, type, ts, summary, payload jsonb (TrajectoryEvent), artifact_refs[]`, PK `(trajectory_id, seq)`
* **artifacts (I)**: `sha256 PK, size, media_type, storage_uri`
* **memory_snapshots (I)**: `id, items_hash, item_version_ids[]`. Records exactly what memory a run could see.

### Experience and memory
*As built in M3 (migration `0002_m3`): one versioned `memory_items` table for the four types, `cluster_members`,
`memory_snapshot_items`; see the deviations in ADR-022.*

* **experiences**: `id, trajectory_id, kind{failure,success,inefficiency}, category, attribution{model,environment,ambiguous_task}, evidence_event_seqs[], root_cause_hypothesis, alternatives jsonb, confidence, lesson, status{hypothesis,supported,refuted}, analyzer_model_config_id, cluster_id NULL`
* **experience_clusters**: `id, category, centroid_ref, member_count, distinct_tasks, first_seen, last_seen`
* **knowledge_items**: `id, lineage_id, version, statement, applicability jsonb, confidence, status{active,superseded,expired,deprecated}, supersedes_id, expires_at, created_by`
* **skills**: `id, lineage_id, version, name, description, trigger jsonb, input_schema jsonb, steps jsonb, expected_outcome, limitations, validation_status{proposed,in_trial,validated,rejected,deprecated,rolled_back}, trial_id NULL`
* **skill_trials (I)**: `id, skill_id, task_ids[], with_run_ids[], without_run_ids[], paired_diff, ci_low, ci_high, decision`
* **skill_snapshots (I)**: `id, skill_version_ids[], hash`
* **provenance_links (I)**: `item_type, item_id, source_type{trajectory,experience,cluster,knowledge,skill,candidate}, source_id, relation{derived_from,supports,contradicts}`
* **retrieval_logs (I)**: `id, trajectory_id, query, memory_types[], filters jsonb, returned_ids[], scores[], used_ids[]`. Used to compute KU and retrieval quality.
* Qdrant collections `episodic`, `semantic`, `procedural` and `improvement` hold the vectors. Payloads mirror `id, version, status, category, family, repo_id`. Postgres is authoritative, and a reindex job can rebuild Qdrant from Postgres.

### Evolution and meta-learning
* **learning_policies (I)**: `id, family, version, parent_id, algorithm{uniform,lin_ts,lin_ucb,non_contextual_ts}, hyperparams jsonb, feature_spec_hash, state_ref, state_hash`
* **strategy_choices (I)**: `id, learning_policy_id, experiment_id, generation, context jsonb (LearningContext), arm, arm_scores jsonb, propensity, rng_state`
* **candidates**: `id, choice_id, parent_version_id, child_version_id, strategy, patch jsonb (HarnessPatch), modification_description, target_failure_category, supporting_experience_ids[], expected_benefit, expected_cost, regression_risks, evaluation_plan jsonb, risk_level{low,medium,high}, approval_state{not_required,pending,approved,denied}, status{proposed,awaiting_approval,screening,confirming,promoted,rejected,invalid}`
* **improvement_episodes (I)**: `id, experiment_id, generation, choice_id, candidate_ids[], promoted_candidate_id NULL, cost_usd, reward, reward_components jsonb, transfer jsonb`. This is improvement memory and links to the verified reward.
* **core.verified_rewards (I)**: `id, choice_id, comparison_ids[], reward, components jsonb, created_by='evaluation'`. Written only by the `evoloop_eval` role.

### Evaluation, experiments, promotion
* **sealed.benchmark_runs (I)**: `id, benchmark_version_id, split, agent_version_id, seeds[], repeats, purpose, env_manifest jsonb`
* **sealed.task_evaluations (I)**: `id, benchmark_run_id, task_id, repeat_idx, trajectory_id, passed, hidden_tests jsonb, regression_tests jsonb, static_analysis jsonb, security jsonb, attribution, evidence_ref`
* **sealed.evaluation_comparisons (I)**: `id, candidate_id, parent_run_id, child_run_id, stage{screen,confirm}, n_tasks, paired_diff, ci_low, ci_high, regression_rate, safety_violations, decision, rule_hash`
* **sealed.experiments (I)**: `id (<study>.<config name>), name, arm, seed, config_hash, config jsonb, plan_hash, plan jsonb (StudyPlan), environment jsonb (EnvironmentManifest)`. Written before the first run (ADR-027).
* **sealed.experiment_steps (I)**: `experiment_id, key, seq, payload jsonb`. The journal; the step `completed` closes it.
* **sealed.experiment_results (I)**: `id, experiment_id, generation, agent_version_hash, reused_from NULL, payload jsonb (CheckpointResult)`
* **promotions (I)**: `id, candidate_id NULL, from_version_id, to_version_id, kind{promote,reject,rollback,initialize,skills}, comparison_id NULL, criteria_snapshot jsonb, approved_by NULL, reason, ts`
* **jobs**: `id, kind, payload jsonb, state, attempts, locked_by, run_after`. A Postgres-backed queue.
* **audit.audit_log (I)**: `id, ts, actor, action, entity_type, entity_id, details jsonb`

Entity-name mapping to the spec: Agent → `agents`, AgentVersion → `agent_versions`, AgentLineage → `agent_lineage`,
Task, Trajectory, TrajectoryEvent, Experience and KnowledgeItem → same names, Skill → `skills`, ImprovementEpisode,
LearningPolicy, Candidate, Experiment, ExperimentResult and Promotion → same names, BenchmarkRun →
`sealed.benchmark_runs`.

## 3. Data contracts (`evoloop.contracts`, Pydantic v2, `frozen=True`, `extra="forbid"`)

Every contract has an exported JSON Schema (`schemas/*.json`, generated in CI) with a `schema_version`.

### HarnessBundle (the evolvable surface)

```python
class HarnessBundle(Contract):
    schema_version: Literal["harness/1"]
    instructions: Instructions  # system prompt sections, each ≤ N chars
    planning: PlanningPolicy  # plan required?, plan format, replan triggers, max plan steps
    tools: ToolPolicy  # enabled tools, per-tool guidance, ordering hints  (permissions = HIGH risk)
    retrieval: RetrievalPolicy  # memory types, k per type, filters, min score, injection format
    workflow: WorkflowConfig  # phase list, per-phase step budgets, reflect-on-failure, verify-before-finish
    skills: SkillLibraryRef  # skill_snapshot_id


# Model routing and execution limits are NOT bundle fields (ADR-011): they are experiment conditions in
# ExperimentConfig (models, limits), fairness-frozen, so no HarnessPatch can address them.

# content_hash = sha256(canonical_json(bundle))
```

### HarnessPatch

A list of `{op: replace|add|remove, path, value}` where `path` must match the `ALLOWED_PATHS` of the arm's strategy.
Values are validated by re-parsing the patched bundle. Paths outside `HarnessSchema` (for example evaluation settings)
are not addressable.

### TrajectoryEvent (discriminated on `type`)

`task_received`, `context_retrieved{retrieval_log_id, item_ids}`, `plan_created{steps[]}`,
`tool_selected{tool, rationale}`, `tool_invoked{call_id, args_ref}`,
`tool_response{call_id, exit_code, output_ref, truncated}`, `file_modified{path, diff_ref}`,
`test_executed{cmd, scope=visible}`, `test_result{passed, failed, errors, report_ref}`,
`error_encountered{source{agent,tool,sandbox,provider}, message}`, `recovery_attempted{strategy}`,
`model_call{workload, model_id, usage, latency_ms, cost_usd}`, `skill_invoked{skill_id, version}`,
`task_completed{outcome, final_patch_ref}`.

Common fields: `trajectory_id, seq, ts, summary (≤ 280 chars)`.

### Other contracts

`TaskSpec` (no sealed fields, by construction), `ExecutionLimits`, `ModelConfig`, `ChatRequest/ChatResponse/Usage`,
`ToolCall/ToolResult`, `Trajectory`, `RunResult`, `Experience`, `MemoryItem` variants, `RetrievalQuery/Result`, `Skill`,
`Candidate`, `LearningContext`, `StrategyChoice`, `EvaluationRequest`, `TaskEvaluation`, `EvaluationComparison`,
`VerifiedReward`, `MetricsSnapshot`, `ExperimentConfig` and `ExportRecord`.

## 4. Experiment configuration (YAML, validated by `ExperimentConfig`)

```yaml
schema_version: experiment/1
name: b4-repo-seed1
baseline: B4
seed: 1
benchmark: {name: evobench, version: "1.0.0", manifest_hash: "sha256:<hex>"}
initial_agent_version: "sha256:<content hash of configs/harness/v0.yaml>"
models: {coder: "sha256:<model config hash>", analyzer: "...", skill_extractor: "...", improver: "...", meta_worker: "..."}
limits: {max_steps: 40, max_tokens: 200000, wall_seconds: 600, max_usd: 0.50, command_timeout_seconds: 120}
budget: {learning_usd: 150.0, train_exposures: 600}
schedule: {generations: 12, train_batch: 50, candidates_per_choice: 2, test_checkpoints: [0, 4, 8, 12]}
promotion: {screen_tasks: 20, screen_reject_below: -0.05, delta_min: 0.03, noninferiority_margin: -0.02,
            max_regression_rate: 0.10, confirm_repeats: 2, ci_level: 0.90, bootstrap_resamples: 10000}
learning:                       # the ONLY block (with name, baseline, seed) permitted to differ between configs
  reflection: true
  memory: true
  consolidation: true
  evolution: true
  selector: {algorithm: lin_ts, feature_spec: repo-v1, prior_variance: 1.0, ridge: 1.0}
  reward: {lambda_cost: 0.02, lambda_regression: 0.5, lambda_safety: 1.0, aggregate: max, reference_cost_usd: 1.0}
```

Authoritative examples: `configs/experiments/examples/b0.yaml` to `b4.yaml`. Every hash in them resolves to a file
under `configs/` or `benchmarks/` (checked by a test). The numbers are placeholders to be set after the M1 budget
pilot and M8 calibration. They are not recommendations derived from data.

## 5. Export format

`evoloop experiment export --experiment <id>` writes `<out>/<id>/` with `manifest.json` (config, study plan, environment,
costs, deviations, reported model ids), one sorted `.jsonl` file per kind of record (agent versions, trajectories,
events, experiences, memory, skills and trials, candidates, policies, choices, rewards, promotions, benchmark runs,
evaluations, comparisons, results, steps) and an `artifacts/` subset (final patches, policy states). `SHA256SUMS` covers
all of them, and the same experiment always exports to the same bytes. Test-split hidden tests are never exported;
their output is referenced by hash only.
