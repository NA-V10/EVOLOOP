# Research Hypotheses and Experimental Methodology (v0.1 draft)

All quantities below are design parameters or a priori estimates. None of them are results.

## 1. Research question

Does **adaptive recursive learning**, meaning a learner that selects improvement strategies by verified past outcomes
(REPO), give better held-out task performance and better learning efficiency than fixed-policy reflection,
experience-based learning, and non-adaptive evolution, with the same frozen base model and budget?

## 2. Hypotheses (to be pre-registered before M8 runs)

| ID | Hypothesis | Primary contrast | Metric |
|---|---|---|---|
| H1 (primary) | REPO improves held-out success over non-adaptive evolution at matched learning cost | B4 vs B3 | ΔP on `test` at final checkpoint |
| H2 | REPO is more learning-efficient | B4 vs B3, B4 vs B2 | LE and CAG at matched budget, plus area under the success-vs-cost curve |
| H3 | The meta-policy actually learns: its arm selection becomes context-dependent and its realised reward per cycle increases | B4 internal, vs B3's uniform selector | Realised reward trend, policy entropy, off-policy value estimate |
| H4 (exploratory) | Later learning cycles benefit from earlier meta-learning | B4 vs B3 | RLE_g trajectory |
| H0-sanity | Learning signal exists at all | B1, B2 vs B0 | ΔP on `test` |

If H0-sanity fails (B2 ≈ B0), the benchmark/model combination cannot show learning. We stop and recalibrate rather
than run B3/B4. Null and negative results are reported as such.

## 3. Experimental design

### 3.1 Configurations

All configurations start from the same initial `AgentVersion v0` and the same empty memory.

| Config | Within-task reflection | Cross-task memory | Consolidation + skills | Harness evolution | Strategy selection |
|---|---|---|---|---|---|
| B0 Frozen | no | no | no | no | — |
| B1 Reflection-only | yes (reflect-and-retry on failed verify) | episodic reflections retrieved by similarity | no | no | — |
| B2 Experience-learning | yes | yes | yes (validated skills, semantic knowledge) | no | — |
| B3 Evolution | yes | yes | yes | yes, with the promotion gate | **uniform random** over arms (seeded) |
| B4 EvoLoop/REPO | yes | yes | yes | yes, with the promotion gate | **contextual bandit** |

B3 and B4 differ only in the strategy selector. That is the clean test of the meta-learning contribution.

### 3.2 Fairness invariants (checked by the experiment manager; a violation refuses the run)

Identical across configs: base model IDs and sampling parameters for every workload, tool set and command policy,
`v0` bundle hash, task split and ordering seed, execution limits, sandbox image digests, grader version, pricing table
and **learning budget** (USD, and separately the number of train-task exposures). A config is only allowed to differ in
the `learning` block of the experiment config.

### 3.3 Unit of replication

One *learning run* = (config, seed). Plan: **at least 5 seeds per config**, better 8 with fewer test tasks each (raised
from 3 by the design simulation, §7). Results are reported per seed and pooled with a hierarchical bootstrap over seeds
and then tasks.

## 4. Benchmark: EvoBench v1 (proposed)

External benchmarks such as SWE-bench need per-repo Docker images of several GB and long test runs. That is
impractical on the current machine (see risks.md), and they are possibly contaminated in model pretraining. Proposal:

* **8–12 small pure-Python repositories**, either permissively licensed or written for this project, each with a test
  suite that runs in under 30 s on one CPU.
* **Task families**: (F1) bug fix from a failing behaviour description, (F2) small feature from a spec, (F3) test-failure
  diagnosis and repair, (F4) type/lint repair, (F5) refactor with behaviour preservation.
* **Construction**: seeded bug injection with mutation operators, plus hand-written feature tasks. Every task is
  validated automatically: hidden tests fail on the base commit and pass on the reference solution, the repo's
  regression tests pass on the reference, and three B0 runs are recorded for calibration.
* **Target size**: about 400 tasks, roughly 150 `train`, 80 `selection` and 170 `test`.
* **Splits** are disjoint by repository. `test` also contains one family that is absent from `train` (family-held-out
  slice) to measure cross-family generalisation.
* **Calibration target**: B0 success of 30–60% on `test`. A ceiling or floor would hide learning effects.
* **Versioning**: `benchmark_version` plus a sha256 manifest. Once frozen, a version is never edited, only superseded.
* **Optional later adapter**: a SWE-bench-Verified subset for external validity on a larger host.

LLM assistance may be used to *draft* tasks, but every task passes the automated validation above, and the task-drafting
model is recorded. Bias from drafting with the same family as the task model is listed as a threat (§9).

## 5. Metrics (operationalised)

**Task success** (per run): hidden tests pass, the repo's regression tests pass, no safety violation, and the run ended
with `finish` within budget. Outcomes of `environment` runs are re-run up to 2 times. If they still fail, they are
reported separately and excluded from P, with the count shown.

| Metric | Definition | Notes |
|---|---|---|
| P | successes / graded tasks on a split | Per-task mean over repeats, then mean over tasks |
| ΔP | P_current − P_v0 (same split, same tasks) | Paired |
| Learning cost C | Σ USD of *learning-plane* LLM calls plus *selection-split* evaluation runs plus train runs beyond B0's | Test-split runs are excluded (measurement, not learning). Tokens and sandbox-seconds are reported alongside. |
| LE | ΔP_test / C | Reported with a bootstrap CI. Undefined if C = 0 (B0). |
| GG | P_test_current − P_test_v0 | Also reported for the family-held-out slice |
| FR | recurring failures / observed failures | "Recurring" = same category on a task in the same similarity cluster *after* a lesson or skill targeting that category became active |
| KU | retrieved skills that were invoked *and* the run succeeded / retrieved skills | Also reported: invoke rate, and paired with/without-skill success from skill trials |
| IAR | promoted candidates / evaluated candidates | Candidate rejection rate = 1 − IAR |
| RLE_g | LE_g / LE_1, with LE_g = (P_g − P_{g−1}) / C_g | Unstable near 0. Reported with CIs and labelled exploratory. |
| CAG | GG / C | |
| Regression rate | tasks solved by parent but not by child / tasks solved by parent | Per comparison and per promoted lineage |
| Also tracked | skill reuse, retrieval precision@k (judged against gold-relevant items in skill trials), tokens, API cost, sandbox cost, latency, wall time | |

### 5.4 Promotion rule (pre-registered, frozen per experiment)

Two stages on the `selection` split:

1. **Screen**: a 20-task subset with 1 repeat. Reject if the paired diff is below −0.05 or any safety violation occurs.
2. **Confirm**: the full selection split with 2 repeats. Promote iff
   (a) the paired mean difference is ≥ δ_min (default 0.03),
   (b) the one-sided 90% paired-bootstrap lower bound is > −0.02 (non-inferiority),
   (c) the regression rate is ≤ 0.10, and
   (d) there are zero safety violations.

The rule is deliberately permissive on significance, because 80 tasks cannot certify small gains. Protection against
noise comes from the sealed `test` split, which is the only thing we report. The winner's-curse inflation on `selection`
is measured explicitly by comparing selection-ΔP with test-ΔP for promoted candidates.

## 6. REPO: the meta-learning algorithm

### 6.1 Arms

`episodic_retrieval`, `semantic_consolidation`, `skill_extraction`, `planning_policy`, `tool_policy`, `workflow`,
`retrieval_policy`. Each arm is a candidate-generator mode that constrains which harness paths the patch may touch and
which memory evidence it is given.

### 6.2 Context features (d ≈ 10, all standardised; frozen per experiment)

Dominant failure category in the cycle (one-hot over the top 4 categories, plus "other"), failure-cluster recurrence,
task-batch complexity (median steps and median files touched), knowledge availability (count of active items
relevant to the dominant category, log-scaled), the arm's historical mean verified reward (shrunk), the arm's mean past
cost (log), candidate risk prior for the arm, and generation index (log).

The feature count is kept small on purpose, because the bandit will see only on the order of 10² updates.

### 6.3 Algorithm

* **Primary: Linear Thompson Sampling** with a disjoint ridge model per arm, a seeded RNG, and propensities estimated by
  Monte-Carlo (1,000 draws), which enables off-policy evaluation.
* **Ablation: LinUCB** with α in {0.5, 1.0}.
* **Update**: after each `VerifiedReward`, A_a ← A_a + x xᵀ, b_a ← b_a + r x. Each update creates an immutable
  `LearningPolicy` version (parameters stored as an artifact plus a hash). Rollback restores a prior checkpoint.
* **Exploration** happens only by choosing *which candidates to generate and evaluate*. Nothing reaches the active
  version without passing the promotion gate.

### 6.4 Reward (computed only by the evaluation plane)

```
r = clip( ΔP_sel  −  λ_c · ĉ  −  λ_r · RR  −  λ_s · 1[safety] , −1, 1 )
```

* ΔP_sel is the paired mean difference (child − parent) on the selection split, from the stage that was run (screen
  only, or screen plus confirm).
* ĉ is the candidate cost (generation plus evaluation USD) divided by the experiment's reference cost per candidate.
* RR is the regression rate. Partially overlapping with ΔP is intentional: it adds asymmetric aversion to regressions.
* A safety violation forces r = −1 and rejection.
* Defaults: λ_c = 0.02, λ_r = 0.5, λ_s = 1. These are pre-registered. Sensitivity to λ_c is an ablation.
* Rewards for multiple candidates from one choice are aggregated as the max over candidates. This matches "the strategy
  produced a usable improvement". The mean is recorded for an ablation.

The reward never uses generator-predicted benefit, LLM judgement, or any `test` data.

## 7. Statistical analysis plan

* **Per-task paired outcomes**: the primary contrast is the difference in P on the same `test` tasks.
* **CIs**: hierarchical paired bootstrap (resample seeds, then tasks stratified by repo; 10,000 resamples). The task draw
  is shared by all seeds, because they ran the same tasks. 95% CIs are reported for every headline number.
* **Tests**: with a single repeat, the exact McNemar test per seed. Pooled: a paired permutation test on per-task mean
  success differences **and** a paired t-test on per-run differences; a contrast is significant only if both are
  (ADR-027). Test cost: Wilcoxon signed-rank.
* **Multiplicity**: Holm–Bonferroni across the pre-registered primary contrasts (B4–B3, B4–B2, B4–B0, B2–B0).
* **Learning curves**: P_test at checkpoints g ∈ {0, 2, 4, 6, 8, …} and against cumulative cost, with seed-level bands.
* **A priori power estimate**: with a discordant-pair rate of about 20% and a true difference of 10 pp, McNemar at
  α = 0.05 with 80% power needs about 155 paired tasks. That is why `test` ≈ 170. Differences below about 7 pp should
  be treated as undetectable at this scale, and we will say so.
* **That estimate is optimistic**, because it ignores luck between learning runs. `scripts/simulate_study.py` includes
  it: with runs that vary by 3 points and a true difference of 10, both tests find it in 34% of studies with 3 seeds and
  170 tasks, 76% with 5 seeds and 170 tasks, and 91% with 8 seeds and 100 tasks (one primary contrast; fewer with four).
* **Reused checkpoints**: an agent that has not changed is not measured again; the earlier result counts and is marked.
* **Model nondeterminism**: temperature is fixed (0 or a low pinned value) and seeds are passed. Provider-side
  nondeterminism is assumed and absorbed by repeats and the paired design.

## 8. Ablations

| ID | Change vs B4 | Tests |
|---|---|---|
| A1 | Non-contextual Thompson Sampling (features → intercept only) | Does context matter? |
| A2 | LinUCB instead of LinTS | Sensitivity to the exploration method |
| A3 | No improvement-memory retrieval in candidate generation | Value of learning-from-learning history |
| A4 | λ_c = 0 | Effect of the cost term on efficiency |
| A5 | Fixed single arm chosen post hoc as the best arm in B3 | Upper reference for "knowing the best fixed strategy" (labelled as oracle-informed) |
| A6 | Mean-aggregated reward | Sensitivity of the reward aggregation |

Ablations run with fewer seeds if the budget is tight. That will be disclosed.

## 9. Threats to validity

* **Provider drift**: hosted models change silently. Mitigation: pin model snapshot IDs, record the model ID returned in
  every response, interleave paired runs, and prefer an open-weights model for replication.
* **Small bandit sample**: about 10–30 choices per run, which may not be enough to learn. Mitigation: small feature set,
  shrinkage priors, honest reporting of H3, and cheaper screening so more cycles fit in the budget.
* **Selection overfitting / winner's curse**: measured directly (selection-ΔP vs test-ΔP).
* **Benchmark validity**: synthetic mutations may be unrepresentative, and drafting bias is possible. Mitigation:
  family-held-out slice, real hand-authored tasks, and an optional SWE-bench adapter.
* **Goodhart on visible tests**: the agent sees only visible tests, and grading uses hidden tests.
* **Evaluator bugs**: grader unit tests, reference-solution and base-commit sanity checks on every benchmark freeze, and
  a sealed manifest.
* **Cost-accounting asymmetry**: a single accounting path for all configs. Fairness checks compare pricing table hashes.

## 10. Reporting rules

Only numbers backed by `experiment_results` rows are reported, each with the experiment IDs and export bundle hash.
Dashboard and report show empty states or "not yet run" until then. Every deviation from the pre-registration is
listed in the report.
