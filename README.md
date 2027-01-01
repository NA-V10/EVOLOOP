<div align="center">

# EvoLoop

### Can a coding agent learn *how to improve itself*, and can we prove it?

A research platform for **REPO: Recursive Experience-to-Policy Optimization**

[![Checks](https://github.com/NA-V10/EVOLOOP/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NA-V10/EVOLOOP/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-2f6f5e.svg)](LICENSE)
![Python 3.12 and 3.13](https://img.shields.io/badge/python-3.12_%7C_3.13-2f6f5e.svg)
![Type checking: mypy strict](https://img.shields.io/badge/mypy-strict-2f6f5e.svg)
[![Tests](https://img.shields.io/badge/tests-1%2C046_passed-2f6f5e.svg)](#tests-and-verification)
[![Status: main study not run yet](https://img.shields.io/badge/main_study-not_run_yet-b7791f.svg)](#results-so-far)

[The idea](#the-idea) ·
[Architecture](#architecture) ·
[Method](#research-method) ·
[Results](#results-so-far) ·
[Tests](#tests-and-verification) ·
[Quick start](#quick-start) ·
[Articles](#articles-this-work-builds-on)

</div>

![EvoLoop dashboard, overview page](docs/images/dashboard-overview.png)

<sub>The dashboard, filled by **scripted agents** to test the software. The numbers in the screenshots are not research
results.</sub>

---

> [!IMPORTANT]
> **No learning effect has been measured yet.** The platform is built and tested, and a real model has been run on small pilots
> and difficulty checks. The main study, which would answer the research question, has not been run.

## The idea

Many agents improve by reflecting on mistakes, storing experience or rewriting their own prompts. Usually the *way* they improve
is fixed. EvoLoop asks one level higher:

> With the same frozen model and the same budget, does an agent that **learns which improvement strategies work** do better on
> unseen tasks than agents that use a fixed strategy or a random one?

After each round of work, the learner picks one of seven strategies, such as writing down a lesson, extracting a skill or
changing its plan. A separate evaluation system tests the changed agent against the old one. Only that verified outcome teaches the
learner what to pick next.

Three rules shape everything:

| Rule | What it means here |
|---|---|
| **Every improvement is a hypothesis** | A change counts only after paired runs against its parent. The agent's opinion of itself never counts. |
| **The learner cannot see the exam** | Hidden tests, reference solutions and final test results are blocked by database roles, containers and import rules, not by convention. |
| **Only data evolves** | An agent version is an immutable bundle of data. The code that runs it is the same for every version and every baseline. |

## Architecture

Three planes, separated so that the part that learns cannot influence or read the part that judges.

```mermaid
flowchart TB
    XM["<b>Experiment manager</b><br/>frozen plan · seeds · budgets · resume"]

    subgraph EXEC["Execution plane"]
        RT["Agent runtime<br/>state machine · tools · budget guard"]
        SB["Docker sandbox<br/>no network · read-only · non-root"]
        TR["Trajectory collector<br/>append-only events"]
        RT <--> SB
        RT --> TR
    end

    subgraph LEARN["Learning plane"]
        AN["Experience analyzer"]
        ME["Memory<br/>episodic · semantic · procedural · improvement"]
        RP["REPO meta-learner<br/>contextual bandit"]
        EV["Evolution engine<br/>typed patches · risk classes"]
        AN --> ME --> RP --> EV
    end

    subgraph EVAL["Evaluation plane (sealed)"]
        GR["Paired runs and grader<br/>hidden tests · regression · security scan"]
        GA["Promotion gate and registry<br/>lineage · rollback"]
        GR --> GA
    end

    XM --> EXEC
    XM --> EVAL
    TR -- "train runs only" --> AN
    ME -- "memory view" --> RT
    EV -- "candidate" --> GR
    GA -- "verified reward" --> RP
    GA -- "active version" --> RT
    GA --> UI["API and dashboard<br/>read-only, except approvals"]
```

### One learning generation

```mermaid
sequenceDiagram
    participant A as Agent
    participant L as Learner
    participant R as REPO policy
    participant E as Evaluation (sealed)
    participant H as Human

    A->>L: trajectories from train tasks
    L->>L: analyze failures, update memory
    L->>R: context features
    R->>L: chosen strategy (logged with its probability)
    L->>E: candidate = parent + typed patch
    opt high-risk patch
        E->>H: wait for approval
        H-->>E: approve or deny
    end
    E->>E: paired runs, candidate vs parent
    E->>E: promote or reject by a frozen rule
    E-->>R: verified reward
    R->>R: new immutable policy version
```

### Main parts

| Part | What it does | Code |
|---|---|---|
| Runtime | Agent loop, typed tools, hardened sandbox, model providers, budget limits | [`runtime/`](src/evoloop/runtime) |
| Trajectories | Append-only event log, secret redaction, exact replay | [`trajectory/`](src/evoloop/trajectory) |
| Analysis | Finds failure causes; faults of the environment are not blamed on the model | [`analysis/`](src/evoloop/analysis) |
| Memory | Four versioned stores, each item traceable to the runs it came from | [`memory/`](src/evoloop/memory) |
| Evolution | Patches on allow-listed paths, risk classes, an archive that keeps rejected candidates | [`evolution/`](src/evoloop/evolution) |
| REPO | Linear Thompson Sampling and LinUCB, policy versions that can be rolled back | [`meta/`](src/evoloop/meta) |
| Evaluation | Grading, paired statistics, promotion gate, the only source of rewards | [`evaluation/`](src/evoloop/evaluation) |
| Experiments | Frozen plans, crash-safe resume, exports, reports, reproducibility packages | [`experiments/`](src/evoloop/experiments) |
| Dashboard | Lineage, memory graph, learning lab, run debugger, approval queue | [`dashboard/`](dashboard) |

The stack is Python, PostgreSQL 16, Qdrant, Docker, FastAPI and Next.js. Details are in
[architecture.md](docs/architecture.md) and [data-model.md](docs/data-model.md). The reasons behind the design are in
[32 architecture decision records](docs/adr/README.md).

<table>
<tr>
<td width="50%"><img src="docs/images/dashboard-lineage.png" alt="Agent lineage view"></td>
<td width="50%"><img src="docs/images/dashboard-learning.png" alt="Learning lab view"></td>
</tr>
<tr>
<td align="center"><sub>Lineage: every version, promoted or rejected (scripted data)</sub></td>
<td align="center"><sub>Learning lab: what the policy chose and why (scripted data)</sub></td>
</tr>
</table>

## Research method

### Five agents, one difference at a time

| Agent | Reflection | Memory across tasks | Skills | Evolves | Picks its strategy by |
|---|:---:|:---:|:---:|:---:|---|
| **B0** Frozen | – | – | – | – | – |
| **B1** Reflection | ✓ | episodic | – | – | – |
| **B2** Experience | ✓ | ✓ | ✓ | – | – |
| **B3** Evolution | ✓ | ✓ | ✓ | ✓ | uniform random choice |
| **B4** EvoLoop / REPO | ✓ | ✓ | ✓ | ✓ | **contextual bandit** |

B3 and B4 differ only in how they pick a strategy, which isolates the contribution of meta-learning. Model, tools, limits, tasks
and learning budget must be identical, and a study that breaks this is refused before it starts.

### Hypotheses

| | Hypothesis | Compared |
|---|---|---|
| **H1** (primary) | REPO solves more unseen tasks than random strategy choice at the same learning cost | B4 vs B3 |
| **H2** | REPO improves more per dollar | B4 vs B3 and B2 |
| **H3** | The policy really learns: its choices come to depend on the context and its rewards rise | within B4 |
| **H4** (exploratory) | Later learning rounds benefit from earlier ones | B4 vs B3 |
| **Sanity check** | Learning helps at all; if not, the study stops here | B1 and B2 vs B0 |

### The learning rule

Each strategy $a$ has its own ridge regression over a small context vector $x$ (main failure type, how often it recurs, task
complexity, available knowledge, past reward and cost). Linear Thompson Sampling draws a plausible weight vector per strategy
and picks the best:

```math
\tilde\theta_a \sim \mathcal N\left(A_a^{-1} b_a,\ v^2 A_a^{-1}\right), \qquad a^* = \arg\max_a\ x^\top \tilde\theta_a
```

```math
A_a \leftarrow A_a + x x^\top, \qquad b_a \leftarrow b_a + r x
```

The reward can only be created by the evaluation plane. It is the paired gain minus cost, regressions and safety violations:

```math
r = \mathrm{clip}\left(\Delta P - \lambda_c \hat c - \lambda_r  \mathrm{RR} - \lambda_s \mathbb 1[\text{safety}],\ -1,\ 1\right)
```

### Safeguards against fooling ourselves

* **Three splits by repository.** The learner trains on `train`, candidates are judged on `selection`, and only the sealed `test`
  split is reported. No repository occurs in two splits.
* **Plans are committed first.** A study refuses to run until its plan is in git.
* **Blinding.** The dashboard withholds test results until every planned run is complete.
* **Two tests must agree.** A difference counts only if it holds over tasks *and* over learning runs, with Holm correction.
* **Anyone can recompute it.** A package holds the records, report and code. One command rebuilds every number without a database
  or an API key, and an audit looks for missing or altered records.

Metrics, statistics, ablations and threats to validity are in
[research-methodology.md](docs/research-methodology.md).

### EvoBench

A benchmark of small Python repositories written for this project. Each task has visible tests and hidden tests. The hidden
tests must fail on the starting code and pass on the reference solution, checked in a sandbox.

| Batch | Tasks | Repositories | Used for |
|---|---:|---:|---|
| [evobench-pilot](benchmarks/evobench-pilot) | 12 | 3 | testing the pipeline, never reported as a result |
| [evobench-hard](benchmarks/evobench-hard) | 20 | 5 | draft of EvoBench v1 |
| [evobench-medium](benchmarks/evobench-medium) | 20 | 5 | draft of EvoBench v1, somewhat easier |

Task families are bug fixes, features, test repair, type repair and refactoring. The goal is about 400 tasks.
**Hidden tests and reference solutions are not in this repository**, so that the benchmark stays usable. This also means that
outsiders can read the tasks but cannot grade them.

## Results so far

### With a real model

One model (`gpt-6-luna`) and the plain agent B0, one attempt per task, graded with the hidden tests:

| Check | Solved | 95% interval | Model cost |
|---|---:|---:|---:|
| Pilot | 10 of 12 | 55–95% | $0.021 |
| First batch, original agent | 8 of 20 | 22–61% | $0.091 |
| First batch, clearer instructions | 6 of 20 | 15–52% | $0.085 |
| First batch, strict tool format | 6 of 20 | 15–52% | $0.073 |
| Second batch (version 0.1.0), strict tool format | 12 of 20 | 39–78% | $0.045 |

* **The difficulty looks usable.** In the same setup, 18 of the 40 draft tasks were solved (45%). The target is 30–60%, where there is room
  to improve. One attempt per task makes this a rough estimate.
* **Visible tests are not enough.** In the last two checks, 21 of the 22 failed attempts had finished with all visible tests
  passing. Only the hidden tests exposed them.
* **A better format does not mean a better agent.** Putting the reason first and enforcing the tool format cut refused
  edits from 35% to 0 of 153. The number of solved tasks did not change.
* **B0, B1 and B2 ran end to end** in a 40-run pilot. All three solved 4 of 4 test tasks, so it shows that the pipeline works and
  nothing about learning.

### From simulations

These describe the *design* of the study under stated assumptions, not any agent
([`scripts/simulate_study.py`](scripts/simulate_study.py), free to run).

* **The planned statistics were wrong.** A permutation test over tasks alone would call equal agents different in 10–35% of
  studies. The second test, over learning runs, brings this to 5% or below.
* **Three seeds are too few.** To find a true gain of 10 points:

  | Design | Chance of finding it |
  |---|---:|
  | 3 seeds, 170 test tasks | 34% |
  | 5 seeds, 170 test tasks | 76% |
  | 8 seeds, 100 test tasks | 91% |

* **The bandit can fail to learn.** With the first settings and 12 rewards it was no better than random choice (regret ratio 1.01).
  With a tighter prior and 100 rewards, its regret fell to 37% of random choice's in the case with one clearly best strategy.

### What is not known yet

Whether REPO works. A full study of B0 to B4 needs more tasks and an estimated $57–486 in model fees. Null and negative results will
be reported like any other.

## Tests and verification

Last full run of the 990 Python tests: 1 January 2027, on the developer's machine, with none failed. On every push, GitHub
runs the code checks and the unit tests ([workflow](.github/workflows/ci.yml)); the integration, safety and browser tests run locally.

| Suite | Passed | What it covers |
|---|---:|---|
| Contracts and data formats | 340 | strict schemas, hashing, patch rules, generated inputs |
| Runtime and trajectories | 105 | agent loop, tools, providers, budgets, redaction, replay |
| Analysis and memory | 71 | failure attribution, clustering, retrieval |
| Evolution and REPO | 102 | patches, risk, bandits, policy versions |
| Evaluation, metrics and experiments | 118 | grading, statistics, fairness, resume, audit |
| Benchmarks, API, database and module rules | 50 | split and hash checks, API files, import boundaries |
| Integration | 189 | real PostgreSQL, Qdrant and Docker, attacks on the evaluator, full scripted studies |
| Safety | 15 | no network, no escape, fork bombs, no secrets in the container |
| Dashboard browser tests | 44 | every page in three layouts, accessibility, approvals (run on 31 December 2026) |
| Dashboard unit tests | 12 | formatting, charts and session code (run on 31 December 2026) |
| **Total** | **1,046** | |

Also checked: `ruff`, `mypy --strict`, 8 import rules that keep the planes apart, and generated schemas against the code.

**The tests are tested too.** Defences were switched off one at a time to confirm that a test notices:

| Target | Result |
|---|---|
| 75 defences of the experiment system | all noticed, after six tests were made more specific |
| 16 defences of the API and dashboard | all noticed |
| 24 kinds of forged or hidden study records | all found, after one check was added |
| A crash after every single step of an experiment | same result as without interruptions |
| A study packaged on Windows, recomputed in a clean Linux container | identical report (scripted data) |

### Security model

Code written by the agent is treated as hostile. It runs only in a fresh container with no network, a read-only root, no privileges, no host
folders and limits on memory, processes and time. Commands come from an allowlist and never pass through a shell. API
keys stay outside the container and are removed from logs. Changes to the agent's own permissions need human
approval, and its evaluation criteria cannot be changed by any patch. See
[architecture.md, section 6](docs/architecture.md#6-sandbox-and-security-model).

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Docker. No API key is needed for these steps.

```bash
git clone https://github.com/NA-V10/EVOLOOP.git
cd EVOLOOP
uv sync

# the study design simulations (about a minute)
uv run python scripts/simulate_study.py

# a scripted agent solves a toy task in the real sandbox
docker build -t evoloop/agent-sandbox:1 sandbox/images/agent
uv run evoloop run-task --task toy-ranges --model configs/models/fake-coder.yaml \
    --fake-script configs/fake-scripts/toy-ranges.yaml

# every check; tests that need a service that is not running are skipped
uv run python scripts/check.py
```

For the database, memory index, dashboard or a real model, copy `.env.example` to `.env` and fill it in. That file is ignored by
git. Real model calls cost money and stop at the limit you set in `EVOLOOP_BUDGET_USD`. All commands are in
[docs/usage.md](docs/usage.md).

## Project status

| Milestone | Status |
|---|---|
| M0–M7: contracts, runtime, storage, memory, baselines, evolution, evaluation, REPO | done |
| M8: main study | machinery done, 40 draft tasks written, **study not run** |
| M9: API and dashboard | built and tested, waiting for real study data |
| M10: reproducibility and technical report | package done, **report waits for the study** |

Each milestone has a report with its tests, limits and risks in
[implementation-plan.md](docs/implementation-plan.md).

### Known limits

* One model and one developer machine so far, and single attempts per task.
* The benchmark is small, synthetic and drafted with an AI model (Claude), which may favour models of the same family.
* A contextual bandit may get too few rewards in an affordable study to learn anything. This is the main research risk.

## Repository map

```
src/evoloop/    the platform (see "Main parts")
dashboard/      Next.js dashboard and its browser tests
benchmarks/     public part of EvoBench: tasks, manifests, splits
configs/        agents, models and example experiments B0 to B4
sandbox/        container images for agent runs and grading
schemas/        JSON Schemas generated from the contracts
scripts/        checks and design simulations
tests/          unit, integration and safety tests
docs/           design, method, decisions, risks, milestone reports
```

## Articles this work builds on

**Agents that learn from experience**

* Shinn et al. (2023). [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366).
  Reflection on failed attempts, the idea behind B1.
* Madaan et al. (2023). [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651).
  Improvement from the model's own feedback.
* Huang et al. (2023). [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798).
  Why self-assessment never decides anything here.
* Zhao et al. (2023). [ExpeL: LLM Agents Are Experiential Learners](https://arxiv.org/abs/2308.10144).
  Lessons gathered across tasks, close to B2.
* Wang et al. (2023). [Voyager: An Open-Ended Embodied Agent with Large Language Models](https://arxiv.org/abs/2305.16291).
  A growing skill library. Skills in EvoLoop are declarative and must pass a trial.
* Wang et al. (2024). [Agent Workflow Memory](https://arxiv.org/abs/2409.07429). Reusable workflows taken from past runs.
* Sumers et al. (2023). [Cognitive Architectures for Language Agents](https://arxiv.org/abs/2309.02427).
  The split into episodic, semantic and procedural memory.

**Agents that change themselves**

* Hu et al. (2024). [Automated Design of Agentic Systems](https://arxiv.org/abs/2408.08435). Searching over agent designs.
* Yin et al. (2024). [Gödel Agent](https://arxiv.org/abs/2410.04444). An agent that modifies its own logic.
* Zhang et al. (2025). [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954). Open-ended evolution of coding agents with an
  archive. EvoLoop lets only data evolve, not code, and studies how to choose the next change.
* Agrawal et al. (2025). [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457).
  Evolving prompts from reflection on runs.

**Coding agents and their evaluation**

* Yao et al. (2022). [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629).
* Jimenez et al. (2023). [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770)
* Yang et al. (2024). [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793).

**Bandits**

* Li et al. (2010). [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146).
  LinUCB, used for an ablation.
* Agrawal and Goyal (2012). [Thompson Sampling for Contextual Bandits with Linear Payoffs](https://arxiv.org/abs/1209.3352).
  The selector of B4.
* Russo et al. (2017). [A Tutorial on Thompson Sampling](https://arxiv.org/abs/1707.02038).

The notes describe how EvoLoop relates to each article. None of these works has been reproduced or compared against here.

## Citing and license

Use the "Cite this repository" button on GitHub, which reads [CITATION.cff](CITATION.cff).

Released under the [Apache License 2.0](LICENSE): you may use, change and share it, also commercially, if you keep the notices.
