# EvoLoop

Research platform for **REPO: Recursive Experience-to-Policy Optimization**. It tests whether a coding agent that
learns *which improvement strategies work* (using a contextual bandit over verified outcomes) outperforms agents that
use fixed reflection, experience learning, or non-adaptive evolution.

Status: Milestones 0 to 7 are complete. Of Milestone 8, the offline part is done (experiment manager, exports, statistics,
on scripted agents). The API and dashboard of Milestone 9 are built, and so is the reproducibility package of Milestone 10.
No real experiment has been run, only a 40-run mechanics pilot: no learning effect has
been measured yet.

* Design documents: [docs/](docs/README.md)
* Implementation plan and milestone status: [docs/implementation-plan.md](docs/implementation-plan.md)

## Development

Requires Python 3.12/3.13 managed by [uv](https://docs.astral.sh/uv/). Sandbox runs need Docker; persistence needs
Postgres (run in Docker). Secrets live only in a gitignored `.env`: copy `.env.example` and fill it in.

```bash
uv sync                                   # create .venv with dev tools
uv run python scripts/check.py            # every gate: ruff, format, mypy --strict, import-linter, schemas, pytest
```

Tests that need Docker, Postgres or the Qdrant server are marked `docker` / `postgres` / `qdrant` and skip cleanly
when one is unavailable. Postgres tests create and drop their own databases, and Qdrant tests use their own collection
prefix; they never touch development data.

**Database** (Postgres 16, `docker-compose.yml`, listening on 127.0.0.1 only):

```bash
docker compose up -d postgres             # credentials from .env (EVOLOOP_PG_*)
uv run evoloop db upgrade                 # migrate (owner account)
uv run evoloop db roles                   # logins for evoloop_learner / evoloop_eval (passwords from .env)
docker compose up -d qdrant               # vector index (EVOLOOP_QDRANT_API_KEY from .env; 127.0.0.1 only)
```

**Analysis and memory** (train/skill-trial runs only; pilot runs are refused, ADR-017):

```bash
uv run evoloop analyze                    # unanalyzed runs -> experiences + episodic memory
uv run evoloop experiences stats          # failures/inefficiencies by category and attribution
uv run evoloop memory consolidate         # cluster; recurring patterns -> semantic knowledge (with provenance)
uv run evoloop memory search "re-run the visible tests" --type semantic   # every retrieval is logged
uv run evoloop memory snapshot            # freeze item versions; search --snapshot <id> retrieves from it only
uv run evoloop memory trace <item_id>     # provenance back to trajectories
uv run evoloop memory reindex             # rebuild Qdrant from Postgres
```

**Runs**:

```bash
uv run evoloop run-task --task toy-ranges --model configs/models/fake-coder.yaml \
    --fake-script configs/fake-scripts/toy-ranges.yaml --db      # store the trajectory in Postgres
uv run evoloop trajectories list --purpose pilot
uv run evoloop replay <trajectory_id>                             # re-run from the recording, compare events
uv run evoloop check-provider --model configs/models/openai-gpt-6-luna-coder.yaml   # real provider, one request
```

Real-provider commands need `EVOLOOP_BUDGET_USD`; total spend is capped by `var/spend/ledger.jsonl` (ADR-019).

**Sandbox images** (built once, with network access; containers from them never get any):

```bash
docker build -t evoloop/agent-sandbox:1 sandbox/images/agent     # agent runs
docker build -t evoloop/grader-sandbox:1 sandbox/images/grader   # grading: the agent image plus bandit (M6)
```

**Promotion gate** (M6, ADR-025; candidates are evaluated by the evaluation engine, never by a command that
trusts the candidate):

```bash
uv run evoloop pointer --experiment <id> --agent <name>          # the active version
uv run evoloop promotions --experiment <id>                      # promote / reject / rollback / initialize records
uv run evoloop rollback --experiment <id> --agent <name> --reason "..."   # operator login; to an ancestor only
```

**Dashboard** (M9, ADR-029; needs Node 22 or later). Set `EVOLOOP_API_TOKEN` in `.env` first, then in two terminals:

```bash
uv run evoloop api serve                                         # REST API on 127.0.0.1:58000
cd dashboard && npm ci && npm run build && npm start             # http://127.0.0.1:53000; sign in with the token
```

Checks: `uv run python scripts/check_dashboard.py` (types, lint, build, unit and browser tests). After an API change, run
`uv run evoloop api schema` and `npm run types`.

## Layout

```
src/evoloop/contracts/    Pydantic data contracts + Protocols (leaf layer)
src/evoloop/evolution/    HarnessPatch validation, strategy path allow-lists, risk table
src/evoloop/evaluation/   VerifiedReward factory (only issuer of rewards); sealed/ store types
src/evoloop/metrics/      Research metrics as pure functions
src/evoloop/experiments/  Fairness checker, experiment manager, journal, exports, study report
src/evoloop/benchmark/    Repository-disjoint split assigner
src/evoloop/runtime/      Agent loop, tools, sandbox, providers
src/evoloop/trajectory/   Trajectory sinks, Postgres store, replay comparison
src/evoloop/api/          REST API for the dashboard (reads, live streams, approval decisions)
src/evoloop/registry/     Versioned harness registry (Postgres)
src/evoloop/db/           Postgres tables, migrations, settings
src/evoloop/analysis/     Deterministic extractors, attribution gate, LLM classifier, experience store, clustering
src/evoloop/memory/       Memory store (versioned, provenance, snapshots, logged retrieval), Qdrant index, consolidation
configs/                  Harness v0, model configs, example B0-B4 experiment configs
benchmarks/evobench-*/    Public benchmark manifests (sealed material is never committed)
dashboard/                Next.js dashboard and its browser tests
schemas/                  Generated JSON Schemas (checked in CI)
tests/                    unit / integration / safety
```

**Meta-policy** (M7, ADR-026; it learns only from rewards the evaluation plane issued):

```bash
uv run evoloop policy show --experiment <id>                     # the current policy; --version N for an older one
uv run evoloop policy history --experiment <id>                  # initial, updates, rollbacks
uv run evoloop policy episodes --experiment <id>                 # choices, their candidates and verified rewards
uv run evoloop policy verify --experiment <id>                   # replay the chain, compare every state hash
uv run evoloop policy rollback --experiment <id> --to-version N --reason "..."   # operator login
```

**Experiments** (M8, ADR-027; a study is planned, committed, run, exported and then reported):

```bash
uv run evoloop experiment plan --name <study> --config b0.yaml --config b2.yaml --split <split> --out study.yaml
git add study.yaml && git commit                                 # `run` refuses a plan that is not committed
uv run evoloop experiment run --study study.yaml --config ... --split <split> --dry-run   # checks and worst-case cost
uv run evoloop experiment run --study study.yaml --config ... --split <split>             # COSTS MONEY; again = resume
uv run evoloop experiment export --experiment <study>.<config name>                       # a bundle with checksums
uv run evoloop experiment report --bundle var/exports/<id> --bundle ... --out <dir>       # from the bundles alone
uv run evoloop experiment package --bundle var/exports/<id> --bundle ... --out <dir>      # data, report and code, to share
uv run evoloop experiment verify --package <dir>                 # recompute all of it; no database, Docker or key
uv run python scripts/check_clean_machine.py --package <dir>     # the same in a new container, following REPRODUCE.md
uv run python scripts/simulate_study.py                          # design simulations: power, gate, exploration, cost
```
