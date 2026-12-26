# EvoLoop

Research platform for **REPO: Recursive Experience-to-Policy Optimization**. It tests whether a coding agent that
learns *which improvement strategies work* (using a contextual bandit over verified outcomes) outperforms agents that
use fixed reflection, experience learning, or non-adaptive evolution.

Status: **Milestone 2** (persistence) in progress; Milestones 0 and 1 are complete. No experiment has been run, and no
results exist yet.

* Design documents: [docs/](docs/README.md)
* Implementation plan and milestone status: [docs/implementation-plan.md](docs/implementation-plan.md)

## Development

Requires Python 3.12/3.13 managed by [uv](https://docs.astral.sh/uv/). Sandbox runs need Docker; persistence needs
Postgres (run in Docker). Secrets live only in a gitignored `.env`: copy `.env.example` and fill it in.

```bash
uv sync                                   # create .venv with dev tools
uv run python scripts/check.py            # every gate: ruff, format, mypy --strict, import-linter, schemas, pytest
```

Tests that need Docker or Postgres are marked `docker` / `postgres` and skip cleanly when either is unavailable.
Postgres tests create and drop their own databases; they never touch the development database.

**Database** (Postgres 16, `docker-compose.yml`, listening on 127.0.0.1 only):

```bash
docker compose up -d postgres             # credentials from .env (EVOLOOP_PG_*)
uv run evoloop db upgrade                 # migrate (owner account)
uv run evoloop db roles                   # logins for evoloop_learner / evoloop_eval (passwords from .env)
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

## Layout

```
src/evoloop/contracts/    Pydantic data contracts + Protocols (leaf layer)
src/evoloop/evolution/    HarnessPatch validation, strategy path allow-lists, risk table
src/evoloop/evaluation/   VerifiedReward factory (only issuer of rewards); sealed/ store types
src/evoloop/metrics/      Research metrics as pure functions
src/evoloop/experiments/  Config catalog/resolution, fairness checker
src/evoloop/benchmark/    Repository-disjoint split assigner
src/evoloop/runtime/      Providers (FakeProvider in M0)
configs/                  Harness v0, model configs, example B0-B4 experiment configs
benchmarks/evobench/      Public benchmark manifests (sealed material is never committed)
schemas/                  Generated JSON Schemas (checked in CI)
tests/                    unit / integration / safety
```
