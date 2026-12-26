# EvoLoop

Research platform for **REPO: Recursive Experience-to-Policy Optimization**. It tests whether a coding agent that
learns *which improvement strategies work* (using a contextual bandit over verified outcomes) outperforms agents that
use fixed reflection, experience learning, or non-adaptive evolution.

Status: **Milestone 0** (specification and contracts). No experiment has been run, and no results exist yet.

* Design documents: [docs/](docs/README.md)
* Implementation plan and milestone status: [docs/implementation-plan.md](docs/implementation-plan.md)

## Development

Requires Python 3.12/3.13 managed by [uv](https://docs.astral.sh/uv/). Docker, Postgres and API keys are not needed
for Milestone 0.

```bash
uv sync                                   # create .venv with dev tools
uv run pytest                             # unit tests (M0 acceptance tests)
uv run ruff check . && uv run ruff format --check .
uv run mypy                               # strict, src/ only
uv run lint-imports                       # module-boundary contracts
uv run python -m evoloop.contracts.schema_export          # regenerate schemas/
uv run python -m evoloop.contracts.schema_export --check  # verify committed schemas
```

Or run every gate at once: `uv run python scripts/check.py`.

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
