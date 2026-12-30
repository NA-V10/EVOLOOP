# Environment, Technical Risks and Dependencies (v0.1 draft)

## 1. Environment inspection (2026-12-26)

| Item | Found | Implication |
|---|---|---|
| Repository | `e:\EvoLoop` is empty and not a git repo | Greenfield project; `git init` needed |
| CPU / RAM / GPU | Intel i3-1005G1 (2C/4T), 11.7 GB RAM, Intel UHD integrated graphics | No practical local LLM inference at experiment scale. RAM caps concurrency. |
| Python | 3.14.6 system; 3.13.16 uv-managed; `uv` not on PATH | Pin 3.12/3.13 via uv (ADR-010); install or expose uv |
| Docker | Docker Desktop 29.10.1 (WSL2), **daemon stopped** | Must be running for M1 and later |
| PostgreSQL / Qdrant / Redis | Not installed natively | Run Postgres and Qdrant via docker-compose. No Redis (ADR-006). |
| Ollama | 0.40.24 installed, **no models pulled** | Usable for smoke tests with a ≤ 3B model only |
| Model API keys | None set in the environment | **Blocking for M1 real runs.** A hosted OpenAI-compatible provider is needed. |
| Node / pnpm / npm | 24.16 / 12.3.4 / 11.13 | Fine for the Next.js dashboard |
| Disk | E: 640 GB free | Fine |

## 2. Risks

| # | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R1 | **Compute and budget.** One learning run is about 10³ agent runs. 5 configs × 3 seeds plus ablations is about 2–4·10⁴ runs. At roughly 50–150k tokens per run, that is on the order of 10⁹ tokens. | H | H | Use a cheap, capable, pinned coding model. Keep tasks small, use two-stage screening and early stopping. Do a budget dry-run in M1 to get the real tokens per run before fixing the M8 plan. |
| R2 | Local hardware is too weak for local models, and Docker Desktop plus Postgres plus Qdrant plus 2 sandboxes is about 6–8 GB | H | M | Hosted inference. Concurrency of 2. Qdrant memory limits. Optionally run experiments on a cloud VM later; the design is host-agnostic. |
| R3 | Hosted model drift breaks the "frozen model" assumption | M | H | Pin snapshot IDs, log the returned model ID per call, interleave paired runs, prefer an open-weights model served by a provider that pins weights. |
| R4 | **Learning effect too small to detect** (≤ 5 pp) at about 170 test tasks; luck between learning runs makes it worse | M | H | Design simulation (`scripts/simulate_study.py`): 5 to 8 seeds, not 3. Calibrate B0 to 30–60%. Report detectable-effect bounds honestly. |
| R5 | Bandit gets too few updates (about 10–30 per run) to learn | H | H | Small feature space, priors, more and cheaper cycles via screening, report H3 honestly. This is the central research risk. |
| R6 | Selection overfitting promotes noise | M | M | Sealed test split. Measure selection-to-test shrinkage. Non-inferiority rule. |
| R7 | Synthetic benchmark unrepresentative or contaminated | M | M | Hand-authored families, family-held-out slice, optional SWE-bench adapter |
| R8 | Sandbox escape or abuse by generated commands | L | H | Container hardening, allowlist, no network, safety test suite (M1) |
| R9 | Leakage via shared DB, artifacts or logs | M | H | Schema and role separation, sealed artifact bucket, leakage tests in CI |
| R10 | Docker on Windows: slow bind mounts, path issues | M | L | Volumes only, POSIX paths inside containers, CI on Linux |
| R11 | Scope creep: 10 modules plus dashboard | H | M | Strict milestone gates. The dashboard (M9) was built before real study data exist, so it was tested on a scripted study and the M4 pilot. |
| R12 | Python 3.14 wheel gaps | M | L | Pin 3.12/3.13 |
| R13 | Evaluator bugs silently corrupt results | M | H | Grader unit tests, reference/base sanity checks at benchmark freeze, deterministic re-grading from artifacts |
| R14 | **Seeing results early** changes decisions during a study, for example when to stop | M | H | The API withholds test results until every planned run is complete (ADR-029). It cannot stop someone who reads the database directly. |
| R15 | The API process can hold the owner login (for approvals) | L | H | Loopback only, token on every route, one narrow write. Leave `EVOLOOP_PG_PASSWORD` unset for a server that only reads. |

L = likelihood, I = impact.

## 3. External dependencies

* **Required**: Docker daemon, PostgreSQL 16 (container), Qdrant (container; `qdrant-client` local mode for unit
  tests), and one OpenAI-compatible LLM endpoint with a budget.
* **Python**: fastapi, pydantic v2, sqlalchemy 2, asyncpg, alembic, httpx, docker SDK, qdrant-client, fastembed,
  numpy/scipy, structlog, opentelemetry-sdk, typer. Dev: pytest, pytest-asyncio, hypothesis, ruff, mypy,
  import-linter, bandit.
* **Deferred or optional**: LangGraph (ADR-005), Redis (ADR-006), Langfuse (ADR-009), S3/MinIO.
* **Frontend (M9)**: Next.js, React, TypeScript, Tailwind, IBM Plex fonts (served locally). Charts and the lineage layout
  are own code (ADR-029). Dev: vitest, Playwright with axe, eslint, openapi-typescript.
