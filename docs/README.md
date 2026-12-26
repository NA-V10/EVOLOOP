# EvoLoop — Design Documents (Milestone 0 draft, v0.1)

Status: **Approved 2026-12-26. Milestone 0 complete. Milestone 1 exit criteria met, awaiting review: runtime, sandbox, safety, the 12-task EvoBench pilot, and a real-provider pilot (gpt-6-luna, 10 of 12 solved, about $0.002 per run; see implementation-plan.md, "Milestone 1 report"). No experiments have run.**
Date: 2026-12-26

| Doc | Contents |
|---|---|
| [architecture.md](architecture.md) | Planes, modules A–J, interfaces, learning-cycle sequence, sandbox/security model, repository layout |
| [research-methodology.md](research-methodology.md) | Hypotheses, baselines B0–B4, benchmark and splits, metrics (operationalised), reward, REPO bandit, statistics, ablations, threats to validity |
| [data-model.md](data-model.md) | PostgreSQL schema, sealed/learning access separation, Pydantic data contracts, experiment config format, export format |
| [risks.md](risks.md) | Environment inspection results, technical risks, external dependencies |
| [implementation-plan.md](implementation-plan.md) | Milestones 0–10 with exit criteria, Milestone 0 acceptance tests, open decisions |
| [adr/](adr/) | Architecture decision records (index in `adr/README.md`) |

Guiding rule: every claim EvoLoop makes about learning must trace back to immutable evaluation records produced by the
evaluation plane. Nothing in these documents is a result: all numbers are design parameters or a priori estimates, and
they are labelled that way.
