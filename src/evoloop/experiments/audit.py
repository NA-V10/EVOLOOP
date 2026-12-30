"""Recompute what an export bundle claims from the raw records inside it (M10, ADR-032).

A checksum shows that a file did not change after the export. It does not show that the numbers in it follow from the
runs. :func:`audit` checks that, from one verified bundle and nothing else:

* **identities**: plan, configuration, agents and artifacts still have the hashes they are cited by;
* **runs**: every run in the journal is there with all its events, and its cost and tokens are the sum of its model
  calls;
* **checkpoints**: every planned checkpoint is there, and each result is the grade in the
  journal and cites a finished test run of that agent and task;
* **decisions**: each patch gives the recorded child, each comparison follows from the graded runs, each decision from
  the promotion rule, each reward from the comparisons, and each promotion from a confirmed candidate;
* **meta-policy**: every state follows from the rewards, and every choice from the state.

What it cannot check: the grading itself (hidden tests never leave, so a grade is taken as recorded), the skill trials'
grades for the same reason, and records that someone forged consistently before the export.

Numbers are compared with :data:`TOLERANCE`, because the math library of another platform may round the last digit
differently. Everything else must match exactly.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from typing import Any, Final

from evoloop.contracts.base import Contract
from evoloop.contracts.candidate import Candidate
from evoloop.contracts.enums import ApprovalState, Attribution, CandidateStatus, Decision, PromotionKind, RunPurpose
from evoloop.contracts.evaluation import EvaluationComparison, Promotion, TaskEvaluation
from evoloop.contracts.experiment import ExperimentConfig
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.meta import LearningPolicyRecord, PolicyState, StrategyChoice
from evoloop.contracts.study import CheckpointResult, StudyPlan
from evoloop.evaluation.engine import bootstrap_seed
from evoloop.evaluation.gate import decide, rule_hash
from evoloop.evaluation.reward import issue_reward
from evoloop.evaluation.statistics import PairedOutcome, paired_statistics
from evoloop.evolution.patching import apply_patch
from evoloop.experiments.export import Bundle, Record
from evoloop.meta.bandit import select, selection_seed
from evoloop.meta.policy import next_state

TOLERANCE: Final = 1e-9


def difference(a: Any, b: Any, path: str = "") -> str | None:
    """Where two JSON documents differ, or None. Numbers may differ by :data:`TOLERANCE` (relative, or absolute)."""
    numbers = isinstance(a, (int, float)) and isinstance(b, (int, float))
    if numbers and not isinstance(a, bool) and not isinstance(b, bool):
        same = math.isclose(a, b, rel_tol=TOLERANCE, abs_tol=TOLERANCE)
        return None if same else f"{path or '/'}: {a!r} is not {b!r}"
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return f"{path or '/'}: keys differ: {sorted(map(str, a.keys() ^ b.keys()))[:5]}"
        return next((d for k in a if (d := difference(a[k], b[k], f"{path}/{k}")) is not None), None)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path or '/'}: {len(a)} items, not {len(b)}"
        pairs = enumerate(zip(a, b, strict=True))
        return next((d for i, (x, y) in pairs if (d := difference(x, y, f"{path}/{i}")) is not None), None)
    return None if type(a) is type(b) and a == b else f"{path or '/'}: {a!r:.80} is not {b!r:.80}"


def _cited(doc: Any, key: str) -> Iterator[Any]:
    """Every value stored under ``key`` anywhere in a JSON document."""
    if isinstance(doc, dict):
        yield from (v for k, v in doc.items() if k == key and v is not None)
    for value in doc.values() if isinstance(doc, dict) else doc if isinstance(doc, list) else ():
        yield from _cited(value, key)


class _Audit:
    def __init__(self, bundle: Bundle) -> None:
        self.bundle = bundle
        self.checked: Counter[str] = Counter()
        self.problems: list[str] = []
        self.experiment: Record = bundle.manifest["experiment"]
        self.config = ExperimentConfig.model_validate(self.experiment["config"])
        self.trajectories: dict[str, Record] = {t["id"]: t for t in bundle.records("trajectories")}
        self.evaluations: dict[str, list[TaskEvaluation]] = defaultdict(list)
        for e in bundle.records("evaluations"):
            self.evaluations[e["benchmark_run_id"]].append(TaskEvaluation.model_validate(e["payload"]))
        self.comparisons = [EvaluationComparison.model_validate(c["payload"]) for c in bundle.records("comparisons")]
        self.candidates: dict[str, Record] = {c["id"]: c for c in bundle.records("candidates")}
        self.agents = {
            a["content_hash"]: HarnessBundle.model_validate(a["harness_bundle"])
            for a in bundle.records("agent_versions")
        }

    def expect(self, kind: str, what: str, ok: bool, why: str = "does not match") -> None:
        self.checked[kind] += 1
        if not ok:
            self.problems.append(f"{kind}: {what} {why}")

    def equal(self, kind: str, what: str, recomputed: Any, recorded: Any) -> None:
        def plain(x: Any) -> Any:
            return x.model_dump(mode="json") if isinstance(x, Contract) else x

        found = difference(plain(recomputed), plain(recorded))
        self.expect(kind, what, found is None, f"does not follow from the records ({found})")

    # ------------------------------------------------------------------------------------------------ the checks

    def identities(self) -> None:
        e = self.experiment
        plan = StudyPlan.model_validate(e["plan"])
        self.expect("identities", "the plan", plan.content_hash() == e["plan_hash"])
        self.expect("identities", "the configuration", self.config.content_hash() == e["config_hash"])
        planned = [(r.name, r.arm, r.seed, r.config_hash) for r in plan.runs]
        this = (e["name"], e["arm"], e["seed"], e["config_hash"])
        self.expect("identities", f"run {e['name']}", this in planned, "is not in the study plan")
        for digest, agent in self.agents.items():
            self.expect("identities", f"agent {digest}", agent.content_hash() == digest)
        for path in sorted((self.bundle.root / "artifacts").glob("*")):
            found = hashlib.sha256(path.read_bytes()).hexdigest()
            self.expect("identities", f"artifact {path.name}", found == path.name)
        for name, count in self.bundle.manifest["counts"].items():
            n = len(list(self.bundle.records(name)))
            self.expect("identities", f"{name}.jsonl", n == count, f"has {n} records, the manifest says {count}")

    def runs(self) -> None:
        seqs: dict[str, list[int]] = defaultdict(list)
        calls: dict[str, list[Record]] = defaultdict(list)
        for e in self.bundle.records("events"):
            seqs[e["trajectory_id"]].append(e["seq"])
            if e["type"] == "model_call":
                calls[e["trajectory_id"]].append(e["payload"])
        cited = {str(i) for s in self.bundle.records("steps") for i in _cited(s["payload"], "trajectory_id")}
        gone = sorted(cited - self.trajectories.keys())
        self.expect("runs", "the journal", not gone, f"cites runs that are not here: {gone[:3]}")
        self.expect("runs", "events", seqs.keys() <= self.trajectories.keys(), "belong to a run that is not here")
        for tid, t in self.trajectories.items():
            if not t["finalized"]:
                continue
            seq = sorted(seqs[tid])
            whole = bool(seq) and seq == list(range(seq[0], seq[0] + len(seq)))
            self.expect("runs", f"run {tid}", whole, "has missing or repeated events")
            made = {
                "cost_usd": math.fsum(c["cost_usd"] for c in calls[tid]),
                "tokens_prompt": sum(c["usage"]["prompt_tokens"] for c in calls[tid]),
                "tokens_completion": sum(c["usage"]["completion_tokens"] for c in calls[tid]),
            }
            self.equal("runs", f"the usage of run {tid}", made, {k: t[k] for k in made})

    def _cites(self, kind: str, e: TaskEvaluation, agent: str, purpose: RunPurpose) -> None:
        t = self.trajectories.get(e.trajectory_id)
        if t is None or not t["finalized"]:
            self.expect(kind, f"evaluation {e.evaluation_id}", False, "cites no finished run in this bundle")
            return
        claimed = (e.task_id, e.outcome.value, agent, purpose.value)
        actual = (t["task_id"], t["outcome"], t["agent_version_hash"], t["purpose"])
        self.expect(kind, f"evaluation {e.evaluation_id}", claimed == actual, f"says {claimed}, its run {actual}")

    def checkpoints(self) -> None:
        results = [CheckpointResult.model_validate(r["payload"]) for r in self.bundle.records("results")]
        by_generation = {r.generation: r for r in results}
        planned = sorted(self.config.schedule.test_checkpoints)
        self.expect("checkpoints", "generations", sorted(by_generation) == planned, f"are not the planned {planned}")
        tasks = set(self.bundle.manifest["test_repositories"])
        journal = {s["key"]: s["payload"] for s in self.bundle.records("steps")}
        for r in results:
            name = f"checkpoint {r.generation}"
            self.expect("checkpoints", name, {e.task_id for e in r.evaluations} == tasks, "lacks or adds test tasks")
            self.expect("checkpoints", name, r.agent_version_hash in self.agents, "tested an agent that is not here")
            for e in r.evaluations:
                self._cites("checkpoints", e, r.agent_version_hash, RunPurpose.TEST_EVAL)
                if r.reused_from is None:
                    graded = journal.get(f"g{r.generation}/test/{e.task_id}")
                    self.equal("checkpoints", f"{name}, {e.task_id}", e, graded)
            if r.reused_from is not None:
                source = by_generation.get(r.reused_from)
                same = source is not None and (
                    (source.agent_version_hash, source.memory_snapshot_id, source.skill_snapshot_id, source.evaluations)
                    == (r.agent_version_hash, r.memory_snapshot_id, r.skill_snapshot_id, r.evaluations)
                )
                self.expect("checkpoints", name, same, f"does not repeat checkpoint {r.reused_from}")

    def patches(self) -> None:
        cited = {str(i) for s in self.bundle.records("steps") for i in _cited(s["payload"], "candidate_id")}
        gone = sorted(cited - self.candidates.keys())
        self.expect("patches", "the journal", not gone, f"cites candidates that are not here: {gone[:3]}")
        for cid, row in self.candidates.items():
            if row["child_version_hash"] is None:
                continue
            c = Candidate.model_validate(row["payload"])
            child = apply_patch(self.agents[c.parent_version_hash], c.patch, c.strategy)
            self.expect("patches", f"candidate {cid}", child.content_hash() == row["child_version_hash"])

    def comparisons_and_decisions(self) -> None:
        runs = {r["id"]: r for r in self.bundle.records("benchmark_runs")}
        rule = self.config.promotion
        for c in self.comparisons:
            parent, child = runs[c.parent_run_id], runs[c.child_run_id]
            graded: dict[str, dict[tuple[str, int], TaskEvaluation]] = {}
            for role, run in (("parent", parent), ("child", child)):
                graded[role] = {(e.task_id, e.repeat_idx): e for e in self.evaluations[run["id"]]}
                for e in graded[role].values():
                    self._cites("comparisons", e, run["agent_version_hash"], RunPurpose.SELECTION_EVAL)
            pairs = [(t, r) for r in range(parent["repeats"]) for t in parent["task_ids"]]

            def passed(role: str, pair: tuple[str, int], graded: Any = graded) -> bool | None:
                e: TaskEvaluation = graded[role][pair]
                return None if e.attribution is Attribution.ENVIRONMENT else e.passed

            stats = paired_statistics(
                [PairedOutcome(*p, passed("parent", p), passed("child", p)) for p in pairs],
                ci_level=rule.ci_level,
                resamples=rule.bootstrap_resamples,
                seed=bootstrap_seed(c.candidate_id, c.stage),
            )
            unsafe = sum(e.security.violation for e in graded["child"].values())
            cost = math.fsum(
                self.trajectories[e.trajectory_id]["cost_usd"] for side in graded.values() for e in side.values()
            )
            recomputed = {
                "parent_success": stats.parent_success,
                "child_success": stats.child_success,
                "paired_diff": stats.paired_diff,
                "ci_low": stats.ci_low,
                "ci_high": stats.ci_high,
                "ci_level": stats.ci_level,
                "n_tasks": stats.n_tasks,
                "regression_rate": stats.regression_rate,
                "safety_violations": unsafe,
                "cost_usd": cost,
                "decision": decide(c.stage, stats, unsafe, rule).value,
                "rule_hash": rule_hash(rule),
            }
            recorded = c.model_dump(mode="json")
            name = f"the {c.stage.value} comparison of candidate {c.candidate_id}"
            self.equal("comparisons", name, recomputed, {k: recorded[k] for k in recomputed})

    def promotions(self) -> None:
        moved: dict[str, PromotionKind] = {}
        final = {PromotionKind.PROMOTE: Decision.PROMOTE, PromotionKind.REJECT: Decision.REJECT}
        for row in self.bundle.records("promotions"):
            p = Promotion.model_validate(row["payload"])
            if p.candidate_id is None:
                continue
            moved[p.candidate_id] = p.kind
            of = sorted((c for c in self.comparisons if c.candidate_id == p.candidate_id), key=lambda c: c.stage.value)
            name = f"the {p.kind.value} record of candidate {p.candidate_id}"
            cited = sorted(p.comparison_ids) == sorted(c.comparison_id for c in of)
            self.expect("promotions", name, cited, "does not cite the candidate's comparisons")
            decisions = [c.decision for c in of]
            self.expect("promotions", name, final[p.kind] in decisions, f"has only the decisions {decisions}")
            candidate = self.candidates[p.candidate_id]
            versions = (candidate["parent_version_hash"], candidate["child_version_hash"])
            self.expect("promotions", name, (p.from_version_hash, p.to_version_hash) == versions, "names other agents")
        for cid, c in self.candidates.items():
            status = {PromotionKind.PROMOTE: CandidateStatus.PROMOTED, PromotionKind.REJECT: CandidateStatus.REJECTED}
            # a human's denial also rejects, without an evaluation and so without a promotion record
            denied = c["approval_state"] == ApprovalState.DENIED.value
            decided = c["status"] in {s.value for s in status.values()} and not denied
            same = c["status"] == status[moved[cid]].value if cid in moved else not decided
            self.expect("promotions", f"the status of candidate {cid}", same, "contradicts the promotion records")

    def rewards(self) -> None:
        rewards = {r["choice_id"]: r for r in self.bundle.records("rewards")}
        config = self.config.learning.reward
        for choice in self.bundle.records("choices"):
            costs = {k: c["generation_cost_usd"] for k, c in self.candidates.items() if c["choice_id"] == choice["id"]}
            evidence = [c for c in self.comparisons if c.candidate_id in costs]
            stored = rewards.pop(choice["id"], None)
            name = f"the reward of choice {choice['id']}"
            if not evidence or config is None:
                self.expect("rewards", name, stored is None, "has no comparison behind it")
            elif stored is None:
                self.expect("rewards", name, False, "is missing")
            else:
                self.equal("rewards", name, issue_reward(choice["id"], evidence, costs, config), stored["payload"])
        self.expect("rewards", "rewards", not rewards, "exist for choices that are not here")

    def policy(self) -> None:
        records = sorted(
            (LearningPolicyRecord.model_validate(p["payload"]) for p in self.bundle.records("policies")),
            key=lambda r: r.version,
        )
        choices = [StrategyChoice.model_validate(c["payload"]) for c in self.bundle.records("choices")]
        by_id = {c.choice_id: c for c in choices}
        rewards = {r["id"]: r for r in self.bundle.records("rewards")}
        states: dict[str, PolicyState] = {}
        self.expect("policy", "versions", [r.version for r in records] == list(range(1, len(records) + 1)), "have gaps")
        for r in records:
            raw = (self.bundle.root / "artifacts" / r.state_hash.removeprefix("sha256:")).read_bytes()
            stored = PolicyState.model_validate_json(raw)
            reward = rewards[r.reward_id] if r.reward_id else None
            applied = None if reward is None else (by_id[reward["choice_id"]], float(reward["reward"]))
            self.equal("policy", f"policy version {r.version}", next_state(r, states, stored, applied), stored)
            states[r.policy_id] = stored
        for c in choices:
            state = states[c.learning_policy_id]
            seed = selection_seed(state, c.experiment_id, c.generation)
            made = select(state, c.context, seed)
            recomputed = {
                "arm": made.arm.value,
                "rng_seed": seed,
                "arm_scores": {a.value: v for a, v in made.scores.items()},
                "arm_propensities": {a.value: v for a, v in made.propensities.items()},
                "propensity": made.propensities[made.arm],
            }
            recorded = c.model_dump(mode="json")
            what = f"the choice of generation {c.generation}"
            self.equal("policy", what, recomputed, {k: recorded[k] for k in recomputed})


def audit(bundle: Bundle) -> dict[str, Any]:
    """The checks made, by kind, and what is wrong. An empty ``problems`` means every number follows."""
    try:
        a = _Audit(bundle)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return {"checked": {}, "problems": [f"unreadable records: {_brief(exc)}"], "uncited_test_runs": 0}
    checks: tuple[Callable[[], None], ...] = (
        a.identities,
        a.runs,
        a.checkpoints,
        a.patches,
        a.comparisons_and_decisions,
        a.promotions,
        a.rewards,
        a.policy,
    )
    for check in checks:
        try:
            check()
        except (ValueError, KeyError, TypeError, OSError) as exc:  # a record that is missing or malformed
            a.problems.append(f"{check.__name__}: cannot be recomputed: {_brief(exc)}")
    cited = {e["trajectory_id"] for r in bundle.records("results") for e in r["payload"]["evaluations"]}
    tests = {i for i, t in a.trajectories.items() if t["purpose"] == RunPurpose.TEST_EVAL.value}
    return {
        "checked": dict(sorted(a.checked.items())),
        "problems": a.problems,
        "uncited_test_runs": len(tests - cited),
    }


def _brief(exc: Exception) -> str:
    return f"{type(exc).__name__}: {' '.join(str(exc).split())[:200]}"
