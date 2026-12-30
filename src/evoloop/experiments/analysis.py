"""The study report, computed from export bundles alone (methodology sections 5, 7 and 10).

:func:`analyse` takes the verified bundles of one study and returns every reported number; :func:`render` turns that
document into Markdown. Neither reads the database, so anyone with the exports can regenerate the report exactly.
What to compare and how comes from the pre-registered plan inside the bundles, never from an argument.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from typing import Any

from evoloop.contracts.enums import Attribution, FailureCategory, MemoryType, RunOutcome, RunPurpose
from evoloop.contracts.evaluation import EvaluationComparison
from evoloop.contracts.metrics import FailureObservation, MetricValue, SkillRetrievalObservation, TaskOutcome
from evoloop.contracts.study import CheckpointResult, Contrast, StudyPlan
from evoloop.experiments.export import Bundle, Record
from evoloop.experiments.setup import ExperimentError
from evoloop.metrics.core import (
    failure_recurrence,
    generation_learning_efficiency,
    heldout_generalization,
    improvement_acceptance_rate,
    knowledge_utilization,
    per_task_success,
    recursive_learning_efficiency,
    success_rate,
)
from evoloop.metrics.inference import (
    hierarchical_bootstrap,
    holm,
    mcnemar_exact,
    mean_success_over_cost,
    paired_permutation,
    runs_t_test,
    wilcoxon_signed_rank,
)

Doc = dict[str, Any]


def _metric(m: MetricValue) -> Doc:
    return m.model_dump(mode="json")


def _outcomes(result: CheckpointResult) -> list[TaskOutcome]:
    return [
        TaskOutcome(task_id=e.task_id, repeat_idx=e.repeat_idx, passed=e.passed, attribution=e.attribution)
        for e in result.evaluations
    ]


class LearningRun:
    """One learning run, read from its bundle."""

    def __init__(self, bundle: Bundle) -> None:
        m = bundle.manifest
        self.bundle = bundle
        self.id: str = m["experiment"]["id"]
        self.arm: str = m["experiment"]["arm"]
        self.seed: int = m["experiment"]["seed"]
        self.plan = StudyPlan.model_validate(m["experiment"]["plan"])
        self.repositories: dict[str, str] = m["test_repositories"]
        self.results = sorted(
            (CheckpointResult.model_validate(r["payload"]) for r in bundle.records("results")),
            key=lambda r: r.generation,
        )
        self.trajectories = {t["id"]: t for t in bundle.records("trajectories")}
        self.events: dict[str, list[Record]] = defaultdict(list)
        for e in bundle.records("events"):
            if e["type"] in ("skill_invoked", "model_call"):
                self.events[e["trajectory_id"]].append(e)

    @property
    def final(self) -> CheckpointResult:
        return self.results[-1]

    @property
    def learning_usd(self) -> float:
        return self.final.learning_usd

    def final_by_task(self) -> dict[str, float]:
        return per_task_success(_outcomes(self.final))

    def test_cost_by_task(self) -> dict[str, float]:
        costs: dict[str, list[float]] = defaultdict(list)
        for e in self.final.evaluations:
            costs[e.task_id].append(self.trajectories[e.trajectory_id]["cost_usd"])
        return {t: sum(v) / len(v) for t, v in costs.items()}

    # ------------------------------------------------------------------ what happened inside the run

    def failure_recurrence(self) -> MetricValue:
        """A model-attributed failure recurs if a semantic lesson from its own cluster was active when the run began."""
        active: dict[str, datetime] = {}
        for item in self.bundle.records("memory"):
            if item["memory_type"] != MemoryType.SEMANTIC.value:
                continue
            since = datetime.fromisoformat(item["payload"]["valid_from"])
            for ref in item["payload"]["provenance"]:
                if ref["source_type"] == "cluster":
                    active[ref["source_id"]] = min(since, active.get(ref["source_id"], since))
        seen = []
        for e in self.bundle.records("experiences"):
            if e["kind"] != "failure" or e["attribution"] != Attribution.MODEL.value or e["category"] is None:
                continue
            since_lesson = active.get(str(e["cluster_id"]))
            started = datetime.fromisoformat(self.trajectories[e["trajectory_id"]]["started_at"])
            seen.append(
                FailureObservation(
                    failure_id=e["id"],
                    category=FailureCategory(e["category"]),
                    cluster_id=e["cluster_id"],
                    targeted_lesson_active=since_lesson is not None and since_lesson < started,
                )
            )
        return failure_recurrence(seen)

    def knowledge_utilization(self) -> MetricValue:
        """Over graded test runs whose agent had skills on offer (every skill in the snapshot counts as offered)."""
        offered = {s["id"] for s in self.bundle.records("skills") if s["status"] == "validated"}
        seen = []
        for r in self.results:
            if r.skill_snapshot_id is None or r.reused_from is not None:
                continue
            for e in r.evaluations:
                if e.attribution is Attribution.ENVIRONMENT:
                    continue
                invoked = {
                    v["payload"]["skill_id"] for v in self.events[e.trajectory_id] if v["type"] == "skill_invoked"
                }
                seen += [
                    SkillRetrievalObservation(
                        trajectory_id=e.trajectory_id, skill_id=s, invoked=s in invoked, run_passed=e.passed
                    )
                    for s in sorted(offered)
                ]
        return knowledge_utilization(seen)

    def evolution(self) -> Doc | None:
        """Choices, rewards and decisions, for H3 and the winner's curse; None for runs without evolution."""
        policies = list(self.bundle.records("policies"))
        if not policies:
            return None
        rewards = {r["choice_id"]: r["reward"] for r in self.bundle.records("rewards")}
        choices = sorted(self.bundle.records("choices"), key=lambda c: c["generation"])
        comparisons = [EvaluationComparison.model_validate(c["payload"]) for c in self.bundle.records("comparisons")]
        candidates = list(self.bundle.records("candidates"))
        promoted = {c["id"] for c in candidates if c["status"] == "promoted"}
        evaluated = {c.candidate_id for c in comparisons}
        gains = [c.paired_diff for c in comparisons if c.stage.value == "confirm" and c.candidate_id in promoted]

        def entropy(choice: Record) -> float:
            shares = choice["payload"]["arm_propensities"].values()
            return -math.fsum(p * math.log(p) for p in shares if p > 0)

        return {
            "algorithm": policies[0]["algorithm"],
            "choices": [
                {
                    "generation": c["generation"],
                    "arm": c["arm"],
                    "propensity": c["propensity"],
                    "entropy": entropy(c),
                    "reward": rewards.get(c["id"]),
                }
                for c in choices
            ],
            "candidates_by_status": {
                s: sum(1 for c in candidates if c["status"] == s) for s in sorted({c["status"] for c in candidates})
            },
            "IAR": _metric(improvement_acceptance_rate(len(promoted), len(evaluated))),
            "selection_gain_of_promotions": math.fsum(gains),
        }

    def summary(self) -> Doc:
        first = self.results[0]
        p = [success_rate(_outcomes(r)) for r in self.results]
        costs = [r.learning_usd for r in self.results]
        steps = [b - a for a, b in itertools.pairwise(costs)]
        rle: list[MetricValue] = []
        if all(v.value is not None for v in p) and len(p) > 1:
            le = generation_learning_efficiency([v.value for v in p if v.value is not None], steps)
            rle = recursive_learning_efficiency(le)
        graded = [t for t in self.trajectories.values() if t["finalized"]]
        return {
            "experiment_id": self.id,
            "arm": self.arm,
            "seed": self.seed,
            "bundle": self.bundle.digest,
            "checkpoints": [
                {
                    "generation": r.generation,
                    "learning_usd": r.learning_usd,
                    "P": _metric(v),
                    "ungraded": sum(e.attribution is Attribution.ENVIRONMENT for e in r.evaluations),
                    "reused_from": r.reused_from,
                }
                for r, v in zip(self.results, p, strict=True)
            ],
            "GG": _metric(heldout_generalization(_outcomes(self.final), _outcomes(first))),
            "RLE": [_metric(v) for v in rle],
            "FR": _metric(self.failure_recurrence()),
            "KU": _metric(self.knowledge_utilization()),
            "evolution": self.evolution(),
            "cost": self.bundle.manifest["completed"],
            "runs": len(graded),
            "environment_faults": sum(t["outcome"] == RunOutcome.ENV_ERROR.value for t in graded),
            "deviations": self.bundle.manifest["deviations"],
            "models_reported": self.bundle.manifest["models_reported"],
        }


def _contrast(c: Contrast, runs: dict[str, dict[int, LearningRun]], plan: StudyPlan, strata: dict[str, str]) -> Doc:
    a = plan.analysis
    seeds = sorted(set(runs[c.treatment]) & set(runs[c.control]))
    cells: dict[int, dict[str, float]] = {}
    costs: dict[str, list[float]] = defaultdict(list)
    mcnemar = {}
    for s in seeds:
        new, old = runs[c.treatment][s], runs[c.control][s]
        p_new, p_old = new.final_by_task(), old.final_by_task()
        cells[s] = {t: p_new[t] - p_old[t] for t in sorted(p_new.keys() & p_old.keys())}
        gained, lost = sum(d > 0 for d in cells[s].values()), sum(d < 0 for d in cells[s].values())
        mcnemar[str(s)] = {"gained": gained, "lost": lost, "p": mcnemar_exact(gained, lost)}
        c_new, c_old = new.test_cost_by_task(), old.test_cost_by_task()
        for t in c_new.keys() & c_old.keys():
            costs[t].append(c_new[t] - c_old[t])
    by_task: dict[str, list[float]] = defaultdict(list)
    for row in cells.values():
        for t, d in row.items():
            by_task[t].append(d)
    if not by_task:
        return {**c.model_dump(), "seeds": seeds, "reason": "no task was graded on both sides"}
    means = [sum(v) / len(v) for _, v in sorted(by_task.items())]
    cost_means = [sum(v) / len(v) for _, v in sorted(costs.items())]
    interval = hierarchical_bootstrap(cells, strata, ci_level=a.ci_level, resamples=a.resamples, seed=a.seed)
    spent = [r.learning_usd for side in (c.treatment, c.control) for r in runs[side].values() if r.learning_usd > 0]
    matched = min(spent, default=0.0)

    def area(arm: str) -> float | None:
        curves = [
            mean_success_over_cost(
                [(r.learning_usd, v.value) for r in run.results if (v := success_rate(_outcomes(r))).value is not None],
                matched,
            )
            for run in runs[arm].values()
        ]
        known = [v for v in curves if v is not None]
        return sum(known) / len(known) if known else None

    return {
        **c.model_dump(),
        "seeds": seeds,
        "delta_P": asdict(interval),
        "p_permutation": paired_permutation(means, permutations=a.permutations, seed=a.seed),
        "p_runs": runs_t_test([sum(row.values()) / len(row) for _, row in sorted(cells.items()) if row]),
        "mcnemar_by_seed": mcnemar,
        "test_cost_difference_usd": sum(cost_means) / len(cost_means),
        "p_cost_wilcoxon": wilcoxon_signed_rank(cost_means),
        "success_over_matched_cost": {
            "learning_usd": matched,
            c.treatment: area(c.treatment),
            c.control: area(c.control),
        },
    }


def _arm(arm: str, runs: dict[int, LearningRun], plan: StudyPlan, strata: dict[str, str]) -> Doc:
    a = plan.analysis

    def interval(cells: dict[int, dict[str, float]]) -> Doc | None:
        if not any(cells.values()):
            return None
        return asdict(hierarchical_bootstrap(cells, strata, ci_level=a.ci_level, resamples=a.resamples, seed=a.seed))

    gain: dict[int, dict[str, float]] = {}
    per_usd: dict[int, dict[str, float]] = {}
    for s, r in runs.items():
        start, end = per_task_success(_outcomes(r.results[0])), r.final_by_task()
        gain[s] = {t: end[t] - start[t] for t in sorted(end.keys() & start.keys())}
        if r.learning_usd > 0:
            per_usd[s] = {t: d / r.learning_usd for t, d in gain[s].items()}
    return {
        "arm": arm,
        "seeds": sorted(runs),
        "P_final": interval({s: r.final_by_task() for s, r in runs.items()}),
        "GG": interval(gain),
        "CAG_per_usd": interval(per_usd) if per_usd else None,
        "learning_usd": [runs[s].learning_usd for s in sorted(runs)],
    }


def analyse(bundles: Sequence[Bundle]) -> Doc:
    """Every reported number of a study. Runs the plan names but the bundles lack are listed, never ignored."""
    if not bundles:
        raise ExperimentError("no bundles to analyse")
    loaded = sorted((LearningRun(b) for b in bundles), key=lambda r: (r.arm, r.seed))
    plan = loaded[0].plan
    if any(r.plan != plan for r in loaded):
        raise ExperimentError("the bundles belong to different study plans")
    if len({r.id for r in loaded}) != len(loaded):
        raise ExperimentError("the same experiment was given twice")
    strata = loaded[0].repositories
    runs: dict[str, dict[int, LearningRun]] = defaultdict(dict)
    for r in loaded:
        if r.repositories != strata or {e.task_id for e in r.final.evaluations} != set(strata):
            raise ExperimentError(f"{r.id} was not measured on the same test tasks as the others")
        runs[r.arm][r.seed] = r
    missing = sorted(p.name for p in plan.runs if p.seed not in runs.get(p.arm, {}))
    ready = [
        c for c in (*plan.primary, *plan.exploratory) if set(runs.get(c.treatment, {})) & set(runs.get(c.control, {}))
    ]
    contrasts = {c.contrast_id: _contrast(c, runs, plan, strata) for c in ready}
    primary = [c.contrast_id for c in plan.primary]
    complete = not missing and all("p_permutation" in contrasts.get(c, {}) for c in primary)
    if complete:
        # Significant needs both tests. The permutation test asks whether these runs differ on these tasks; only the
        # test over runs asks whether the arms would differ again with other seeds (scripts/simulate_study.py).
        tasks = holm({c: contrasts[c]["p_permutation"] for c in primary})
        between = {c: contrasts[c]["p_runs"] for c in primary}
        runs_p = holm({c: p for c, p in between.items() if p is not None})
        for c in primary:
            contrasts[c]["p_holm"] = tasks[c]
            contrasts[c]["p_runs_holm"] = runs_p.get(c) if len(runs_p) == len(primary) else None
            if contrasts[c]["p_runs_holm"] is not None:
                contrasts[c]["significant"] = max(tasks[c], runs_p[c]) <= plan.analysis.alpha
    return {
        "format": "study-report/1",
        "study": plan.name,
        "kind": plan.kind,
        "plan_hash": plan.content_hash(),
        "ci_level": plan.analysis.ci_level,
        "missing_runs": missing,
        "primary": primary,
        "arms": [_arm(arm, runs[arm], plan, strata) for arm in sorted(runs)],
        "contrasts": [contrasts[c.contrast_id] for c in ready],
        "runs": [r.summary() for r in loaded],
        "deviations": _deviations(loaded, missing),
        "null_results": _null_results(plan, contrasts),
        "tried_and_kept": _rejected(loaded),
    }


def _deviations(loaded: Sequence[LearningRun], missing: Sequence[str]) -> list[Doc]:
    """Everything that did not go as planned, found in the records; nobody has to remember to report it."""
    found = [{"kind": "missing_run", "runs": [m], "detail": "planned, but not in this report"} for m in missing]

    def add(kind: str, r: LearningRun, detail: str) -> None:
        found.append({"kind": kind, "runs": [r.id], "detail": detail})

    first = loaded[0].bundle.manifest["experiment"]["environment"]
    for r in loaded:
        env = r.bundle.manifest["experiment"]["environment"]
        if changed := sorted(k for k in env.keys() | first.keys() if env.get(k) != first.get(k)):
            add("environment_differs", r, f"{', '.join(changed)} not as in {loaded[0].id}")
        for d in r.bundle.manifest["deviations"]:
            add(
                "environment_changed",
                r,
                f"{', '.join(d['changed'])} changed during the run; reason given: {d['reason']}",
            )
        for s in r.bundle.records("steps"):
            if s["key"].endswith("/start") and s["payload"].get("stopped"):
                add("learning_stopped", r, f"generation {s['key'].split('/')[0][1:]}: {s['payload']['stopped']}")
        for c in r.results:
            ungraded = sorted(e.task_id for e in c.evaluations if e.attribution is Attribution.ENVIRONMENT)
            if ungraded and c.reused_from is None:
                add("ungraded_tests", r, f"checkpoint {c.generation}: environment faults on {', '.join(ungraded)}")
        cited = {e.trajectory_id for c in r.results for e in c.evaluations}
        tests = {i for i, t in r.trajectories.items() if t["purpose"] == RunPurpose.TEST_EVAL.value}
        if unused := len(tests - cited):
            add("unused_test_runs", r, f"{unused} test run(s) in no checkpoint: repeated after a fault or interruption")
    models = sorted({m for r in loaded for m in r.bundle.manifest["models_reported"]})
    if len(models) > 1:
        detail = f"the provider reported more than one model: {', '.join(models)}"
        found.append({"kind": "model_changed", "runs": [r.id for r in loaded], "detail": detail})
    return found


def _null_results(plan: StudyPlan, contrasts: dict[str, Doc]) -> list[Doc]:
    """Primary contrasts that do not support a gain: not significant, significant the wrong way, or not decided."""
    out = []
    for c in plan.primary:
        found = contrasts.get(c.contrast_id, {})
        significant, delta = found.get("significant"), found.get("delta_P")
        if significant and delta is not None and delta["estimate"] > 0:
            continue
        verdict = "not_decided" if significant is None else "worse" if significant else "no_difference_shown"
        out.append({"contrast_id": c.contrast_id, "verdict": verdict, "delta_P": delta})
    return out


def _rejected(loaded: Sequence[LearningRun]) -> list[Doc]:
    """What the learning runs tried and did not keep."""
    out = []
    for r in loaded:
        for kind, tried, kept in (("candidates", "candidates", "promoted"), ("skills", "skills", "validated")):
            states = [x["status"] for x in r.bundle.records(tried)]
            if states:
                out.append({"run": r.id, "kind": kind, "tried": len(states), "kept": states.count(kept)})
    return out


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _range(i: Doc | None, unit: float = 100.0, suffix: str = " pp") -> str:
    if i is None:
        return "n/a"
    return f"{unit * i['estimate']:+.1f}{suffix} [{unit * i['low']:+.1f}, {unit * i['high']:+.1f}]"


def _p(raw: float | None, adjusted: float | None) -> str:
    if raw is None:
        return "needs 2 or more seeds"
    return f"{raw:.4f} ({'not computed' if adjusted is None else f'{adjusted:.4f}'})"


def render(doc: Doc) -> str:
    level = f"intervals are at the {100 * doc['ci_level']:.0f}% level"
    lines = [f"# Study report: {doc['study']}", "", f"Plan `{doc['plan_hash']}`; {level}.", ""]
    if doc["kind"] == "pilot":
        lines += ["**Pilot study: not evidence for or against any hypothesis.**", ""]
    if doc["missing_runs"]:
        lines += [
            f"**Incomplete: missing runs {', '.join(doc['missing_runs'])}. No significance is reported.**",
            "",
        ]
    if any(len(a["seeds"]) == 1 for a in doc["arms"]):
        lines += ["Some arms have one seed: their intervals leave out the variation between learning runs.", ""]
    lines += [
        "| Arm | Seeds | Final success on test | Gain over the initial agent | Learning cost per run |",
        "|---|---|---|---|---|",
    ]
    for a in doc["arms"]:
        p = a["P_final"]
        shown = "n/a" if p is None else f"{_pct(p['estimate'])} [{_pct(p['low'])}, {_pct(p['high'])}]"
        cost = ", ".join(f"${v:.4f}" for v in a["learning_usd"])
        lines.append(f"| {a['arm']} | {len(a['seeds'])} | {shown} | {_range(a['GG'])} | {cost} |")
    lines += [
        "",
        "| Contrast | Role | Difference in success | p over tasks (Holm) | p over runs (Holm) | Significant |",
        "|---|---|---|---|---|---|",
    ]
    for c in doc["contrasts"]:
        role = "primary" if c["contrast_id"] in doc["primary"] else "exploratory"
        if "delta_P" not in c:
            lines.append(f"| {c['contrast_id']} | {role} | {c['reason']} | | | |")
            continue
        over_tasks = _p(c["p_permutation"], c.get("p_holm"))
        over_runs = _p(c["p_runs"], c.get("p_runs_holm"))
        verdict = {True: "yes", False: "no", None: "not decided"}[c.get("significant")]
        cells = (c["contrast_id"], role, _range(c["delta_P"]), over_tasks, over_runs, verdict)
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Learning runs", ""]
    for r in doc["runs"]:
        curve = ", ".join(f"g{c['generation']} {_pct(c['P']['value'])}" for c in r["checkpoints"])
        lines.append(
            f"* `{r['experiment_id']}`: {curve}; {r['runs']} runs, {r['environment_faults']} environment faults"
        )
    lines += ["", "## Null and negative results", ""]
    verdicts = {
        "no_difference_shown": "no difference shown. That is not evidence that the arms are equal",
        "worse": "the treatment is significantly **worse**",
        "not_decided": "not decided: the planned tests need every run and at least two seeds",
    }
    for n in doc["null_results"]:
        lines.append(f"* {n['contrast_id']}: {verdicts[n['verdict']]}. Difference {_range(n['delta_P'])}.")
    if not doc["null_results"]:
        lines.append(
            "* None: every primary contrast is a significant gain." if doc["primary"] else "* No primary contrast."
        )
    for t in doc["tried_and_kept"]:
        lines.append(f"* `{t['run']}` kept {t['kept']} of {t['tried']} {t['kind']} it tried.")
    lines += ["", "## Deviations from the plan", ""]
    for d in doc["deviations"]:
        lines.append(f"* {d['kind'].replace('_', ' ')} ({', '.join(f'`{r}`' for r in d['runs'])}): {d['detail']}")
    if not doc["deviations"]:
        lines.append("* None found in the records.")
    return "\n".join(lines) + "\n"
