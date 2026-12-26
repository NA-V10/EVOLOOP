"""Attribution gate (architecture.md section 4.4, step 2).

Conservative by design: if a trajectory shows *any* environment fault (sandbox or provider error, an
``env_error`` outcome, non-deterministic tests), every failure and inefficiency found in it is attributed to the
environment. A real model mistake in such a run is lost, which is the price of never charging the model with an
infrastructure fault. Under-specified tasks are attributed to the task. Only what remains counts as a model failure.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

from evoloop.analysis.extractors import ENVIRONMENT_SIGNALS, Finding
from evoloop.contracts.enums import Attribution, ExperienceKind

AMBIGUOUS_TAGS = frozenset({"under_specified", "ambiguous"})


def attribute(findings: Sequence[Finding], task_tags: Collection[str] = ()) -> Attribution:
    """The attribution for the non-success findings of one trajectory."""
    if any(f.signal in ENVIRONMENT_SIGNALS for f in findings):
        return Attribution.ENVIRONMENT
    if AMBIGUOUS_TAGS & set(task_tags):
        return Attribution.AMBIGUOUS_TASK
    return Attribution.MODEL


def attribution_for(finding: Finding, gate: Attribution) -> Attribution:
    if finding.signal in ENVIRONMENT_SIGNALS:
        return Attribution.ENVIRONMENT
    if finding.spec.kind is ExperienceKind.SUCCESS:
        return Attribution.MODEL
    return gate
