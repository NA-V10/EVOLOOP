"""Learning-mode overlays of the initial agent v0 (ADR-023).

Every baseline starts from the same v0. A baseline's ``learning`` flags switch on the runtime machinery its learning
needs, and only that; the overlay is a new HarnessBundle registered with origin ``overlay`` and an ``overlay`` lineage
edge from v0, so every run names the exact harness it used:

* ``reflection`` (B1, B2): one reflection on failing visible tests before finishing, in a ``reflect`` phase.
* ``memory`` (B1, B2): episodic retrieval (top ``episodic_k``) in a ``retrieve`` phase at the start of the run.
* ``consolidation`` (B2): semantic retrieval (top ``semantic_k``) as well, and, once a skill snapshot exists, the
  ``invoke_skill`` tool with that snapshot. Validated skills are listed in the system prompt, so procedural memory is
  not retrieved separately.

B0 (no flags) is v0 unchanged. Nothing else differs: instructions, tool permissions, limits and models are the same for
every baseline (fairness).
"""

from __future__ import annotations

from dataclasses import dataclass

from evoloop.contracts.experiment import LearningConfig
from evoloop.contracts.harness import HarnessBundle, Phase, RetrievalChannel, SkillLibraryRef
from evoloop.contracts.tools import ToolName


@dataclass(frozen=True)
class OverlaySettings:
    episodic_k: int = 3
    semantic_k: int = 3
    retrieve_steps: int = 1
    reflect_steps: int = 3


def learning_harness(
    v0: HarnessBundle,
    learning: LearningConfig,
    skill_snapshot_id: str | None = None,
    settings: OverlaySettings | None = None,
) -> HarnessBundle:
    s = settings or OverlaySettings()
    if skill_snapshot_id is not None and not learning.consolidation:
        raise ValueError("only consolidation (B2 and later) uses skills")
    if not (learning.reflection or learning.memory or learning.consolidation):
        return v0
    workflow = v0.workflow
    phases = list(workflow.phases)
    names = [p.name for p in phases]
    if learning.memory and "retrieve" not in names:
        phases.insert(0, Phase(name="retrieve", max_steps=s.retrieve_steps))
    if learning.reflection and "reflect" not in names:
        phases.insert(len(phases) - 1, Phase(name="reflect", max_steps=s.reflect_steps))
    workflow = workflow.model_copy(
        update={
            "phases": tuple(phases),
            "reflect_on_failure": workflow.reflect_on_failure or learning.reflection,
            "max_reflections": max(workflow.max_reflections, 1) if learning.reflection else workflow.max_reflections,
        }
    )
    retrieval = v0.retrieval
    if learning.memory:
        retrieval = retrieval.model_copy(update={"episodic": RetrievalChannel(enabled=True, k=s.episodic_k)})
    if learning.consolidation:
        retrieval = retrieval.model_copy(update={"semantic": RetrievalChannel(enabled=True, k=s.semantic_k)})
    data = v0.model_dump()
    data.update(workflow=workflow.model_dump(), retrieval=retrieval.model_dump())
    harness = HarnessBundle.model_validate(data)
    return harness if skill_snapshot_id is None else with_skills(harness, skill_snapshot_id)


def with_skills(harness: HarnessBundle, skill_snapshot_id: str) -> HarnessBundle:
    """``harness`` with another skill snapshot (and the tool to invoke skills); nothing else changes."""
    tools = harness.tools
    if "invoke_skill" not in tools.enabled:
        enabled: tuple[ToolName, ...] = (*tools.enabled, "invoke_skill")
        tools = tools.model_copy(update={"enabled": enabled})
    data = harness.model_dump()
    data.update(tools=tools.model_dump(), skills=SkillLibraryRef(snapshot_id=skill_snapshot_id).model_dump())
    return HarnessBundle.model_validate(data)
