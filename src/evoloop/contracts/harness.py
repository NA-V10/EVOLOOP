"""The evolvable surface of an agent: the HarnessBundle (ADR-001).

An AgentVersion *is* a HarnessBundle, identified by its content hash. Model routing and execution limits are
deliberately *not* part of the bundle: they are experiment conditions, fairness-frozen in ``ExperimentConfig``, so
no candidate can express a change to them.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from evoloop.contracts.base import Contract
from evoloop.contracts.ids import Identifier, Probability
from evoloop.contracts.tools import ToolName

HARNESS_SCHEMA_VERSION = "harness/1"

LessonText = Annotated[str, StringConstraints(min_length=1, max_length=500)]
GuidanceText = Annotated[str, StringConstraints(min_length=1, max_length=1_000)]


class Instructions(Contract):
    system: Annotated[str, StringConstraints(min_length=1, max_length=8_000)]
    lessons: tuple[LessonText, ...] = Field(default=(), max_length=20)
    """Short generalised lessons injected after the system prompt."""


class PlanningPolicy(Contract):
    require_plan: bool = True
    plan_format: Literal["numbered", "bullets", "none"] = "numbered"
    max_plan_steps: Annotated[int, Field(ge=1, le=30)] = 8
    replan_on_test_failure: bool = True
    replan_after_steps: Annotated[int, Field(ge=1, le=200)] | None = None


class CommandPolicy(Contract):
    """Executables the agent may run inside the sandbox. Changes are HIGH risk (human approval)."""

    allowed_executables: tuple[Identifier, ...] = Field(min_length=1, max_length=40)
    deny_patterns: tuple[Annotated[str, StringConstraints(min_length=1, max_length=200)], ...] = ()


class ToolPolicy(Contract):
    enabled: tuple[ToolName, ...] = Field(min_length=1)
    guidance: dict[ToolName, GuidanceText] = Field(default_factory=dict)
    preference_order: tuple[ToolName, ...] = ()
    permissions: CommandPolicy

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if "finish" not in self.enabled:
            raise ValueError("the 'finish' tool cannot be disabled")
        if len(set(self.enabled)) != len(self.enabled):
            raise ValueError("duplicate tool in enabled")
        unknown = (set(self.preference_order) | set(self.guidance)) - set(self.enabled)
        if unknown:
            raise ValueError(f"guidance/preference_order reference disabled tools: {sorted(unknown)}")
        return self


class RetrievalChannel(Contract):
    enabled: bool = False
    k: Annotated[int, Field(ge=0, le=20)] = 0
    min_score: Probability = 0.0
    filters: dict[Identifier, Identifier] = Field(default_factory=dict)


class RetrievalPolicy(Contract):
    """Which memory the *agent* sees at run time. Improvement memory is learning-plane only."""

    episodic: RetrievalChannel = RetrievalChannel()
    semantic: RetrievalChannel = RetrievalChannel()
    procedural: RetrievalChannel = RetrievalChannel()
    injection_format: Literal["bulleted", "xml"] = "bulleted"


PhaseName = Literal["orient", "retrieve", "plan", "act", "verify", "reflect", "finish"]


class Phase(Contract):
    name: PhaseName
    max_steps: Annotated[int, Field(ge=1, le=200)]


class WorkflowConfig(Contract):
    phases: tuple[Phase, ...] = Field(min_length=1)
    reflect_on_failure: bool = False
    max_reflections: Annotated[int, Field(ge=0, le=3)] = 0
    verify_before_finish: bool = True

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        names = [p.name for p in self.phases]
        if len(names) != len(set(names)):
            raise ValueError("duplicate workflow phase")
        if "act" not in names or names[-1] != "finish":
            raise ValueError("workflow must contain 'act' and end with 'finish'")
        if self.reflect_on_failure != (self.max_reflections > 0):
            raise ValueError("reflect_on_failure requires max_reflections > 0 and vice versa")
        return self


class SkillLibraryRef(Contract):
    snapshot_id: Identifier | None = None
    """Skill snapshot made available to the agent; None means no skills."""


class HarnessBundle(Contract):
    schema_version: Literal["harness/1"] = "harness/1"
    instructions: Instructions
    planning: PlanningPolicy
    tools: ToolPolicy
    retrieval: RetrievalPolicy
    workflow: WorkflowConfig
    skills: SkillLibraryRef = SkillLibraryRef()

    @model_validator(mode="after")
    def _skills_need_tool(self) -> Self:
        if self.skills.snapshot_id is not None and "invoke_skill" not in self.tools.enabled:
            raise ValueError("a skill snapshot requires the 'invoke_skill' tool to be enabled")
        return self
