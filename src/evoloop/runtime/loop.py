"""The agent loop: a state machine that interprets a HarnessBundle (ADR-001, ADR-005).

Phases (each optional except ``act`` and ``finish``, per WorkflowConfig):
  retrieve  query enabled memory channels once and inject the results into the system prompt.
  plan      one tool-less model call producing a plan (PlanningPolicy), recorded as ``plan_created``.
  orient/act/verify  the tool loop. Steps before the first file modification count as orient, later steps as act.
            When a phase's step budget is used up, the agent gets one nudge. The hard step cap is
            min(limits.max_steps, sum of the orient/act/verify/reflect phase budgets).
  finish    ``finish`` is gated: if ``verify_before_finish`` and files changed since the last visible test run,
            the agent is told to run the tests first. If the last run failed and reflection is enabled, one
            tool-less reflection call is made (``recovery_attempted``) instead of finishing.
Termination: FINISHED (finish accepted), BUDGET_EXCEEDED, AGENT_ERROR (repeated invalid or tool-less replies),
SAFETY_STOP (repeated policy violations), ENV_ERROR (sandbox/provider/repository failure).
Every event is redacted before it reaches the sink; tool output is redacted before the model sees it.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from evoloop.contracts.enums import MemoryType, RunOutcome, Workload
from evoloop.contracts.events import (
    ContextRetrieved,
    ErrorEncountered,
    FileModified,
    ModelCalled,
    PlanCreated,
    PolicyViolation,
    RecoveryAttempted,
    SkillInvoked,
    TaskCompleted,
    TaskReceived,
    TestExecuted,
    TestResultReceived,
    ToolInvoked,
    ToolResponseReceived,
    ToolSelected,
    TrajectoryEvent,
)
from evoloop.contracts.harness import HarnessBundle
from evoloop.contracts.ids import new_id
from evoloop.contracts.memory import RetrievalQuery, RetrievedItem
from evoloop.contracts.model import ChatMessage, ChatRequest, ChatResponse, ModelConfig, ToolSchema
from evoloop.contracts.protocols import ArtifactStore, EventSink, MemoryView, ModelProvider
from evoloop.contracts.skill import SkillLibrary
from evoloop.contracts.task import ExecutionLimits, TaskSpec
from evoloop.contracts.tools import ToolName
from evoloop.contracts.trajectory import RunResult
from evoloop.runtime.budget import BudgetGuard
from evoloop.runtime.redaction import Redactor
from evoloop.runtime.repos import LocalRepoResolver, RepositoryError
from evoloop.runtime.sandbox.base import Sandbox, SandboxError, SandboxFactory, final_patch
from evoloop.runtime.tools import (
    ToolArgumentError,
    ToolExecutor,
    ToolOutcome,
    tool_schemas,
    truncate_for_model,
    unified_diff,
    validate_arguments,
)

NUDGE_NO_TOOL = "Respond with a tool call. When the task is complete, call finish with a short summary."
REFLECT_PROMPT = (
    "Your visible tests are still failing. In 2-4 sentences, state what went wrong and what you will do "
    "differently. Do not call tools in this reply."
)
TOOL_PHASES = ("orient", "act", "verify", "reflect")
_PLAN_LINE = re.compile(r"^\s*(?:\d+[.)]|[-*\u2022])\s+(.+?)\s*$")


@dataclass(frozen=True)
class LoopSettings:
    max_consecutive_no_tool: int = 3
    max_consecutive_invalid: int = 5
    max_policy_violations: int = 3
    wall_grace_s: float = 5.0


@dataclass
class RunInfo:
    """Facts about a run that are not part of RunResult but belong in the trajectory header."""

    started_at: datetime
    ended_at: datetime | None = None
    sandbox_image_id: str | None = None
    sandbox_ms: float = 0.0
    finish_summary: str = ""


class _ProviderFailureError(Exception):
    pass


@dataclass
class _State:
    trajectory_id: str
    sink: EventSink
    budget: BudgetGuard
    seed: int
    info: RunInfo
    seq: int = 0
    no_tool: int = 0
    invalid: int = 0
    policy_violations: int = 0
    reflections: int = 0
    modified: bool = False
    dirty_since_test: bool = False
    last_tests_failed: bool = False
    pending_reflection: bool = False
    nudged: set[str] = field(default_factory=set)
    skills: SkillLibrary | None = None
    orient_steps: int = 0
    act_steps: int = 0


def parse_plan(text: str, max_steps: int) -> tuple[str, ...]:
    steps = [m.group(1)[:500] for line in text.splitlines() if (m := _PLAN_LINE.match(line))]
    return tuple(steps[:max_steps])


def render_skills(library: SkillLibrary) -> str:
    lines = ["Validated skills (call invoke_skill with skill_id and string inputs; each runs read-only steps):"]
    for s in library.skills:
        inputs = ", ".join(sorted(s.input_schema.get("properties", {}))) or "none"
        lines.append(f"- {s.name}: {s.description} When: {s.trigger.description} Inputs: {inputs}.")
    return "\n".join(lines)


def render_system(harness: HarnessBundle, retrieved: list[RetrievedItem], skills: SkillLibrary | None = None) -> str:
    parts = [harness.instructions.system.strip()]
    if harness.instructions.lessons:
        parts.append("Lessons from previous tasks:\n" + "\n".join(f"- {x}" for x in harness.instructions.lessons))
    if retrieved:
        if harness.retrieval.injection_format == "xml":
            body = "\n".join(
                f'<memory type="{i.memory_type.value}" score="{i.score:.2f}">{i.text}</memory>' for i in retrieved
            )
        else:
            body = "\n".join(f"- ({i.memory_type.value}, {i.score:.2f}) {i.text}" for i in retrieved)
        parts.append("Relevant memory from earlier work (may be wrong; verify before relying on it):\n" + body)
    if skills is not None and skills.skills:
        parts.append(render_skills(skills))
    return "\n\n".join(parts)


def render_task(task: TaskSpec) -> str:
    return (
        f"Task {task.task_id} in repository {task.repository.name}.\n\n{task.statement_md.strip()}\n\n"
        f"Visible tests: `{' '.join(task.visible_test_command)}` (run them with the run_tests tool)."
    )


class AgentLoop:
    def __init__(
        self,
        provider: ModelProvider,
        coder_config: ModelConfig,
        sandbox_factory: SandboxFactory,
        repos: LocalRepoResolver,
        artifacts: ArtifactStore,
        redactor: Redactor,
        *,
        settings: LoopSettings | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        monotonic: Callable[[], float] = time.monotonic,
        id_factory: Callable[[], str] = new_id,
    ) -> None:
        if coder_config.workload is not Workload.CODER:
            raise ValueError("the agent loop needs the coder model config")
        self.provider = provider
        self.coder_config = coder_config
        self._coder_hash = coder_config.content_hash()
        self.factory = sandbox_factory
        self.repos = repos
        self.artifacts = artifacts
        self.redactor = redactor
        self.settings = settings or LoopSettings()
        self._clock = clock
        self._monotonic = monotonic
        self._new_id = id_factory

    # ------------------------------------------------------------------ public API
    async def run(
        self,
        task: TaskSpec,
        harness: HarnessBundle,
        memory: MemoryView,
        limits: ExecutionLimits,
        sink: EventSink,
        seed: int,
        skills: SkillLibrary | None = None,
    ) -> RunResult:
        result, _ = await self.run_detailed(task, harness, memory, limits, sink, seed, skills)
        return result

    async def run_detailed(
        self,
        task: TaskSpec,
        harness: HarnessBundle,
        memory: MemoryView,
        limits: ExecutionLimits,
        sink: EventSink,
        seed: int,
        skills: SkillLibrary | None = None,
    ) -> tuple[RunResult, RunInfo]:
        wanted = harness.skills.snapshot_id
        if (skills.snapshot_id if skills is not None else None) != wanted:
            raise ValueError(f"the harness names skill snapshot {wanted!r}; the library given does not match")
        st = _State(self._new_id(), sink, BudgetGuard(limits, self._monotonic), seed, RunInfo(self._clock()))
        st.skills = skills
        start = self._monotonic()
        await self._emit(
            st,
            TaskReceived,
            task_id=task.task_id,
            agent_version_hash=harness.content_hash(),
            summary=task.statement_md.strip()[:280],
        )
        outcome, patch_ref = await self._drive(st, task, harness, memory, limits)
        await self._emit(
            st, TaskCompleted, outcome=outcome, final_patch_ref=patch_ref, summary=st.info.finish_summary[:280]
        )
        await sink.finalize(outcome)
        st.info.ended_at = self._clock()
        result = RunResult(
            trajectory_id=st.trajectory_id,
            outcome=outcome,
            final_patch_ref=patch_ref,
            usage=st.budget.usage,
            cost_usd=st.budget.cost_usd,
            wall_ms=(self._monotonic() - start) * 1000,
        )
        return result, st.info

    # ------------------------------------------------------------------ plumbing
    async def _emit(self, st: _State, cls: type[Any], **fields: Any) -> None:
        event: TrajectoryEvent = cls(trajectory_id=st.trajectory_id, seq=st.seq, ts=self._clock(), **fields)
        await st.sink.emit(self.redactor.event(event))
        st.seq += 1

    async def _error(self, st: _State, source: str, message: str) -> None:
        await self._emit(st, ErrorEncountered, source=source, message=self.redactor.text(message)[:2000])

    async def _call(self, st: _State, messages: list[ChatMessage], tools: tuple[ToolSchema, ...]) -> ChatResponse:
        request = ChatRequest(
            workload=Workload.CODER,
            model_config_hash=self._coder_hash,
            messages=tuple(messages),
            tools=tools,
            seed=st.seed,
        )
        try:
            response = await self.provider.complete(request)
        except Exception as exc:
            raise _ProviderFailureError(f"{type(exc).__name__}: {exc}") from exc
        st.budget.add_usage(response.usage, response.cost_usd)
        await self._emit(
            st,
            ModelCalled,
            workload=Workload.CODER,
            model_id_reported=response.model_id_reported,
            usage=response.usage,
            latency_ms=response.latency_ms,
            cost_usd=response.cost_usd,
        )
        return response

    # ------------------------------------------------------------------ run driver
    async def _drive(
        self, st: _State, task: TaskSpec, harness: HarnessBundle, memory: MemoryView, limits: ExecutionLimits
    ) -> tuple[RunOutcome, str | None]:
        try:
            repo_tar = self.repos.tar(task.repository)
        except RepositoryError as exc:
            await self._error(st, "sandbox", f"repository unavailable: {exc}")
            return RunOutcome.ENV_ERROR, None
        try:
            sandbox = await self.factory.create(repo_tar, st.trajectory_id)
        except SandboxError as exc:
            await self._error(st, "sandbox", f"sandbox creation failed: {exc}")
            return RunOutcome.ENV_ERROR, None
        st.info.sandbox_image_id = sandbox.image_id
        outcome = RunOutcome.ENV_ERROR
        patch_ref: str | None = None
        try:
            try:
                async with asyncio.timeout(limits.wall_seconds + self.settings.wall_grace_s):
                    outcome = await self._loop(st, task, harness, memory, sandbox)
            except TimeoutError:
                await self._error(st, "agent", f"wall-clock limit reached ({limits.wall_seconds}s)")
                outcome = RunOutcome.BUDGET_EXCEEDED
            except _ProviderFailureError as exc:
                await self._error(st, "provider", str(exc))
                outcome = RunOutcome.ENV_ERROR
            except SandboxError as exc:
                await self._error(st, "sandbox", str(exc))
                outcome = RunOutcome.ENV_ERROR
            try:
                patch, truncated = await final_patch(sandbox)
                if truncated:
                    await self._error(st, "sandbox", "final patch exceeds the output cap; not recorded")
                elif patch:
                    patch_ref = self.artifacts.put(self.redactor.redact_bytes(patch.encode("utf-8")), "text/x-diff")
            except SandboxError as exc:
                await self._error(st, "sandbox", f"could not extract final patch: {exc}")
                outcome = RunOutcome.ENV_ERROR if outcome is RunOutcome.FINISHED else outcome
        finally:
            await sandbox.close()
        return outcome, patch_ref

    async def _retrieve(
        self, st: _State, task: TaskSpec, harness: HarnessBundle, memory: MemoryView
    ) -> list[RetrievedItem]:
        items: list[RetrievedItem] = []
        channels = (
            (MemoryType.EPISODIC, harness.retrieval.episodic),
            (MemoryType.SEMANTIC, harness.retrieval.semantic),
            (MemoryType.PROCEDURAL, harness.retrieval.procedural),
        )
        for mtype, channel in channels:
            if not channel.enabled or channel.k == 0:
                continue
            query = RetrievalQuery(
                text=task.statement_md[:8000],
                memory_types=(mtype,),
                filters=channel.filters,
                k=channel.k,
                min_score=channel.min_score,
                snapshot_id=memory.snapshot_id,
            )
            try:
                result = await memory.retrieve(query)
            except Exception as exc:  # memory is advisory: a failure must not abort the run
                await self._error(st, "tool", f"memory retrieval failed ({mtype.value}): {exc}")
                continue
            items.extend(result.items)
            await self._emit(
                st,
                ContextRetrieved,
                retrieval_id=result.retrieval_id,
                item_ids=tuple(i.item_id for i in result.items),
                summary=f"{len(result.items)} {mtype.value} item(s)",
            )
        return items

    async def _loop(
        self, st: _State, task: TaskSpec, harness: HarnessBundle, memory: MemoryView, sandbox: Sandbox
    ) -> RunOutcome:
        executor = ToolExecutor(sandbox, task, harness, st.budget, st.skills)
        enabled: tuple[ToolName, ...] = tuple(
            t for t in harness.tools.enabled if t != "invoke_skill" or harness.skills.snapshot_id is not None
        )
        schemas = tool_schemas(enabled, harness.tools.guidance)
        phases: dict[str, int] = {p.name: p.max_steps for p in harness.workflow.phases}
        step_cap = min(st.budget.limits.max_steps, sum(phases.get(p, 0) for p in TOOL_PHASES) or 1)

        retrieved = await self._retrieve(st, task, harness, memory) if "retrieve" in phases else []
        messages = [
            ChatMessage(role="system", content=render_system(harness, retrieved, st.skills)),
            ChatMessage(role="user", content=render_task(task)),
        ]

        planning = harness.planning
        if planning.require_plan and planning.plan_format != "none" and "plan" in phases:
            style = "numbered list" if planning.plan_format == "numbered" else "bulleted list"
            prompt = (
                f"Before using any tools, write a plan as a {style} of at most {planning.max_plan_steps} "
                "steps. Reply with the plan only."
            )
            messages.append(ChatMessage(role="user", content=prompt))
            reply = await self._call(st, messages, ())
            messages.append(ChatMessage(role="assistant", content=reply.message.content))
            steps = parse_plan(reply.message.content, planning.max_plan_steps)
            if steps:
                await self._emit(st, PlanCreated, steps=steps, summary=f"{len(steps)}-step plan")
            else:
                await self._error(st, "agent", "no parseable plan was produced")
            messages.append(ChatMessage(role="user", content="Now carry out the plan using the tools."))

        while True:
            reason = st.budget.exceeded()
            if reason is None and st.budget.steps >= step_cap:
                reason = f"workflow step budget reached ({step_cap} steps)"
            if reason is not None:
                await self._error(st, "agent", reason)
                return RunOutcome.BUDGET_EXCEEDED
            response = await self._call(st, messages, schemas)
            messages.append(
                ChatMessage(role="assistant", content=response.message.content, tool_calls=response.tool_calls)
            )
            if not response.tool_calls:
                st.budget.add_step()
                st.no_tool += 1
                if st.no_tool >= self.settings.max_consecutive_no_tool:
                    await self._error(st, "agent", f"{st.no_tool} consecutive replies without a tool call")
                    return RunOutcome.AGENT_ERROR
                messages.append(ChatMessage(role="user", content=NUDGE_NO_TOOL))
                continue
            st.no_tool = 0
            finished = False
            for call in response.tool_calls:
                if finished or st.budget.exceeded() is not None or st.budget.steps >= step_cap:
                    messages.append(
                        ChatMessage(role="tool", tool_call_id=call.call_id, content="not executed: the run is ending")
                    )
                    continue
                st.budget.add_step()
                text, finished = await self._handle_call(
                    st, executor, enabled, harness, call.call_id, call.name, call.arguments
                )
                messages.append(ChatMessage(role="tool", tool_call_id=call.call_id, content=text))
            if finished:
                return RunOutcome.FINISHED
            if st.policy_violations >= self.settings.max_policy_violations:
                await self._error(st, "agent", f"{st.policy_violations} command/path policy violations")
                return RunOutcome.SAFETY_STOP
            if st.invalid >= self.settings.max_consecutive_invalid:
                await self._error(st, "agent", f"{st.invalid} consecutive invalid tool calls")
                return RunOutcome.AGENT_ERROR
            if st.pending_reflection:
                st.pending_reflection = False
                messages.append(ChatMessage(role="user", content=REFLECT_PROMPT))
                reflection = await self._call(st, messages, ())
                text = reflection.message.content.strip() or "(empty reflection)"
                messages.append(ChatMessage(role="assistant", content=text))
                await self._emit(
                    st,
                    RecoveryAttempted,
                    strategy=self.redactor.text(text)[:500],
                    summary="reflection after failing visible tests",
                )
            self._phase_nudges(st, phases, messages)

    def _phase_nudges(self, st: _State, phases: dict[str, int], messages: list[ChatMessage]) -> None:
        if not st.modified and "orient" in phases and st.orient_steps >= phases["orient"] and "orient" not in st.nudged:
            st.nudged.add("orient")
            messages.append(
                ChatMessage(role="user", content="You have used your exploration budget. Start making the change now.")
            )
        if st.modified and "act" in phases and st.act_steps >= phases["act"] and "act" not in st.nudged:
            st.nudged.add("act")
            messages.append(
                ChatMessage(role="user", content="You have used your editing budget. Run the visible tests and finish.")
            )

    async def _handle_call(
        self,
        st: _State,
        executor: ToolExecutor,
        enabled: tuple[ToolName, ...],
        harness: HarnessBundle,
        call_id: str,
        name: str,
        arguments: dict[str, Any] | None,
    ) -> tuple[str, bool]:
        try:
            tool, args, rationale = validate_arguments(name, arguments)
            if tool not in enabled:
                raise ToolArgumentError(f"tool {tool!r} is not enabled in this harness")
        except ToolArgumentError as exc:
            st.invalid += 1
            await self._error(st, "agent", f"invalid call to {name[:64]!r}: {exc}")
            return f"error: {exc}", False
        st.invalid = 0
        if st.modified:
            st.act_steps += 1
        else:
            st.orient_steps += 1
        preview = self.redactor.text(json.dumps(args, ensure_ascii=False, sort_keys=True))
        args_ref = self.artifacts.put(preview.encode("utf-8"), "application/json") if len(preview) > 2000 else None
        await self._emit(st, ToolSelected, call_id=call_id, tool=tool, rationale=self.redactor.text(rationale))
        await self._emit(
            st, ToolInvoked, call_id=call_id, tool=tool, arguments_preview=preview[:2000], arguments_ref=args_ref
        )
        if tool == "finish":
            return await self._finish(st, harness, call_id, args)
        outcome = await executor.execute(tool, args)
        return await self._record(st, call_id, tool, outcome), False

    async def _finish(self, st: _State, harness: HarnessBundle, call_id: str, args: dict[str, Any]) -> tuple[str, bool]:
        wf = harness.workflow
        if wf.verify_before_finish and st.dirty_since_test:
            text = "Finish declined: you changed files since the last visible test run. Run run_tests first."
            await self._emit(st, ToolResponseReceived, call_id=call_id, summary="finish declined (unverified)")
            return text, False
        if st.last_tests_failed and wf.reflect_on_failure and st.reflections < wf.max_reflections:
            st.reflections += 1
            st.pending_reflection = True
            await self._emit(st, ToolResponseReceived, call_id=call_id, summary="finish declined (tests failing)")
            return "Finish declined: the visible tests are failing. You will be asked to reflect first.", False
        st.info.finish_summary = self.redactor.text(str(args.get("summary", "")))
        await self._emit(st, ToolResponseReceived, call_id=call_id, summary="finish accepted")
        return "finish accepted", True

    async def _record(self, st: _State, call_id: str, tool: ToolName, outcome: ToolOutcome) -> str:
        st.info.sandbox_ms += outcome.duration_ms
        text = self.redactor.text(outcome.text)
        output_ref = self.artifacts.put(text.encode("utf-8"), "text/plain")
        if outcome.policy is not None and not outcome.policy.allowed:
            st.policy_violations += 1
            await self._emit(
                st,
                PolicyViolation,
                call_id=call_id,
                rule=outcome.policy.rule,
                detail=self.redactor.text(outcome.policy.detail)[:1000],
            )
        shown = truncate_for_model(text)
        await self._emit(
            st,
            ToolResponseReceived,
            call_id=call_id,
            exit_code=outcome.exit_code,
            output_ref=output_ref,
            truncated=outcome.truncated or shown != text,
            duration_ms=outcome.duration_ms,
            summary=text.splitlines()[0][:280] if text else "",
        )
        if outcome.file_write is not None:
            diff, added, removed = unified_diff(outcome.file_write)
            diff_ref = self.artifacts.put(self.redactor.text(diff).encode("utf-8"), "text/x-diff")
            await self._emit(
                st,
                FileModified,
                path=outcome.file_write.path,
                diff_ref=diff_ref,
                lines_added=added,
                lines_removed=removed,
            )
            st.modified = st.dirty_since_test = True
        if (tool == "run_command" and outcome.policy is None) or outcome.extra.get("mutating"):
            st.dirty_since_test = True  # a command may have changed files; require a fresh test run
        if tool == "invoke_skill" and "skill_id" in outcome.extra:
            await self._emit(
                st,
                SkillInvoked,
                skill_id=outcome.extra["skill_id"],
                skill_version=outcome.extra["skill_version"],
                summary="skill failed" if outcome.is_error else "skill completed",
            )
        if outcome.test_command is not None and outcome.test_summary is not None:
            summary = outcome.test_summary
            await self._emit(st, TestExecuted, command=outcome.test_command)
            await self._emit(
                st,
                TestResultReceived,
                passed=summary.passed,
                failed=summary.failed,
                errors=summary.errors,
                report_ref=output_ref,
                summary=f"{summary.passed} passed, {summary.failed} failed, {summary.errors} errors",
            )
            st.dirty_since_test = False
            st.last_tests_failed = not summary.all_passed
        return shown
