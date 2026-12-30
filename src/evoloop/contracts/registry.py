"""The set of contracts exported as JSON Schema (``schemas/*.json``, M0-T3)."""

from __future__ import annotations

from typing import Any

from pydantic import TypeAdapter

from evoloop.contracts import (
    benchmark,
    candidate,
    evaluation,
    events,
    experience,
    experiment,
    harness,
    memory,
    meta,
    metrics,
    model,
    patch,
    sandbox,
    skill,
    study,
    task,
    tools,
    trajectory,
)

# Top-level documents exchanged between modules or persisted. Nested contracts appear via $defs.
SCHEMA_TARGETS: dict[str, Any] = {
    "TaskSpec": task.TaskSpec,
    "ExecutionLimits": task.ExecutionLimits,
    "SandboxSpec": sandbox.SandboxSpec,
    "BenchmarkManifest": benchmark.BenchmarkManifest,
    "SplitSpec": benchmark.SplitSpec,
    "SplitAssignment": benchmark.SplitAssignment,
    "ModelConfig": model.ModelConfig,
    "ChatRequest": model.ChatRequest,
    "ChatResponse": model.ChatResponse,
    "ToolCall": tools.ToolCall,
    "ToolResult": tools.ToolResult,
    "HarnessBundle": harness.HarnessBundle,
    "HarnessPatch": patch.HarnessPatch,
    "TrajectoryEvent": events.TrajectoryEvent,
    "Trajectory": trajectory.Trajectory,
    "RunResult": trajectory.RunResult,
    "Experience": experience.Experience,
    "Skill": skill.Skill,
    "SkillTrial": skill.SkillTrial,
    "MemoryItem": memory.MemoryItem,
    "RetrievalQuery": memory.RetrievalQuery,
    "RetrievalResult": memory.RetrievalResult,
    "MemorySnapshot": memory.MemorySnapshot,
    "Candidate": candidate.Candidate,
    "LearningContext": meta.LearningContext,
    "StrategyChoice": meta.StrategyChoice,
    "LearningPolicyRecord": meta.LearningPolicyRecord,
    "PolicyState": meta.PolicyState,
    "EvaluationRequest": evaluation.EvaluationRequest,
    "TaskEvaluation": evaluation.TaskEvaluation,
    "EvaluationComparison": evaluation.EvaluationComparison,
    "VerifiedReward": evaluation.VerifiedReward,
    "Promotion": evaluation.Promotion,
    "ExperimentConfig": experiment.ExperimentConfig,
    "MetricsSnapshot": metrics.MetricsSnapshot,
    "StudyPlan": study.StudyPlan,
    "EnvironmentManifest": study.EnvironmentManifest,
    "CheckpointResult": study.CheckpointResult,
}


def json_schema_for(name: str) -> dict[str, Any]:
    target = SCHEMA_TARGETS[name]
    schema: dict[str, Any] = TypeAdapter(target).json_schema(mode="validation")
    schema["$id"] = f"https://evoloop.local/schemas/{name}.json"
    return schema
