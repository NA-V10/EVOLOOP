"""Sandbox specification: an experiment condition, fairness-frozen like model routing and limits."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from evoloop.contracts.base import Contract


class SandboxSpec(Contract):
    schema_version: Literal["sandbox/1"] = "sandbox/1"
    image: Annotated[str, StringConstraints(min_length=1, max_length=200)] = "evoloop/agent-sandbox:1"
    network: Literal["none"] = "none"
    """Only 'none' is representable: agent containers never get network access."""
    cpus: Annotated[float, Field(gt=0.0, le=8.0)] = 1.0
    memory_mb: Annotated[int, Field(ge=128, le=16_384)] = 1024
    pids_limit: Annotated[int, Field(ge=16, le=4_096)] = 256
    tmp_mb: Annotated[int, Field(ge=16, le=4_096)] = 256
    workspace_mb: Annotated[int, Field(ge=16, le=8_192)] = 512
    uid: Annotated[int, Field(ge=1000)] = 10001
    """Non-root uid; values below 1000 (including root) are not representable."""
    max_output_bytes: Annotated[int, Field(ge=1_024, le=10_000_000)] = 262_144
    """Per-stream cap on captured stdout/stderr; the remainder is counted and discarded."""
