"""M0-T1 (round-trip), M0-T2 (strict, frozen)."""

from __future__ import annotations

import importlib
import pkgutil

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError

import evoloop.contracts
from evoloop.contracts.base import Contract
from evoloop.contracts.evaluation import VerifiedReward
from evoloop.contracts.events import TRAJECTORY_EVENT_ADAPTER, TestResultReceived
from evoloop.contracts.harness import HarnessBundle, Instructions, PlanningPolicy
from evoloop.contracts.memory import MEMORY_ITEM_ADAPTER
from evoloop.contracts.model import Usage
from evoloop.evaluation.reward import load_reward
from tests.factories import T0, all_examples, memory_items, trajectory, v0_bundle

EXAMPLES = all_examples()


def _contract_types() -> set[type[Contract]]:
    for mod in pkgutil.iter_modules(evoloop.contracts.__path__, "evoloop.contracts."):
        importlib.import_module(mod.name)
    found: set[type[Contract]] = set()
    stack = list(Contract.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if cls.__module__.startswith("evoloop.contracts.") and not cls.__name__.startswith("_"):
            found.add(cls)
    return found


def _roundtrip(inst: BaseModel) -> BaseModel:
    if isinstance(inst, VerifiedReward):
        return load_reward(inst.model_dump_json())
    return type(inst).model_validate_json(inst.model_dump_json())


def test_every_contract_has_an_example() -> None:
    missing = sorted(c.__name__ for c in _contract_types() - set(EXAMPLES))
    assert not missing, f"add example instances for: {missing}"


@pytest.mark.parametrize("inst", list(EXAMPLES.values()), ids=lambda i: type(i).__name__)
def test_json_roundtrip_is_identity(inst: BaseModel) -> None:
    assert _roundtrip(inst) == inst


@pytest.mark.parametrize("inst", list(EXAMPLES.values()), ids=lambda i: type(i).__name__)
def test_unknown_fields_rejected(inst: BaseModel) -> None:
    data = inst.model_dump(mode="json")
    data["unexpected_field"] = 1
    with pytest.raises(ValidationError):
        type(inst).model_validate(data)


@pytest.mark.parametrize("inst", list(EXAMPLES.values()), ids=lambda i: type(i).__name__)
def test_contracts_are_frozen(inst: BaseModel) -> None:
    field = next(iter(type(inst).model_fields))
    with pytest.raises(ValidationError):
        setattr(inst, field, getattr(inst, field))


def test_union_adapters_roundtrip() -> None:
    for event in trajectory().events:
        assert TRAJECTORY_EVENT_ADAPTER.validate_json(TRAJECTORY_EVENT_ADAPTER.dump_json(event)) == event
    for item in memory_items():
        assert MEMORY_ITEM_ADAPTER.validate_json(MEMORY_ITEM_ADAPTER.dump_json(item)) == item  # type: ignore[arg-type]


def test_naive_datetimes_rejected() -> None:
    data = trajectory().model_dump(mode="json")
    data["started_at"] = "2026-12-26T12:00:00"
    with pytest.raises(ValidationError):
        type(trajectory()).model_validate(data)


def test_event_seq_must_be_contiguous() -> None:
    traj = trajectory()
    data = traj.model_dump(mode="json")
    data["events"] = data["events"][1:]
    with pytest.raises(ValidationError, match="contiguous"):
        type(traj).model_validate(data)


# ---- property-based round-trips ---------------------------------------------------------------------------------
text = st.text(alphabet=st.characters(exclude_categories=("Cs",)), min_size=1, max_size=200)


@given(
    system=text,
    lessons=st.lists(st.text(alphabet=st.characters(exclude_categories=("Cs",)), min_size=1, max_size=100), max_size=5),
    max_plan_steps=st.integers(min_value=1, max_value=30),
    replan_after=st.none() | st.integers(min_value=1, max_value=200),
    fmt=st.sampled_from(["numbered", "bullets", "none"]),
)
def test_harness_bundle_roundtrip_property(
    system: str, lessons: list[str], max_plan_steps: int, replan_after: int | None, fmt: str
) -> None:
    base = v0_bundle()
    bundle = HarnessBundle.model_validate(
        {
            **base.model_dump(mode="json"),
            "instructions": Instructions(system=system, lessons=tuple(lessons)).model_dump(mode="json"),
            "planning": PlanningPolicy(
                max_plan_steps=max_plan_steps, replan_after_steps=replan_after, plan_format=fmt
            ).model_dump(mode="json"),  # type: ignore[arg-type]
        }
    )
    again = HarnessBundle.model_validate_json(bundle.model_dump_json())
    assert again == bundle
    assert again.content_hash() == bundle.content_hash()


@given(
    prompt=st.integers(min_value=0, max_value=10**9),
    completion=st.integers(min_value=0, max_value=10**9),
    data=st.data(),
)
def test_usage_roundtrip_and_addition(prompt: int, completion: int, data: st.DataObject) -> None:
    cached = data.draw(st.integers(min_value=0, max_value=prompt))
    reasoning = data.draw(st.integers(min_value=0, max_value=completion))
    u = Usage(prompt_tokens=prompt, completion_tokens=completion, cached_tokens=cached, reasoning_tokens=reasoning)
    assert Usage.model_validate_json(u.model_dump_json()) == u
    assert (u + u).total_tokens == 2 * u.total_tokens


@given(
    passed=st.integers(min_value=0, max_value=10_000),
    failed=st.integers(min_value=0, max_value=10_000),
    summary=st.text(alphabet=st.characters(exclude_categories=("Cs",)), max_size=280),
)
def test_event_roundtrip_property(passed: int, failed: int, summary: str) -> None:
    ev = TestResultReceived(trajectory_id="t", seq=0, ts=T0, passed=passed, failed=failed, errors=0, summary=summary)
    assert TRAJECTORY_EVENT_ADAPTER.validate_json(TRAJECTORY_EVENT_ADAPTER.dump_json(ev)) == ev
