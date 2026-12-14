"""Bounded specialist invocation contracts and deterministic fake provider.

This is the first worker-runtime increment: typed immutable descriptors,
request/response envelopes, strict JSON boundaries, and a deterministic
provider for offline contract tests. It does not call live models, execute
tools, or grant capability/dispatch authority.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Protocol


DESCRIPTOR_SCHEMA = "adgi-expert-descriptor-v1"
REQUEST_SCHEMA = "adgi-expert-invocation-request-v1"
RESPONSE_SCHEMA = "adgi-expert-invocation-response-v1"

MAX_CONTEXT_BYTES = 64_000
MAX_OUTPUT_BYTES = 32_000
MAX_OBJECTIVE_BYTES = 8_000
MAX_JSON_DEPTH = 64


class ExpertWorkerContractError(ValueError):
    """Raised when an expert invocation violates its static contract."""


def _normalize_json(value: Any, path: str = "$", depth: int = 0) -> Any:
    """Copy bounded-depth JSON data while rejecting coercions and non-string keys."""
    if depth > MAX_JSON_DEPTH:
        raise ExpertWorkerContractError(f"{path} exceeds maximum JSON nesting depth")
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ExpertWorkerContractError(f"{path} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        normalized = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ExpertWorkerContractError(f"{path} contains a non-string object key")
            normalized[key] = _normalize_json(item, f"{path}.{key}", depth + 1)
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize_json(item, f"{path}[{index}]", depth + 1)
                for index, item in enumerate(value)]
    raise ExpertWorkerContractError(f"{path} contains a non-JSON value")


def _freeze_json(value: Any) -> Any:
    """Recursively freeze a normalized JSON snapshot."""
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: Any) -> Any:
    """Return a detached, ordinary JSON-compatible copy."""
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json(value: Any) -> str:
    try:
        normalized = _normalize_json(value)
        return json.dumps(normalized, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ExpertWorkerContractError("value must be finite JSON data") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _bounded_text(value: Any, field: str, limit: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExpertWorkerContractError(f"{field} must be a non-empty string")
    try:
        encoded_size = len(value.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise ExpertWorkerContractError(f"{field} is not valid UTF-8 text") from exc
    if encoded_size > limit:
        raise ExpertWorkerContractError(f"{field} exceeds {limit} bytes")
    return value


def _json_object(value: Any, field: str, limit: int) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ExpertWorkerContractError(f"{field} must be an object")
    copied = _normalize_json(value, field)
    if not isinstance(copied, dict):
        raise ExpertWorkerContractError(f"{field} must be an object")
    if len(_canonical_json(copied).encode("utf-8")) > limit:
        raise ExpertWorkerContractError(f"{field} exceeds {limit} bytes")
    return copied


@dataclass(frozen=True)
class ExpertDescriptor:
    expert_id: str
    version: str
    domain: str
    input_schema_version: str
    output_schema_version: str
    execution_class: str
    max_context_bytes: int = MAX_CONTEXT_BYTES
    max_output_bytes: int = MAX_OUTPUT_BYTES

    def __post_init__(self) -> None:
        for name in ("expert_id", "version", "domain", "input_schema_version",
                     "output_schema_version"):
            _bounded_text(getattr(self, name), name, 256)
        if (not isinstance(self.execution_class, str)
                or self.execution_class not in {"read_only", "advisory", "simulation_only"}):
            raise ExpertWorkerContractError("unsupported expert execution_class")
        if type(self.max_context_bytes) is not int or not 1 <= self.max_context_bytes <= MAX_CONTEXT_BYTES:
            raise ExpertWorkerContractError("max_context_bytes is outside the platform ceiling")
        if type(self.max_output_bytes) is not int or not 1 <= self.max_output_bytes <= MAX_OUTPUT_BYTES:
            raise ExpertWorkerContractError("max_output_bytes is outside the platform ceiling")


# Code-controlled registry. Callers cannot register or override descriptors.
EXPERT_DESCRIPTORS: Mapping[str, ExpertDescriptor] = MappingProxyType({
    "hr_policy_expert": ExpertDescriptor(
        "hr_policy_expert", "1.0.0", "hr_policy", "adgi-expert-input-v1",
        "adgi-expert-output-v1", "advisory"),
    "software_engineering_expert": ExpertDescriptor(
        "software_engineering_expert", "1.0.0", "software_engineering",
        "adgi-expert-input-v1", "adgi-expert-output-v1", "advisory"),
    "data_analysis_expert": ExpertDescriptor(
        "data_analysis_expert", "1.0.0", "data_analysis", "adgi-expert-input-v1",
        "adgi-expert-output-v1", "advisory"),
    "planning_optimization_expert": ExpertDescriptor(
        "planning_optimization_expert", "1.0.0", "planning_optimization",
        "adgi-expert-input-v1", "adgi-expert-output-v1", "simulation_only"),
    "research_expert": ExpertDescriptor(
        "research_expert", "1.0.0", "research", "adgi-expert-input-v1",
        "adgi-expert-output-v1", "advisory"),
})


@dataclass(frozen=True)
class ExpertInvocationRequest:
    run_id: str
    task_id: str
    work_item_id: str
    attempt_id: str
    expert_id: str
    expert_version: str
    objective: str
    constraints: tuple[str, ...]
    context: Mapping[str, Any]
    dependency_artifacts: Mapping[str, Any]
    request_digest: str

    @classmethod
    def create(cls, *, run_id: str, task_id: str, work_item_id: str,
               attempt_id: str, expert_id: str, expert_version: str,
               objective: str, constraints: list[str] | tuple[str, ...] = (),
               context: Mapping[str, Any] | None = None,
               dependency_artifacts: Mapping[str, Any] | None = None) -> "ExpertInvocationRequest":
        descriptor = EXPERT_DESCRIPTORS.get(expert_id)
        if descriptor is None:
            raise ExpertWorkerContractError("unknown expert_id")
        if expert_version != descriptor.version:
            raise ExpertWorkerContractError("stale or unknown expert version")
        ids = {
            "run_id": run_id, "task_id": task_id, "work_item_id": work_item_id,
            "attempt_id": attempt_id,
        }
        for field, value in ids.items():
            _bounded_text(value, field, 256)
        objective = _bounded_text(objective, "objective", MAX_OBJECTIVE_BYTES)
        if not isinstance(constraints, (list, tuple)) or any(
                not isinstance(item, str) or not item.strip() for item in constraints):
            raise ExpertWorkerContractError("constraints must be strings")
        context_copy = _json_object({} if context is None else context, "context", descriptor.max_context_bytes)
        dependencies_copy = _json_object(
            {} if dependency_artifacts is None else dependency_artifacts,
            "dependency_artifacts", descriptor.max_context_bytes)
        body = {
            "schema": REQUEST_SCHEMA, **ids, "expert_id": expert_id,
            "expert_version": expert_version, "objective": objective,
            "constraints": list(constraints), "context": context_copy,
            "dependency_artifacts": dependencies_copy,
            "input_schema_version": descriptor.input_schema_version,
            "output_schema_version": descriptor.output_schema_version,
        }
        return cls(**ids, expert_id=expert_id, expert_version=expert_version,
                   objective=objective, constraints=tuple(constraints),
                   context=_freeze_json(context_copy),
                   dependency_artifacts=_freeze_json(dependencies_copy),
                   request_digest=_digest(body))

    def to_dict(self) -> dict[str, Any]:
        descriptor = EXPERT_DESCRIPTORS.get(self.expert_id)
        if descriptor is None or descriptor.version != self.expert_version:
            raise ExpertWorkerContractError("expert descriptor is missing or stale")
        return {
            "schema": REQUEST_SCHEMA,
            "input_schema_version": descriptor.input_schema_version,
            "output_schema_version": descriptor.output_schema_version,
            "run_id": self.run_id,
            "task_id": self.task_id, "work_item_id": self.work_item_id,
            "attempt_id": self.attempt_id, "expert_id": self.expert_id,
            "expert_version": self.expert_version, "objective": self.objective,
            "constraints": list(self.constraints),
            "context": _thaw_json(self.context),
            "dependency_artifacts": _thaw_json(self.dependency_artifacts),
            "request_digest": self.request_digest,
        }


@dataclass(frozen=True)
class ExpertInvocationResponse:
    status: str
    output: Mapping[str, Any]
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (not isinstance(self.status, str)
                or self.status not in {"succeeded", "refused", "provider_failed", "invalid_output"}):
            raise ExpertWorkerContractError("unsupported provider response status")
        copied = _json_object(self.output, "provider output", MAX_OUTPUT_BYTES)
        object.__setattr__(self, "output", _freeze_json(copied))
        if not isinstance(self.limitations, tuple) or any(
                not isinstance(item, str) for item in self.limitations):
            raise ExpertWorkerContractError("limitations must be a tuple of strings")


class ExpertWorkerProvider(Protocol):
    def invoke_expert(self, request: ExpertInvocationRequest) -> ExpertInvocationResponse:
        """Return an untrusted structured candidate; never dispatch capabilities."""


class DeterministicFakeExpertProvider:
    """Offline fake provider with deterministic, caller-supplied fixtures."""

    def __init__(self, fixtures: Mapping[str, Mapping[str, Any]] | None = None) -> None:
        if fixtures is not None and not isinstance(fixtures, Mapping):
            raise ExpertWorkerContractError("fixtures must be an object")
        fixture_source = {} if fixtures is None else fixtures
        self._fixtures = {
            key: _json_object(value, f"fixture[{key}]", MAX_OUTPUT_BYTES)
            for key, value in fixture_source.items()
            if isinstance(key, str)
        }
        if len(self._fixtures) != len(fixture_source):
            raise ExpertWorkerContractError("fixture keys must be strings")
        self.calls: list[str] = []

    def invoke_expert(self, request: ExpertInvocationRequest) -> ExpertInvocationResponse:
        if not isinstance(request, ExpertInvocationRequest):
            raise ExpertWorkerContractError("provider requires ExpertInvocationRequest")
        self.calls.append(request.work_item_id)
        fixture = self._fixtures.get(request.work_item_id)
        if fixture is None:
            return ExpertInvocationResponse(
                status="succeeded",
                output={
                    "answer": f"FAKE_ONLY: {request.objective}",
                    "claims": [],
                    "evidence_references": [],
                    "provider_mode": "deterministic_fake",
                },
                limitations=("synthetic fixture; not a real expert inference",),
            )
        return ExpertInvocationResponse(
            status="succeeded", output=fixture,
            limitations=("synthetic fixture; not a real expert inference",),
        )


def _validated_request_snapshot(
    request: ExpertInvocationRequest,
) -> ExpertInvocationRequest:
    """Rebuild and verify a detached immutable request before crossing provider boundary."""
    if not isinstance(request, ExpertInvocationRequest):
        raise ExpertWorkerContractError("provider requires ExpertInvocationRequest")
    payload = request.to_dict()
    supplied_digest = payload.pop("request_digest")
    validated = ExpertInvocationRequest.create(
        run_id=payload["run_id"],
        task_id=payload["task_id"],
        work_item_id=payload["work_item_id"],
        attempt_id=payload["attempt_id"],
        expert_id=payload["expert_id"],
        expert_version=payload["expert_version"],
        objective=payload["objective"],
        constraints=payload["constraints"],
        context=payload["context"],
        dependency_artifacts=payload["dependency_artifacts"],
    )
    if supplied_digest != validated.request_digest:
        raise ExpertWorkerContractError("request digest mismatch")
    return validated


def invoke_expert_candidate(
    provider: ExpertWorkerProvider, request: ExpertInvocationRequest,
) -> dict[str, Any]:
    """Invoke an advisory provider and stamp trusted metadata outside its output."""
    request = _validated_request_snapshot(request)
    descriptor = EXPERT_DESCRIPTORS.get(request.expert_id)
    if descriptor is None or descriptor.version != request.expert_version:
        raise ExpertWorkerContractError("expert descriptor is missing or stale")
    invoke = getattr(provider, "invoke_expert", None)
    if not callable(invoke):
        raise ExpertWorkerContractError("provider must implement callable invoke_expert")
    try:
        response = invoke(request)
    except Exception as exc:
        response = ExpertInvocationResponse(
            status="provider_failed", output={},
            limitations=(f"provider raised {type(exc).__name__}",),
        )
    if not isinstance(response, ExpertInvocationResponse):
        raise ExpertWorkerContractError("provider returned an invalid response envelope")
    output = _json_object(response.output, "provider output", descriptor.max_output_bytes)
    reserved = {
        "schema", "status", "run_id", "task_id", "work_item_id", "attempt_id",
        "expert_id", "expert_version", "provider_id", "model_id", "capability_id",
        "executable", "user_confirmed", "dispatch_authority", "world_state_mutated",
    }
    if reserved.intersection(output):
        raise ExpertWorkerContractError(
            "provider output contains reserved runtime metadata fields"
        )
    return {
        "schema": "adgi-expert-worker-result-v1",
        "run_id": request.run_id,
        "task_id": request.task_id,
        "work_item_id": request.work_item_id,
        "attempt_id": request.attempt_id,
        "expert_id": descriptor.expert_id,
        "expert_version": descriptor.version,
        "request_digest": request.request_digest,
        "status": response.status,
        "output": _thaw_json(output),
        "limitations": list(response.limitations),
        "executable": False,
        "capability_id": None,
        "dispatch_authority": "none",
        "world_state_mutated": False,
    }
