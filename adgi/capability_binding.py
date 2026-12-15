"""Create a typed, non-executable binding proposal against trusted schemas."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from .capability_schemas import (
    CAPABILITY_SCHEMA_VERSION,
    CapabilitySchemaError,
    validate_json_schema_subset,
)


class CapabilityBindingError(ValueError):
    """A task candidate cannot be safely bound to the requested capability."""


def _digest(value: Mapping[str, Any]) -> str:
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise CapabilityBindingError("candidate must contain finite JSON values") from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def prepare_capability_binding_candidate(
    task_candidate: Mapping[str, Any],
    *,
    capability_id: str,
    arguments: Mapping[str, Any],
    capability_schemas: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate an explicit capability selection and produce a review-only binding.

    capability_id is explicit caller input, never inferred from an LLM hint.
    Arguments are explicit caller input, never copied from model candidate fields.
    The returned object is not an authorization, confirmation, or dispatch token.
    """
    if not isinstance(task_candidate, Mapping):
        raise CapabilityBindingError("task_candidate must be an object")
    if task_candidate.get("schema") != "adgi-task-model-candidate-v1":
        raise CapabilityBindingError("unsupported task candidate schema")
    supplied_digest = task_candidate.get("candidate_digest")
    unsigned = {key: value for key, value in task_candidate.items()
                if key != "candidate_digest"}
    if not isinstance(supplied_digest, str) or _digest(unsigned) != supplied_digest:
        raise CapabilityBindingError("task candidate digest mismatch")
    provenance = task_candidate.get("provenance")
    if not isinstance(provenance, Mapping):
        raise CapabilityBindingError("task candidate provenance is missing")
    if provenance.get("source") != "persisted_user_input":
        raise CapabilityBindingError("task candidate must originate from persisted user input")
    for field in ("conversation_id", "turn_id", "interpretation_id"):
        if not isinstance(provenance.get(field), str) or not provenance[field].strip():
            raise CapabilityBindingError(f"task candidate provenance {field} is required")
    if provenance.get("context_truncated") is not False:
        raise CapabilityBindingError("task candidate context must be complete before capability binding")
    source_text = task_candidate.get("source_text")
    source_digest = provenance.get("source_text_digest")
    if not isinstance(source_text, str) or not isinstance(source_digest, str):
        raise CapabilityBindingError("task candidate source provenance is incomplete")
    if hashlib.sha256(source_text.encode("utf-8")).hexdigest() != source_digest:
        raise CapabilityBindingError("task candidate source text does not match its provenance digest")
    if task_candidate.get("review_status") != "awaiting_user_confirmation":
        raise CapabilityBindingError("task candidate must be clarification-complete before binding")
    if task_candidate.get("unresolved_slots") != []:
        raise CapabilityBindingError("task candidate still has unresolved slots")
    if task_candidate.get("executable") is not False or task_candidate.get("user_confirmed") is not False:
        raise CapabilityBindingError("task candidate carries an invalid execution or confirmation state")
    if task_candidate.get("dispatch_authority") != "none" or task_candidate.get("capability_id") is not None:
        raise CapabilityBindingError("task candidate must not carry pre-existing dispatch authority or binding")

    if not isinstance(capability_id, str) or not capability_id.strip():
        raise CapabilityBindingError("capability_id must be a non-empty explicit selection")
    schema = capability_schemas.get(capability_id)
    if schema is None:
        raise CapabilityBindingError("capability has no trusted versioned typed schema")
    if schema.get("schema_version") != CAPABILITY_SCHEMA_VERSION:
        raise CapabilityBindingError("unsupported capability schema version")
    if not isinstance(arguments, Mapping):
        raise CapabilityBindingError("arguments must be an explicitly supplied object")
    try:
        normalized_arguments = json.loads(json.dumps(
            dict(arguments), ensure_ascii=False, allow_nan=False))
        # Version metadata belongs to the trusted registry envelope, not the JSON Schema subset.
        # Validate the executable schema body only after the exact version check above.
        schema_body = {key: value for key, value in schema.items()
                       if key != "schema_version"}
        validate_json_schema_subset(normalized_arguments, schema_body)
    except (TypeError, ValueError, CapabilitySchemaError) as exc:
        raise CapabilityBindingError(f"capability input schema validation failed: {exc}") from exc

    binding = {
        "schema": "adgi-capability-binding-candidate-v1",
        "binding_id": hashlib.sha256(
            (supplied_digest + "\\0" + capability_id).encode("utf-8")
        ).hexdigest(),
        "task_candidate_digest": supplied_digest,
        "source_provenance": {
            "conversation_id": provenance.get("conversation_id"),
            "turn_id": provenance.get("turn_id"),
            "interpretation_id": provenance.get("interpretation_id"),
            "source_text_digest": source_digest,
        },
        "selection": {
            "capability_id": capability_id,
            "selection_source": "explicit_caller_input_not_model_inference",
        },
        "input_contract": {
            "schema_version": schema["schema_version"],
            "required_fields": sorted(schema.get("required", [])),
            "provided_fields": sorted(normalized_arguments),
            "validation_level": "typed_json_schema_subset",
        },
        "arguments": normalized_arguments,
        "review_status": "awaiting_explicit_user_confirmation",
        "executable": False,
        "user_confirmed": False,
        "dispatch_authority": "none",
        "authorization_status": "not_checked",
        "policy_status": "not_checked",
        "world_state_mutated": False,
    }
    binding["binding_digest"] = _digest(binding)
    return binding
