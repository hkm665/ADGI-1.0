"""Create a non-executable binding proposal against the trusted capability registry.

This module deliberately performs contract-name validation only. The current
registry's input contracts are human-readable field lists, not typed JSON
Schemas, so this stage cannot authorize or dispatch an action.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any


class CapabilityBindingError(ValueError):
    """A task candidate cannot be safely bound to the requested capability."""


_FIELD = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _digest(value: Mapping[str, Any]) -> str:
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise CapabilityBindingError("candidate must contain finite JSON values") from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _contract_fields(contract: str) -> tuple[set[str], set[str]]:
    """Parse the registry's documented required/optional field-list syntax."""
    if not isinstance(contract, str) or not contract.strip():
        raise CapabilityBindingError("capability has no parseable input contract")
    required: set[str] = set()
    optional: set[str] = set()
    raw = contract.strip()
    if "[" in raw or "]" in raw:
        if raw.count("[") != 1 or raw.count("]") != 1 or not raw.endswith("]"):
            raise CapabilityBindingError("capability input contract is not a supported field-list contract")
        prefix, optional_group = raw.split("[", 1)
        optional_group = optional_group[:-1]
        required_tokens = [item.strip() for item in prefix.rstrip(",").split(",") if item.strip()]
        optional_tokens = [item.strip() for item in optional_group.lstrip(",").split(",") if item.strip()]
    else:
        required_tokens = [item.strip() for item in raw.split(",") if item.strip()]
        optional_tokens = []
    for token in required_tokens:
        if not _FIELD.fullmatch(token):
            raise CapabilityBindingError("capability input contract is not a supported field-list contract")
        required.add(token)
    for token in optional_tokens:
        if not _FIELD.fullmatch(token):
            raise CapabilityBindingError("capability input contract is not a supported field-list contract")
        optional.add(token)
    if not required and not optional:
        raise CapabilityBindingError("capability input contract has no fields")
    if required & optional:
        raise CapabilityBindingError("capability contract repeats fields across required and optional groups")
    return required, optional

def prepare_capability_binding_candidate(
    task_candidate: Mapping[str, Any],
    *,
    capability_id: str,
    arguments: Mapping[str, Any],
    capability_contracts: Mapping[str, str],
) -> dict[str, Any]:
    """Validate an explicit capability selection and produce a review-only binding.

    capability_id is an explicit caller choice; it is never inferred from an
    LLM operation hint. arguments must be explicitly supplied by the caller.
    This function does not perform typed validation, authorization, confirmation,
    workflow compilation, or dispatch.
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
    contract = capability_contracts.get(capability_id)
    if contract is None:
        raise CapabilityBindingError("capability_id is not present in the trusted capability registry")
    if not isinstance(arguments, Mapping):
        raise CapabilityBindingError("arguments must be an explicitly supplied object")
    required, optional = _contract_fields(contract)
    allowed = required | optional
    keys = set(arguments)
    if any(not isinstance(key, str) for key in keys):
        raise CapabilityBindingError("argument names must be strings")
    unknown = sorted(keys - allowed)
    missing = sorted(required - keys)
    if unknown:
        raise CapabilityBindingError("unknown capability arguments: " + ", ".join(unknown))
    if missing:
        raise CapabilityBindingError("missing required capability arguments: " + ", ".join(missing))
    try:
        normalized_arguments = json.loads(json.dumps(
            dict(arguments), ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise CapabilityBindingError("arguments must contain finite JSON values") from exc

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
            "documented_contract": contract,
            "required_fields": sorted(required),
            "optional_fields": sorted(optional),
            "provided_fields": sorted(keys),
            "unknown_fields": [],
            "missing_fields": [],
            "validation_level": "field_names_and_json_serializability_only",
            "typed_schema_validation": "not_available_in_current_registry",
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
