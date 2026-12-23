"""Versioned, fail-closed JSON input schemas for explicitly supported capabilities.

Only capabilities listed here can pass typed binding validation. The registry's
human-readable field-list contract remains documentation, not a type system.
"""
from __future__ import annotations

import math

CAPABILITY_SCHEMA_VERSION = "adgi-capability-input-schema-v1"

CAPABILITY_INPUT_SCHEMAS = {
    "bounded_counter_problem_modeling": {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "type": "object",
        "required": ["text"],
        "additionalProperties": False,
        "properties": {
            "text": {"type": "string", "minLength": 1},
        },
    },
    "nlp_task_model_candidate": {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "type": "object",
        "required": ["conversation_id", "turn_id", "interpretation_id"],
        "additionalProperties": False,
        "properties": {
            "conversation_id": {"type": "string", "minLength": 1},
            "turn_id": {"type": "string", "minLength": 1},
            "interpretation_id": {"type": "string", "minLength": 1},
            "conversation_db_path": {"type": "string", "minLength": 1},
        },
    },
    "nlp_task_candidate_csp_proposal": {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "type": "object",
        "required": ["conversation_id", "turn_id", "interpretation_id", "problem_id", "trusted_domains"],
        "additionalProperties": False,
        "properties": {
            "conversation_id": {"type": "string", "minLength": 1},
            "turn_id": {"type": "string", "minLength": 1},
            "interpretation_id": {"type": "string", "minLength": 1},
            "problem_id": {"type": "string", "minLength": 1},
            "trusted_domains": {"type": "object", "additionalProperties": True},
            "conversation_db_path": {"type": "string", "minLength": 1},
            "max_assignments": {"type": "integer", "minimum": 1, "maximum": 10000000},
        },
    },
    "nlp_task_candidate_csp_proposal_v2": {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "type": "object",
        "required": ["conversation_id", "turn_id", "interpretation_id", "problem_id", "trusted_domain_contract"],
        "additionalProperties": False,
        "properties": {
            "conversation_id": {"type": "string", "minLength": 1},
            "turn_id": {"type": "string", "minLength": 1},
            "interpretation_id": {"type": "string", "minLength": 1},
            "problem_id": {"type": "string", "minLength": 1},
            "trusted_domain_contract": {
                "type": "object",
                "required": ["schema", "contract_id", "version", "variables"],
                "additionalProperties": False,
                "properties": {
                    "schema": {"type": "string", "minLength": 1},
                    "contract_id": {"type": "string", "minLength": 1},
                    "version": {"type": "string", "minLength": 1},
                    "variables": {"type": "object", "additionalProperties": True},
                },
            },
            "conversation_db_path": {"type": "string", "minLength": 1},
            "max_assignments": {"type": "integer", "minimum": 1, "maximum": 10000000},
        },
    },
    "nlp_task_expert_route_proposal": {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "type": "object",
        "required": ["conversation_id", "turn_id", "interpretation_id"],
        "additionalProperties": False,
        "properties": {
            "conversation_id": {"type": "string", "minLength": 1},
            "turn_id": {"type": "string", "minLength": 1},
            "interpretation_id": {"type": "string", "minLength": 1},
            "conversation_db_path": {"type": "string", "minLength": 1},
        },
    },
    "nlp_expert_orchestration_plan": {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "type": "object",
        "required": ["task_candidate", "routing_proposal", "work_items"],
        "additionalProperties": False,
        "properties": {
            "task_candidate": {"type": "object", "additionalProperties": True},
            "routing_proposal": {"type": "object", "additionalProperties": True},
            "work_items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["work_item_id", "expert_id", "expert_version", "objective"],
                    "additionalProperties": False,
                    "properties": {
                        "work_item_id": {"type": "string", "minLength": 1},
                        "expert_id": {"type": "string", "minLength": 1},
                        "expert_version": {"type": "string", "minLength": 1},
                        "objective": {"type": "string", "minLength": 1},
                        "depends_on": {"type": "array", "items": {"type": "string", "minLength": 1}},
                        "required_evidence": {"type": "array", "items": {"type": "string", "minLength": 1}},
                        "expected_outputs": {"type": "array", "items": {"type": "string", "minLength": 1}},
                    },
                },
            },
        },
    },
    "nlp_expert_result_reconciliation": {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "type": "object",
        "required": ["orchestration_plan", "results"],
        "additionalProperties": False,
        "properties": {
            "orchestration_plan": {"type": "object", "additionalProperties": True},
            "results": {"type": "array", "items": {"type": "object", "additionalProperties": True}},
        },
    },
    "nlp_system_process": {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "type": "object",
        "required": ["conversation_id", "text"],
        "additionalProperties": False,
        "properties": {
            "conversation_id": {"type": "string", "minLength": 1},
            "text": {"type": "string", "minLength": 1},
            "request_id": {"type": "string", "minLength": 1},
            "expected_version": {"type": "integer", "minimum": 0},
            "conversation_db_path": {"type": "string", "minLength": 1},
            "cognitive_state_path": {"type": "string", "minLength": 1},
            "scope": {"type": "object", "additionalProperties": True},
        },
    },
}


class CapabilitySchemaError(ValueError):
    """Raised when a capability input schema or value is invalid."""


def _validate_schema_definition(schema, *, path="$schema"):
    """Reject malformed or unsupported schema definitions before validating data."""
    if not isinstance(schema, dict):
        raise CapabilitySchemaError(f"{path}: schema must be an object")
    kind = schema.get("type")
    allowed_by_type = {
        "object": {"type", "required", "properties", "additionalProperties"},
        "string": {"type", "minLength", "enum"},
        "integer": {"type", "minimum", "maximum"},
        "number": {"type", "minimum", "maximum"},
        "boolean": {"type"},
        "null": {"type"},
        "array": {"type", "items"},
    }
    if kind not in allowed_by_type:
        raise CapabilitySchemaError(f"{path}: unsupported schema type {kind!r}")
    unsupported = set(schema) - allowed_by_type[kind]
    if unsupported:
        raise CapabilitySchemaError(
            f"{path}: unsupported schema keywords: {', '.join(sorted(unsupported))}"
        )

    if kind == "object":
        required = schema.get("required", [])
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties", False)
        if (not isinstance(required, list)
                or any(not isinstance(key, str) or not key for key in required)
                or len(required) != len(set(required))):
            raise CapabilitySchemaError(f"{path}: required must contain unique non-empty field names")
        if not isinstance(properties, dict) or any(
                not isinstance(key, str) or not key for key in properties):
            raise CapabilitySchemaError(f"{path}: properties must be an object with string keys")
        if not isinstance(additional, bool):
            raise CapabilitySchemaError(f"{path}: additionalProperties must be boolean")
        missing_definitions = set(required) - set(properties)
        if missing_definitions:
            raise CapabilitySchemaError(
                f"{path}: required fields lack definitions: {', '.join(sorted(missing_definitions))}"
            )
        for key, child in properties.items():
            _validate_schema_definition(child, path=f"{path}.properties.{key}")

    elif kind == "string":
        minimum = schema.get("minLength", 0)
        if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 0:
            raise CapabilitySchemaError(f"{path}: minLength must be a non-negative integer")
        if "enum" in schema and (
                not isinstance(schema["enum"], list) or not schema["enum"]):
            raise CapabilitySchemaError(f"{path}: enum must be a non-empty list")

    elif kind in ("integer", "number"):
        for bound in ("minimum", "maximum"):
            if bound in schema:
                value = schema[bound]
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value)):
                    raise CapabilitySchemaError(f"{path}: {bound} must be a finite number")
        if ("minimum" in schema and "maximum" in schema
                and schema["minimum"] > schema["maximum"]):
            raise CapabilitySchemaError(f"{path}: minimum exceeds maximum")

    elif kind == "array":
        if "items" in schema:
            _validate_schema_definition(schema["items"], path=f"{path}.items")
    return True


def validate_json_schema_subset(value, schema, *, path="$"):
    """Validate values against the deliberately small, strictly checked schema subset."""
    _validate_schema_definition(schema, path=f"{path} schema")
    kind = schema["type"]
    matches = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
                       and math.isfinite(v),
        "boolean": lambda v: isinstance(v, bool),
        "null": lambda v: v is None,
    }
    if not matches[kind](value):
        raise CapabilitySchemaError(f"{path}: expected {kind}")
    if kind == "string":
        if len(value) < schema.get("minLength", 0):
            raise CapabilitySchemaError(f"{path}: string shorter than minLength")
        if "enum" in schema and value not in schema["enum"]:
            raise CapabilitySchemaError(f"{path}: value is not in enum")
    if kind in ("integer", "number"):
        if "minimum" in schema and value < schema["minimum"]:
            raise CapabilitySchemaError(f"{path}: value below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise CapabilitySchemaError(f"{path}: value above maximum")
    if kind == "object":
        required = schema.get("required", [])
        properties = schema.get("properties", {})
        missing = sorted(set(required) - set(value))
        if missing:
            raise CapabilitySchemaError(f"{path}: missing required fields: {', '.join(missing)}")
        unknown = sorted(set(value) - set(properties))
        if unknown and not schema.get("additionalProperties", False):
            raise CapabilitySchemaError(f"{path}: unknown fields: {', '.join(unknown)}")
        for key, child in properties.items():
            if key in value:
                validate_json_schema_subset(value[key], child, path=f"{path}.{key}")
    if kind == "array" and "items" in schema:
        for index, item in enumerate(value):
            validate_json_schema_subset(item, schema["items"], path=f"{path}[{index}]")
    return True
