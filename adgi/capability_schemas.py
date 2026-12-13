"""Versioned, fail-closed JSON input schemas for explicitly supported capabilities.

Only capabilities listed here can pass typed binding validation. The registry's
human-readable field-list contract remains documentation, not a type system.
"""
from __future__ import annotations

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


def validate_json_schema_subset(value, schema, *, path="$"):
    """Validate the deliberately small JSON Schema subset used by this registry."""
    if not isinstance(schema, dict):
        raise CapabilitySchemaError(f"{path}: schema must be an object")
    kind = schema.get("type")
    matches = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "null": lambda v: v is None,
    }
    if kind not in matches:
        raise CapabilitySchemaError(f"{path}: unsupported schema type {kind!r}")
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
        if not isinstance(required, list) or not isinstance(properties, dict):
            raise CapabilitySchemaError(f"{path}: malformed object schema")
        missing = sorted(set(required) - set(value))
        if missing:
            raise CapabilitySchemaError(f"{path}: missing required fields: {', '.join(missing)}")
        unknown = sorted(set(value) - set(properties))
        if unknown and schema.get("additionalProperties", False) is not True:
            raise CapabilitySchemaError(f"{path}: unknown fields: {', '.join(unknown)}")
        for key, child in properties.items():
            if key in value:
                validate_json_schema_subset(value[key], child, path=f"{path}.{key}")
    if kind == "array" and "items" in schema:
        for index, item in enumerate(value):
            validate_json_schema_subset(item, schema["items"], path=f"{path}[{index}]")
    return True
