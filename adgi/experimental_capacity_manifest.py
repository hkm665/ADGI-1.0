"""Versioned, append-only manifest for experimental FFN capacity growth."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

MANIFEST_SCHEMA = "adgi-capacity-growth-manifest-v1"
EVENT_SCHEMA = "adgi-capacity-growth-event-v1"
REPRESENTATION = "shared_ffn_basis"
COORDINATE_ID_SCHEME = "append_only_integer_v1"
EWC_POLICY = "reject_growth_while_active"


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def canonical_json(value: Mapping[str, Any]) -> bytes:
    if not isinstance(value, Mapping):
        raise TypeError("manifest values must be mappings")
    try:
        return json.dumps(
            dict(value), sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"manifest is not canonical-JSON serializable: {exc}") from exc


def event_digest(event: Mapping[str, Any]) -> str:
    payload = dict(event)
    payload.pop("event_sha256", None)
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def _validate_levels(levels: Any, width: int) -> tuple[int, ...]:
    if not isinstance(levels, (list, tuple)) or not levels:
        raise ValueError("capacity_levels must be a non-empty list or tuple")
    normalized = tuple(_positive_int(value, "capacity level") for value in levels)
    if tuple(sorted(set(normalized))) != normalized:
        raise ValueError("capacity_levels must be strictly increasing and unique")
    if normalized[-1] != width:
        raise ValueError("the largest capacity level must equal current_width")
    return normalized


def validate_capacity_growth_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate schema, append-only coordinates, and the complete event hash chain."""
    if not isinstance(manifest, Mapping):
        raise TypeError("capacity_growth_manifest must be a mapping")
    value = dict(manifest)
    required = {
        "schema", "representation", "coordinate_id_scheme", "initial_width",
        "current_width", "capacity_levels", "events", "head_event_sha256",
    }
    if set(value) != required:
        raise ValueError("capacity growth manifest has missing or unknown fields")
    if value["schema"] != MANIFEST_SCHEMA:
        raise ValueError("unsupported capacity growth manifest schema")
    if value["representation"] != REPRESENTATION:
        raise ValueError("unsupported capacity growth representation")
    if value["coordinate_id_scheme"] != COORDINATE_ID_SCHEME:
        raise ValueError("unsupported coordinate ID scheme")
    initial = _positive_int(value["initial_width"], "initial_width")
    current = _positive_int(value["current_width"], "current_width")
    if current < initial:
        raise ValueError("current_width cannot be smaller than initial_width")
    levels = _validate_levels(value["capacity_levels"], current)
    events = value["events"]
    if not isinstance(events, list):
        raise ValueError("events must be a list")
    width = initial
    previous_digest = None
    for index, raw_event in enumerate(events):
        if not isinstance(raw_event, Mapping):
            raise ValueError("each growth event must be a mapping")
        event = dict(raw_event)
        event_required = {
            "schema", "sequence", "from_width", "to_width",
            "added_coordinates", "ewc_policy", "previous_event_sha256",
            "event_sha256",
        }
        if set(event) != event_required:
            raise ValueError("growth event has missing or unknown fields")
        if event["schema"] != EVENT_SCHEMA:
            raise ValueError("unsupported growth event schema")
        if type(event["sequence"]) is not int or event["sequence"] != index:
            raise ValueError("growth event sequence must be an integer contiguous from zero")
        from_width = _positive_int(event["from_width"], "from_width")
        to_width = _positive_int(event["to_width"], "to_width")
        if from_width != width or to_width <= from_width:
            raise ValueError("growth event widths must form a strictly increasing chain")
        coordinates = event["added_coordinates"]
        if not isinstance(coordinates, list) or any(type(item) is not int for item in coordinates):
            raise ValueError("growth event coordinates must be a list of integer IDs")
        expected_coordinates = list(range(from_width, to_width))
        if coordinates != expected_coordinates:
            raise ValueError("growth event coordinates must be the exact append-only range")
        if event["ewc_policy"] != EWC_POLICY:
            raise ValueError("unsupported EWC growth policy")
        if event["previous_event_sha256"] != previous_digest:
            raise ValueError("growth event parent digest does not match")
        digest = event["event_sha256"]
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("growth event digest must be a SHA-256 hex string")
        try:
            int(digest, 16)
        except ValueError as exc:
            raise ValueError("growth event digest must be hexadecimal") from exc
        if event_digest(event) != digest:
            raise ValueError("growth event digest mismatch")
        previous_digest = digest
        width = to_width
    if width != current:
        raise ValueError("current_width does not match the final growth event")
    if value["head_event_sha256"] != previous_digest:
        raise ValueError("manifest head digest does not match growth history")
    normalized = {
        "schema": MANIFEST_SCHEMA,
        "representation": REPRESENTATION,
        "coordinate_id_scheme": COORDINATE_ID_SCHEME,
        "initial_width": initial,
        "current_width": current,
        "capacity_levels": list(levels),
        "events": [dict(event) for event in events],
        "head_event_sha256": previous_digest,
    }
    # Ensure no exotic mapping values or non-canonical numeric forms survive.
    canonical_json(normalized)
    return normalized


def create_capacity_growth_manifest(
    initial_width: int, capacity_levels: list[int] | tuple[int, ...]
) -> dict[str, Any]:
    initial = _positive_int(initial_width, "initial_width")
    levels = _validate_levels(capacity_levels, initial)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "representation": REPRESENTATION,
        "coordinate_id_scheme": COORDINATE_ID_SCHEME,
        "initial_width": initial,
        "current_width": initial,
        "capacity_levels": list(levels),
        "events": [],
        "head_event_sha256": None,
    }
    return validate_capacity_growth_manifest(manifest)


def append_capacity_growth_event(
    manifest: Mapping[str, Any],
    to_width: int,
    *,
    capacity_levels: list[int] | tuple[int, ...] | None = None,
    ewc_active: bool = False,
) -> dict[str, Any]:
    current = validate_capacity_growth_manifest(manifest)
    if ewc_active:
        raise ValueError("capacity growth is forbidden while EWC is active")
    target = _positive_int(to_width, "to_width")
    if target <= current["current_width"]:
        raise ValueError("to_width must exceed current_width")
    if capacity_levels is None:
        levels = list(current["capacity_levels"])
    else:
        if not isinstance(capacity_levels, (list, tuple)) or not capacity_levels:
            raise ValueError("capacity_levels must be a non-empty list or tuple")
        levels = [_positive_int(level, "capacity level") for level in capacity_levels]
        if tuple(sorted(set(levels))) != tuple(levels):
            raise ValueError("capacity_levels must be strictly increasing and unique")
        if levels[-1] > target:
            raise ValueError("capacity level cannot exceed target width")
    if target not in levels:
        levels.append(target)
    _validate_levels(levels, target)
    event = {
        "schema": EVENT_SCHEMA,
        "sequence": len(current["events"]),
        "from_width": current["current_width"],
        "to_width": target,
        "added_coordinates": list(range(current["current_width"], target)),
        "ewc_policy": EWC_POLICY,
        "previous_event_sha256": current["head_event_sha256"],
    }
    event["event_sha256"] = event_digest(event)
    result = {
        **current,
        "current_width": target,
        "capacity_levels": levels,
        "events": [*current["events"], event],
        "head_event_sha256": event["event_sha256"],
    }
    return validate_capacity_growth_manifest(result)
