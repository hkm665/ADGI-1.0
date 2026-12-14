"""Shared prompt contract for native semantic-frame SFT and inference."""
from __future__ import annotations

import json
from typing import Any, Mapping


SEMANTIC_FRAME_FIELDS = (
    "operation_hint",
    "arguments",
    "speech_act",
    "entities",
    "relations",
    "constraints",
    "temporal_context",
    "coreferences",
    "ambiguities",
    "clarification_questions",
)


def build_semantic_frame_prompt(text: str, context: Mapping[str, Any]) -> str:
    """Build the exact same compact prompt for training and live inference."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("semantic prompt text must be non-empty")
    if not isinstance(context, Mapping):
        raise ValueError("semantic prompt context must be an object")
    payload = {"text": text, "context": dict(context)}
    fields = ",".join(SEMANTIC_FRAME_FIELDS)
    return (
        f"JSON frame fields: {fields}. No invented facts. Input="
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    )
