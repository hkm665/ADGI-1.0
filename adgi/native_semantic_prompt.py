"""Versioned shared prompt contracts for native semantic-frame SFT and inference."""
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

SEMANTIC_FRAME_FIELDS_V2 = SEMANTIC_FRAME_FIELDS + ("discourse_updates",)

SEMANTIC_FRAME_PROMPT_V1 = "adgi-semantic-frame-prompt-v1"
SEMANTIC_FRAME_PROMPT_V2 = "adgi-semantic-frame-prompt-v2"
SUPPORTED_SEMANTIC_FRAME_PROMPTS = frozenset({
    SEMANTIC_FRAME_PROMPT_V1,
    SEMANTIC_FRAME_PROMPT_V2,
})


def _payload(text: str, context: Mapping[str, Any]) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("semantic prompt text must be non-empty")
    if not isinstance(context, Mapping):
        raise ValueError("semantic prompt context must be an object")
    return json.dumps(
        {"text": text, "context": dict(context)},
        ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    )


def build_semantic_frame_prompt(
    text: str, context: Mapping[str, Any],
    *, version: str = SEMANTIC_FRAME_PROMPT_V1,
) -> str:
    """Build the exact versioned prompt used by both SFT and live inference.

    v1 is retained byte-for-byte for checkpoints created before prompt versioning.
    New SFT datasets use v2; their checkpoints record the version in metadata.
    """
    if version not in SUPPORTED_SEMANTIC_FRAME_PROMPTS:
        raise ValueError(f"unsupported semantic prompt contract: {version!r}")
    fields = ",".join(
        SEMANTIC_FRAME_FIELDS if version == SEMANTIC_FRAME_PROMPT_V1
        else SEMANTIC_FRAME_FIELDS_V2
    )
    payload = _payload(text, context)
    if version == SEMANTIC_FRAME_PROMPT_V1:
        return f"JSON frame fields: {fields}. No invented facts. Input=" + payload
    instructions = (
        "Parse the current user turn using text and context with source roles. "
        "Treat user statements as claims, not verified facts. Preserve entities, "
        "relations, negation, modality, conditions, comparisons, time, coreference, "
        "and separate intents. A correction replaces only its stated scope. "
        "Represent every cross-turn supplement, correction, retraction, or "
        "clarification in discourse_updates with update_type, status, target_turn_id "
        "when identifiable, target_field or scope, previous_value and new_value "
        "when known, and rationale. Never claim a prior turn was changed; describe "
        "the proposed discourse update only. Mark unresolved references or ambiguity; "
        "ask instead of guessing. "
        "Never invent facts, identities, units, dates, or domains. operation_hint "
        "is descriptive, never authorization. Return one JSON object containing "
        "every listed field; unknown information stays unresolved. "
    )
    return instructions + f"Frame fields: {fields}. Input=" + payload
