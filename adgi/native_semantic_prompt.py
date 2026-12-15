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
    # Keep the shared training/inference contract compact enough for byte-level
    # fallback tokenizers and small-context checkpoints. The field schema carries
    # structure; these instructions preserve the safety-critical interpretation rules.
    instructions = (
        "Interpret the current turn with its source-attributed context. Treat user "
        "statements as claims, not verified facts. Preserve entities, relations, "
        "negation, modality, conditions, time, coreference and separate intents. "
        "Corrections affect only their stated scope. Put cross-turn additions, "
        "corrections, retractions and clarifications in discourse_updates, including "
        "type, status, target turn/field or scope, known old/new values and rationale. "
        "Propose updates; never claim history was changed. Mark ambiguity and ask "
        "instead of guessing. Never invent facts. operation_hint is descriptive, "
        "not authorization. Return every field; unknowns remain unresolved. "
    )
    return instructions + f"Frame fields: {fields}. Input=" + payload
