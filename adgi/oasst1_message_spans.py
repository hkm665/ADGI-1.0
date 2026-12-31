"""Strict conversion of authoritative OASST1 character spans into tokenized turns.

Character offsets are validated against the serialized source text before any
body is tokenized. This avoids reparsing role labels from message content.
"""
from __future__ import annotations


def message_spans_to_tokenized_turns(text, message_spans, tokenizer):
    """Validate contiguous User/Assistant spans and encode each body separately."""
    if not isinstance(text, str) or not text:
        raise ValueError("dialogue text must be a non-empty string")
    if not isinstance(message_spans, list) or not message_spans:
        raise ValueError("message_spans must be a non-empty list")
    if not callable(getattr(tokenizer, "encode", None)):
        raise TypeError("tokenizer must provide encode()")

    parsed = []
    cursor = 0
    expected_roles = ("User", "Assistant")
    for index, span in enumerate(message_spans):
        if not isinstance(span, dict):
            raise ValueError(f"message span {index} must be an object")
        role = span.get("role")
        if role != expected_roles[index % 2]:
            raise ValueError("message roles must alternate User then Assistant")
        offsets = {}
        for key in ("header_start", "body_start", "body_end", "message_end"):
            value = span.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"message span {index} {key} must be an integer")
            offsets[key] = value
        start, body_start, body_end, end = (
            offsets["header_start"], offsets["body_start"],
            offsets["body_end"], offsets["message_end"],
        )
        header = role + ":\\n"
        if start != cursor or body_start != start + len(header):
            raise ValueError("message spans must be contiguous and header offsets exact")
        if text[start:body_start] != header:
            raise ValueError("message role header does not match serialized text")
        if not body_start < body_end or body_end != end or end > len(text):
            raise ValueError("message body offsets are empty, inconsistent, or out of range")
        body = text[body_start:body_end]
        if not body.strip():
            raise ValueError("message bodies must not be empty")
        parsed.append((role, body))
        cursor = end
        if index + 1 < len(message_spans):
            if text[cursor:cursor + 2] != "\\n\\n":
                raise ValueError("messages must use the declared two-newline separator")
            cursor += 2
    if cursor != len(text):
        raise ValueError("message spans must cover the complete serialized dialogue")
    if len(parsed) % 2:
        raise ValueError("dialogue must end with a complete User/Assistant pair")

    turns = []
    for index in range(0, len(parsed), 2):
        user_role, user_text = parsed[index]
        assistant_role, assistant_text = parsed[index + 1]
        if user_role != "User" or assistant_role != "Assistant":
            raise AssertionError("validated role order changed")
        user_ids = tokenizer.encode(user_text, add_bos=False, add_eos=False)
        assistant_ids = tokenizer.encode(assistant_text, add_bos=False, add_eos=False)
        if not user_ids or not assistant_ids:
            raise ValueError("tokenized user and assistant bodies must both be non-empty")
        turns.append({"user_ids": user_ids, "assistant_ids": assistant_ids})
    return turns
