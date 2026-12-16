"""Session-scoped HCCP runtime context assembly for everyday conversations.

Raw recent turns remain verbatim. Older turns contribute only explicitly
extracted evidence records, with exact deduplication and explicit corrections.
This in-memory reference implementation is not a persistence backend.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from typing import Any, Callable

from adgi.hccp_semantic_pruning import prepare_context_evidence


class HCCPRuntime:
    """Maintain per-session conversation turns and provenance-aware evidence."""

    def __init__(
        self,
        *,
        evidence_verifier: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        if evidence_verifier is not None and not callable(evidence_verifier):
            raise TypeError("evidence_verifier must be callable")
        self._evidence_verifier = evidence_verifier
        self._turns: dict[str, OrderedDict[str, dict[str, Any]]] = {}
        self._evidence: dict[str, OrderedDict[str, dict[str, Any]]] = {}

    @staticmethod
    def _require_id(value: str, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")
        return value.strip()

    def append_turn(
        self,
        session_id: str,
        turn_id: str,
        text: str,
        *,
        evidence_records: list[dict[str, Any]] | None = None,
        role: str = "user",
    ) -> dict[str, Any]:
        """Append one immutable raw turn and optional extracted evidence.

        Replaying the same turn ID and exact payload is idempotent. Reusing an
        ID with different content fails closed. Evidence IDs are session-local;
        corrections must explicitly supersede an existing evidence ID or one
        supplied in the same append operation.
        """
        session_id = self._require_id(session_id, "session_id")
        turn_id = self._require_id(turn_id, "turn_id")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if not isinstance(role, str) or not role.strip():
            raise ValueError("role must be a non-empty string")
        turns = self._turns.setdefault(session_id, OrderedDict())
        evidence = self._evidence.setdefault(session_id, OrderedDict())
        payload = {"turn_id": turn_id, "role": role.strip(), "text": text}
        if turn_id in turns:
            if turns[turn_id] != payload:
                raise ValueError("turn_id already exists with different content")
            if evidence_records:
                raise ValueError("idempotent turn replay cannot append new evidence")
            return {"status": "already_present", "turn_id": turn_id}

        incoming = evidence_records or []
        if not isinstance(incoming, list):
            raise TypeError("evidence_records must be a list")
        incoming_ids: set[str] = set()
        for index, item in enumerate(incoming):
            if not isinstance(item, dict):
                raise TypeError(f"evidence_records[{index}] must be a dict")
            evidence_id = self._require_id(item.get("id"), f"evidence_records[{index}].id")
            if evidence_id in evidence or evidence_id in incoming_ids:
                raise ValueError(f"evidence ID already exists: {evidence_id}")
            incoming_ids.add(evidence_id)
            if role.strip().lower() == "assistant" or item.get("origin") == "model_candidate":
                if self._evidence_verifier is None or self._evidence_verifier(deepcopy(item)) is not True:
                    raise ValueError(
                        "assistant/model-generated evidence requires an independent "
                        "evidence_verifier approval"
                    )
            for old_id in item.get("supersedes", []):
                if old_id not in evidence and old_id not in incoming_ids and old_id not in {
                    candidate.get("id") for candidate in incoming
                }:
                    raise ValueError(f"correction references unknown prior evidence: {old_id}")

        # Validate the combined evidence graph before mutating session state.
        prepared_input = [deepcopy(value) for value in evidence.values()] + [
            {**deepcopy(item), "source": {**deepcopy(item.get("source") or {}), "turn_id": turn_id}}
            for item in incoming
        ]
        if prepared_input:
            prepare_context_evidence(prepared_input)

        turns[turn_id] = payload
        for item in incoming:
            enriched = deepcopy(item)
            source = dict(enriched.get("source") or {})
            source.setdefault("turn_id", turn_id)
            enriched["source"] = source
            evidence[enriched["id"]] = enriched
        return {
            "status": "appended",
            "turn_id": turn_id,
            "turn_count": len(turns),
            "evidence_count": len(evidence),
        }

    def materialize(
        self,
        session_id: str,
        *,
        token_budget: int,
        token_counter: Callable[[dict[str, Any]], int],
        tokenizer_fingerprint: str,
        chat_template_fingerprint: str,
        recent_turn_limit: int = 8,
    ) -> dict[str, Any]:
        """Build a bounded prompt context without lossy rewriting of recent turns.

        Recent turns are always verbatim and protected. Active evidence extracted
        from older turns is deduplicated/correction-resolved. Evidence from a
        recent turn is not repeated because that turn is already present verbatim.
        The token counter receives the complete candidate context so the serving
        adapter can apply its exact chat template and tokenizer. If protected
        recent dialogue exceeds the budget, fail closed.
        """
        session_id = self._require_id(session_id, "session_id")
        if isinstance(recent_turn_limit, bool) or not isinstance(recent_turn_limit, int) or recent_turn_limit < 0:
            raise ValueError("recent_turn_limit must be a non-negative integer")
        if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0:
            raise ValueError("token_budget must be a positive integer")
        if not callable(token_counter):
            raise TypeError("token_counter must be callable")
        tokenizer_fingerprint = self._require_id(tokenizer_fingerprint, "tokenizer_fingerprint")
        chat_template_fingerprint = self._require_id(
            chat_template_fingerprint, "chat_template_fingerprint"
        )

        turns = self._turns.get(session_id, OrderedDict())
        evidence = self._evidence.get(session_id, OrderedDict())
        recent = deepcopy(list(turns.values())[-recent_turn_limit:]) if recent_turn_limit else []
        recent_ids = {item["turn_id"] for item in recent}

        def count_context(
            recent_turns: list[dict[str, Any]],
            older_evidence: list[dict[str, Any]],
        ) -> int:
            # The serving adapter must apply the actual chat template and tokenizer
            # to this complete candidate context, not sum isolated text fragments.
            value = token_counter(deepcopy({
                "recent_turns": recent_turns,
                "active_older_evidence": older_evidence,
            }))
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("token_counter must return a non-negative integer")
            return value

        recent_cost = count_context(recent, [])
        if recent_cost > token_budget:
            raise ValueError(
                "recent verbatim conversation exceeds token budget; "
                "increase budget or use an explicit user-approved context policy"
            )

        prepared = prepare_context_evidence(deepcopy(list(evidence.values())))
        # A recent-turn duplicate may have been collapsed behind an older
        # canonical record. Exclude both its own ID and that canonical ID so
        # the same assertion is not injected alongside the verbatim recent turn.
        recent_evidence_ids: set[str] = set()
        recent_canonical_ids: set[str] = set()
        for entry in prepared["lineage"]:
            source_turn = (entry.get("source") or {}).get("turn_id")
            if source_turn in recent_ids:
                recent_evidence_ids.add(entry["id"])
                if entry.get("duplicate_of"):
                    recent_canonical_ids.add(entry["duplicate_of"])
        old_active = [
            item for item in prepared["active_records"]
            if (item.get("source") or {}).get("turn_id") not in recent_ids
            and item.get("id") not in recent_evidence_ids
            and item.get("id") not in recent_canonical_ids
        ]
        protected_kinds = {
            "fact", "constraint", "decision", "correction", "instruction",
            "safety_rule", "permission", "prohibition", "open_question",
            "preference", "user_preference", "goal", "temporal_constraint",
            "unclassified",
        }
        mandatory = [
            item for item in old_active
            if item.get("kind", "unclassified") in protected_kinds
            or item.get("protected") is True
        ]
        optional = [item for item in old_active if item not in mandatory]
        mandatory_total_cost = count_context(recent, mandatory)
        if mandatory_total_cost > token_budget:
            raise ValueError(
                "protected older evidence exceeds remaining token budget; "
                "increase budget or explicitly review the evidence"
            )
        selected = list(mandatory)
        optional.sort(key=lambda item: (
            -float(item.get("importance", 0.0)),
            str(item.get("id", "")),
        ))
        omitted = []
        for item in optional:
            candidate = selected + [item]
            candidate_cost = count_context(recent, candidate)
            if candidate_cost <= token_budget:
                selected.append(item)
            else:
                omitted.append(item["id"])
        evidence_order = {record_id: index for index, record_id in enumerate(evidence)}
        selected.sort(key=lambda item: evidence_order[item["id"]])
        final_total_cost = count_context(recent, selected)
        remaining = token_budget - final_total_cost

        return {
            "schema": "adgi-hccp-runtime-context-v1",
            "session_id": session_id,
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "chat_template_fingerprint": chat_template_fingerprint,
            "recent_turns": recent,
            "active_older_evidence": selected,
            "lineage": prepared["lineage"],
            "metrics": {
                "raw_turn_count": len(turns),
                "recent_verbatim_turn_count": len(recent),
                "evidence_record_count": len(evidence),
                "active_evidence_count": len(prepared["active_records"]),
                "older_evidence_injected": len(selected),
                "older_evidence_budget_omitted": len(omitted),
                "recent_context_tokens": recent_cost,
                "assembled_context_tokens": final_total_cost,
                "older_evidence_marginal_tokens": final_total_cost - recent_cost,
                "unused_token_budget": remaining,
            },
            "safety_contract": {
                "recent_turns_verbatim": True,
                "session_isolation": True,
                "no_inferred_corrections": True,
                "older_evidence_requires_explicit_extraction": True,
                "recent_evidence_not_double_injected": True,
                "protected_recent_turns_never_silently_dropped": True,
            },
        }

    def clear_session(self, session_id: str) -> None:
        """Explicitly clear this in-memory session state."""
        session_id = self._require_id(session_id, "session_id")
        self._turns.pop(session_id, None)
        self._evidence.pop(session_id, None)
