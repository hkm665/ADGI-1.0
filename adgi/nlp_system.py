"""Integrated, provider-backed natural-language interaction subsystem for ADGI.

This module coordinates multi-turn context and candidate semantic interpretation.
It deliberately does NOT mutate world state, resolve capabilities, authorize actions,
or execute tools. Durable storage is supplied through ConversationStore adapters.
"""
from __future__ import annotations

import copy
import hashlib
import json
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Protocol

from .language_provider import (
    LanguageProvider, LanguageRequest, OpenAICompatibleLanguageProvider,
    get_configured_language_provider,
)
from .language_understanding import understand_text


class NLPSystemError(ValueError):
    """Invalid NLP request or conversation state."""


class ConversationConflict(NLPSystemError):
    """Optimistic concurrency check failed; caller must reload and retry."""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise NLPSystemError(f"value must be finite JSON: {exc}") from exc


def _digest(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ConversationTurn:
    turn_id: str
    role: str
    content: str
    source: str
    created_at: str
    evidence_ref: str | None = None

    def __post_init__(self) -> None:
        if self.role not in {"user", "assistant", "system"}:
            raise NLPSystemError("turn role must be user, assistant, or system")
        if self.source not in {"user_input", "model_candidate", "system_notice", "tool_observation"}:
            raise NLPSystemError("unsupported turn source")
        if not self.turn_id or not self.content.strip():
            raise NLPSystemError("turn_id and content must be non-empty")


@dataclass(frozen=True)
class CandidateInterpretation:
    interpretation_id: str
    turn_id: str
    status: str
    semantic_frame: Mapping[str, Any] | None
    semantic_graph: Mapping[str, Any] | None
    audit_digest: str | None
    created_at: str
    epistemic_status: str = "candidate_not_verified_fact"

    def __post_init__(self) -> None:
        if self.status not in {"semantic_frame_drafted", "needs_clarification", "unavailable", "failed"}:
            raise NLPSystemError("unsupported interpretation status")
        if self.epistemic_status != "candidate_not_verified_fact":
            raise NLPSystemError("interpretations must remain explicitly non-factual")


@dataclass(frozen=True)
class ConversationState:
    conversation_id: str
    version: int = 0
    turns: tuple[ConversationTurn, ...] = ()
    interpretations: tuple[CandidateInterpretation, ...] = ()
    created_at: str = field(default_factory=_utcnow)
    updated_at: str = field(default_factory=_utcnow)

    def __post_init__(self) -> None:
        if not self.conversation_id:
            raise NLPSystemError("conversation_id must be non-empty")
        if self.version < 0:
            raise NLPSystemError("conversation version cannot be negative")


class ConversationStore(Protocol):
    """Storage contract; production deployments should provide a durable adapter."""

    def load(self, conversation_id: str) -> ConversationState: ...
    def save(self, state: ConversationState, *, expected_version: int) -> ConversationState: ...


class InMemoryConversationStore:
    """Thread-safe development/test store. It is intentionally not durable."""

    def __init__(self) -> None:
        self._states: dict[str, ConversationState] = {}
        self._lock = threading.RLock()

    def load(self, conversation_id: str) -> ConversationState:
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise NLPSystemError("conversation_id must be non-empty")
        with self._lock:
            return copy.deepcopy(self._states.get(conversation_id) or
                                 ConversationState(conversation_id=conversation_id))

    def save(self, state: ConversationState, *, expected_version: int) -> ConversationState:
        with self._lock:
            current = self._states.get(state.conversation_id)
            actual = current.version if current else 0
            if actual != expected_version:
                raise ConversationConflict(
                    f"conversation version conflict: expected {expected_version}, actual {actual}")
            saved = ConversationState(
                conversation_id=state.conversation_id,
                version=actual + 1,
                turns=tuple(state.turns),
                interpretations=tuple(state.interpretations),
                created_at=state.created_at,
                updated_at=_utcnow(),
            )
            self._states[state.conversation_id] = copy.deepcopy(saved)
            return copy.deepcopy(saved)


@dataclass(frozen=True)
class NLPConfig:
    context_turn_limit: int = 16
    context_char_limit: int = 16000
    max_interpretations: int = 64
    max_tokens: int = 2048
    temperature: float = 0.0
    prompt_version: str = "adgi-nlp-system-v1"

    def __post_init__(self) -> None:
        for name in ("context_turn_limit", "context_char_limit", "max_interpretations", "max_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise NLPSystemError(f"{name} must be a positive integer")
        if not isinstance(self.temperature, (int, float)) or isinstance(self.temperature, bool) or not 0 <= self.temperature <= 2:
            raise NLPSystemError("temperature must be between 0 and 2")


class NLPSystem:
    """Multi-turn natural-language understanding facade over the ADGI provider boundary.

    The model interprets; ADGI remains responsible for truth grounding, memory policy,
    planning, authorization, capability resolution and execution.
    """

    def __init__(self, provider: LanguageProvider | None = None,
                 store: ConversationStore | None = None,
                 config: NLPConfig | None = None) -> None:
        self.provider = provider if provider is not None else get_configured_language_provider()
        self.store = store or InMemoryConversationStore()
        self.config = config or NLPConfig()

    @classmethod
    def from_environment(cls, *, store: ConversationStore | None = None,
                         config: NLPConfig | None = None) -> "NLPSystem":
        provider = get_configured_language_provider()
        if provider is None:
            provider = OpenAICompatibleLanguageProvider.from_environment()
        return cls(provider=provider, store=store, config=config)

    def get_conversation(self, conversation_id: str) -> ConversationState:
        return self.store.load(conversation_id)

    def _context(self, state: ConversationState) -> dict[str, Any]:
        recent = state.turns[-self.config.context_turn_limit:]
        turns = [{"turn_id": t.turn_id, "role": t.role, "content": t.content,
                  "source": t.source, "created_at": t.created_at,
                  "evidence_ref": t.evidence_ref} for t in recent]
        # Context is explicitly provenance-labelled. Previous model interpretations
        # are candidates, never silently promoted to facts.
        candidates = [{
            "interpretation_id": x.interpretation_id,
            "turn_id": x.turn_id,
            "status": x.status,
            "semantic_frame": x.semantic_frame,
            "epistemic_status": x.epistemic_status,
        } for x in state.interpretations[-8:]]
        payload = {
            "conversation_id": state.conversation_id,
            "conversation_version": state.version,
            "recent_turns": turns,
            "prior_interpretation_candidates": candidates,
            "context_rules": [
                "Resolve references only when supported by the conversation evidence.",
                "Preserve negation, scope, temporal qualifiers, corrections and constraints.",
                "Distinguish user statements from model-generated candidate interpretations.",
                "If references conflict or are underdetermined, ask a concise clarification.",
                "Never treat prior model output as verified world truth.",
                "Return a semantic draft only; do not select or execute tools or capabilities.",
            ],
        }
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if len(encoded) > self.config.context_char_limit:
            # Keep newest turns first; never silently truncate the current utterance.
            kept = []
            for turn in reversed(turns):
                trial = dict(payload, recent_turns=list(reversed(kept + [turn])))
                if len(json.dumps(trial, ensure_ascii=False)) > self.config.context_char_limit:
                    break
                kept.append(turn)
            payload["recent_turns"] = list(reversed(kept))
            payload["context_truncated"] = True
        else:
            payload["context_truncated"] = False
        return _json_copy(payload)

    def process(self, conversation_id: str, text: str, *,
                request_id: str | None = None,
                expected_version: int | None = None) -> dict[str, Any]:
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise NLPSystemError("conversation_id must be non-empty")
        if not isinstance(text, str) or not text.strip():
            raise NLPSystemError("text must be non-empty")
        state = self.store.load(conversation_id)
        if expected_version is not None and state.version != expected_version:
            raise ConversationConflict(
                f"conversation version conflict: expected {expected_version}, actual {state.version}")

        turn = ConversationTurn(
            turn_id=str(uuid.uuid4()), role="user", content=text.strip(),
            source="user_input", created_at=_utcnow())
        context = self._context(state)
        request = LanguageRequest(
            request_id=request_id or str(uuid.uuid4()),
            text=text.strip(), context=context,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            prompt_version=self.config.prompt_version)
        interpreted = understand_text(self.provider, request)

        interpretation = CandidateInterpretation(
            interpretation_id=str(uuid.uuid4()),
            turn_id=turn.turn_id,
            status=interpreted["status"],
            semantic_frame=_json_copy(interpreted.get("semantic_frame")) if interpreted.get("semantic_frame") is not None else None,
            semantic_graph=_json_copy(interpreted.get("semantic_graph")) if interpreted.get("semantic_graph") is not None else None,
            audit_digest=_digest(interpreted["audit"]) if interpreted.get("audit") else None,
            created_at=_utcnow())

        # Save the raw user utterance and model candidate separately. No inferred
        # fact is written into a world-state store by this subsystem.
        next_state = ConversationState(
            conversation_id=conversation_id,
            version=state.version,
            turns=state.turns + (turn,),
            interpretations=(state.interpretations + (interpretation,))[-self.config.max_interpretations:],
            created_at=state.created_at,
            updated_at=_utcnow())
        saved = self.store.save(next_state, expected_version=state.version)
        return {
            "status": interpreted["status"],
            "conversation_id": conversation_id,
            "conversation_version": saved.version,
            "turn_id": turn.turn_id,
            "interpretation_id": interpretation.interpretation_id,
            "semantic_frame": interpreted.get("semantic_frame"),
            "semantic_graph": interpreted.get("semantic_graph"),
            "requires_clarification": interpreted.get("requires_clarification", True),
            "audit": interpreted.get("audit"),
            "context_digest": _digest(context),
            "context_truncated": context["context_truncated"],
            "epistemic_status": "candidate_not_verified_fact",
            "world_state_mutated": False,
            "memory_promoted": False,
            "dispatch_authority": "none",
            "claim_scope": (
                "NLP provider output is an untrusted semantic candidate. This module does not "
                "verify world facts, promote memories, resolve capabilities, authorize actions, "
                "plan side effects, or execute tools.")
        }
