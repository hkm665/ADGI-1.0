"""Provider boundary and OpenAI-compatible adapter for ADGI language understanding.

A model may produce a rich semantic interpretation/intent draft only. It never
selects or invokes capabilities, satisfies policy gates, confirms user intent,
or performs side effects. Network access is opt-in through environment config.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable
from threading import RLock
from collections.abc import Mapping
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError


class LanguageProviderError(RuntimeError):
    """Base error for provider contract and invocation failures."""


class LanguageProviderUnavailable(LanguageProviderError):
    """Raised when no provider is configured or a provider is unavailable."""


class LanguageProviderContractError(LanguageProviderError):
    """Raised when a provider returns a malformed or unsafe draft."""


def _canonical_hash(value: Any) -> str:
    try:
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise LanguageProviderContractError(f"value is not finite JSON: {exc}") from exc
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class LanguageRequest:
    request_id: str
    text: str
    context: Mapping[str, Any] = field(default_factory=dict)
    temperature: float = 0.0
    max_tokens: int = 1024
    prompt_version: str = "adgi-intent-draft-v1"

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be non-empty")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("text must be non-empty")
        if not isinstance(self.context, Mapping):
            raise ValueError("context must be a JSON object")
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)) or not math.isfinite(float(self.temperature)) or self.temperature < 0:
            raise ValueError("temperature must be a finite non-negative number")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")


@dataclass(frozen=True)
class ProviderResponse:
    provider: str
    model: str
    model_version: str
    intent_draft: Mapping[str, Any]
    finish_reason: str = "stop"
    cost: float | None = None
    cached: bool = False
    raw_response: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("provider", "model", "model_version", "finish_reason"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if not isinstance(self.intent_draft, Mapping):
            raise ValueError("intent_draft must be an object")
        if not isinstance(self.raw_response, Mapping):
            raise ValueError("raw_response must be an object")
        if self.cost is not None and (isinstance(self.cost, bool) or not isinstance(self.cost, (int, float)) or not math.isfinite(float(self.cost)) or self.cost < 0):
            raise ValueError("cost must be a finite non-negative number when supplied")
        if not isinstance(self.cached, bool):
            raise ValueError("cached must be boolean")


@runtime_checkable
class LanguageProvider(Protocol):
    def generate_intent_draft(self, request: LanguageRequest) -> ProviderResponse:
        """Return a candidate interpretation; never execute an ADGI capability."""
        ...


_PROVIDER_LOCK = RLock()
_CONFIGURED_PROVIDER: LanguageProvider | None = None


def configure_language_provider(provider: LanguageProvider | None) -> None:
    """Install an in-process provider adapter; None explicitly disables model access."""
    if provider is not None and not callable(getattr(provider, "generate_intent_draft", None)):
        raise TypeError("provider must implement generate_intent_draft(request)")
    global _CONFIGURED_PROVIDER
    with _PROVIDER_LOCK:
        _CONFIGURED_PROVIDER = provider


def get_configured_language_provider() -> LanguageProvider | None:
    with _PROVIDER_LOCK:
        return _CONFIGURED_PROVIDER


def validate_intent_draft(draft: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a non-executable draft envelope; capability dispatch is out of scope."""
    if not isinstance(draft, Mapping):
        raise LanguageProviderContractError("intent_draft must be an object")
    forbidden = {"capability", "capability_id", "handler", "execute",
                 "execution_result", "confirmed_by_user", "side_effect"}
    present = sorted(forbidden.intersection(draft))
    if present:
        raise LanguageProviderContractError(
            "language provider may not choose/execute capabilities or assert confirmation: "
            + ", ".join(present)
        )
    operation = draft.get("operation_hint")
    arguments = draft.get("arguments", {})
    if not isinstance(operation, str) or not operation.strip():
        raise LanguageProviderContractError("intent_draft.operation_hint must be non-empty")
    if not isinstance(arguments, Mapping):
        raise LanguageProviderContractError("intent_draft.arguments must be an object")
    # Ensure nested content is finite JSON and detach it from provider-owned objects.
    try:
        clean_arguments = json.loads(json.dumps(arguments, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise LanguageProviderContractError(f"intent_draft.arguments must be finite JSON: {exc}") from exc
    allowed = {"operation_hint", "arguments", "user_goal", "speech_act",
               "entities", "relations", "constraints", "temporal_context",
               "coreferences", "ambiguities", "clarification_questions",
               "response_draft", "language", "confidence"}
    unknown = sorted(set(draft) - allowed)
    if unknown:
        raise LanguageProviderContractError("unsupported intent_draft fields: " + ", ".join(unknown))
    clean = {"operation_hint": operation.strip(), "arguments": clean_arguments}
    for key in allowed - {"operation_hint", "arguments"}:
        if key in draft:
            try:
                clean[key] = json.loads(json.dumps(draft[key], ensure_ascii=False, allow_nan=False))
            except (TypeError, ValueError) as exc:
                raise LanguageProviderContractError(f"intent_draft.{key} must be finite JSON: {exc}") from exc
    if "speech_act" in clean and clean["speech_act"] not in {
        "question", "request", "instruction", "assertion", "correction", "clarification", "other"
    }:
        raise LanguageProviderContractError("intent_draft.speech_act is unsupported")
    coreferences = clean.get("coreferences", [])
    if not isinstance(coreferences, list):
        raise LanguageProviderContractError("intent_draft.coreferences must be a list")
    coreference_fields = {
        "mention", "resolution_status", "referent_id", "candidate_referent_ids",
        "source_turn_id", "evidence_text",
    }
    for index, coreference in enumerate(coreferences):
        label = f"intent_draft.coreferences[{index}]"
        if not isinstance(coreference, Mapping):
            raise LanguageProviderContractError(f"{label} must be an object")
        extra = sorted(set(coreference) - coreference_fields)
        if extra:
            raise LanguageProviderContractError(
                f"{label} has unsupported fields: " + ", ".join(extra))
        for field in ("mention", "resolution_status", "evidence_text"):
            if not isinstance(coreference.get(field), str) or not coreference[field].strip():
                raise LanguageProviderContractError(f"{label}.{field} must be a non-empty string")
        status = coreference["resolution_status"]
        if status not in {"resolved", "ambiguous", "unresolved"}:
            raise LanguageProviderContractError(f"{label}.resolution_status is unsupported")
        referent_id = coreference.get("referent_id")
        source_turn_id = coreference.get("source_turn_id")
        candidates = coreference.get("candidate_referent_ids", [])
        if not isinstance(candidates, list) or any(
            not isinstance(value, str) or not value.strip() for value in candidates
        ) or len(candidates) != len(set(candidates)):
            raise LanguageProviderContractError(
                f"{label}.candidate_referent_ids must be a list of unique non-empty strings")
        if status == "resolved":
            if not isinstance(referent_id, str) or not referent_id.strip():
                raise LanguageProviderContractError(f"{label}.resolved requires referent_id")
            if not isinstance(source_turn_id, str) or not source_turn_id.strip():
                raise LanguageProviderContractError(f"{label}.resolved requires source_turn_id")
            if candidates:
                raise LanguageProviderContractError(
                    f"{label}.resolved must not include candidate_referent_ids")
        elif status == "ambiguous":
            if referent_id is not None:
                raise LanguageProviderContractError(
                    f"{label}.ambiguous must not include referent_id")
            if len(candidates) < 2:
                raise LanguageProviderContractError(
                    f"{label}.ambiguous requires at least two candidate_referent_ids")
        else:
            if referent_id is not None:
                raise LanguageProviderContractError(
                    f"{label}.unresolved must not include referent_id")
    if "confidence" in clean:
        confidence = clean["confidence"]
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(float(confidence)) or not 0 <= confidence <= 1:
            raise LanguageProviderContractError("intent_draft.confidence must be between 0 and 1")
    return {**clean, "requires_adgi_resolution": True, "requires_policy_validation": True,
            "requires_user_confirmation_when_sensitive": True}


def invoke_language_provider(provider: LanguageProvider | None,
                             request: LanguageRequest) -> dict[str, Any]:
    """Invoke an explicitly supplied provider and return draft plus audit metadata.

    Missing provider and provider errors are visible outcomes. This function never
    falls back to fabricated content and never invokes Runtime capabilities.
    """
    started = time.monotonic()
    timestamp = datetime.now(timezone.utc).isoformat()
    request_body = {"request_id": request.request_id, "text": request.text,
                    "context": dict(request.context), "temperature": request.temperature,
                    "max_tokens": request.max_tokens, "prompt_version": request.prompt_version}
    request_hash = _canonical_hash(request_body)
    if provider is None:
        return {"status": "unavailable", "intent_draft": None,
                "audit": {"provider": None, "model": None, "model_version": None,
                          "request_sha256": request_hash, "response_sha256": None,
                          "prompt_sha256": _canonical_hash(request.prompt_version),
                          "temperature": request.temperature, "max_tokens": request.max_tokens,
                          "cost": None, "latency_ms": 0, "failure": "provider_not_configured",
                          "timestamp": timestamp, "finish_reason": None, "cached": False,
                          "fallback_used": False, "request_body": request_body,
                          "response_body": None}}
    try:
        response = provider.generate_intent_draft(request)
        if not isinstance(response, ProviderResponse):
            raise LanguageProviderContractError("provider must return ProviderResponse")
        draft = validate_intent_draft(response.intent_draft)
        response_body = {"intent_draft": dict(response.intent_draft),
                         "raw_response": dict(response.raw_response)}
        response_hash = _canonical_hash(response_body)
        latency = max(0, int((time.monotonic() - started) * 1000))
        return {"status": "drafted", "intent_draft": draft,
                "audit": {"provider": response.provider, "model": response.model,
                          "model_version": response.model_version,
                          "request_sha256": request_hash, "response_sha256": response_hash,
                          "prompt_sha256": _canonical_hash(request.prompt_version),
                          "temperature": request.temperature, "max_tokens": request.max_tokens,
                          "cost": response.cost, "latency_ms": latency, "failure": None,
                          "timestamp": timestamp, "finish_reason": response.finish_reason,
                          "cached": response.cached, "fallback_used": False,
                          "request_body": request_body, "response_body": response_body}}
    except Exception as exc:
        latency = max(0, int((time.monotonic() - started) * 1000))
        return {"status": "failed", "intent_draft": None,
                "audit": {"provider": type(provider).__name__, "model": None,
                          "model_version": None, "request_sha256": request_hash,
                          "response_sha256": None,
                          "prompt_sha256": _canonical_hash(request.prompt_version),
                          "temperature": request.temperature, "max_tokens": request.max_tokens,
                          "cost": None, "latency_ms": latency,
                          "failure": f"{type(exc).__name__}: {exc}",
                          "timestamp": timestamp, "finish_reason": None,
                          "cached": False, "fallback_used": False,
                          "request_body": request_body, "response_body": None}}



class OpenAICompatibleLanguageProvider:
    """Minimal Chat Completions adapter for OpenAI-compatible endpoints.

    Configure with ADGI_LLM_API_BASE, ADGI_LLM_MODEL and optionally
    ADGI_LLM_API_KEY. Remote endpoints require HTTPS and a key. Plain HTTP is
    permitted only for loopback hosts (for local Ollama/vLLM deployments).
    Uses stdlib urllib; no SDK or implicit provider fallback is involved.
    """

    def __init__(self, *, api_base: str, model: str, api_key: str | None = None,
                 provider_name: str = "openai-compatible", timeout_seconds: float = 30.0):
        parsed = urlparse(api_base)
        if parsed.scheme not in {"https", "http"} or not parsed.netloc:
            raise ValueError("api_base must be an absolute HTTP(S) URL")
        host = (parsed.hostname or "").lower()
        loopback = host in {"localhost", "127.0.0.1", "::1"}
        if parsed.scheme != "https" and not loopback:
            raise ValueError("non-loopback language provider endpoints must use HTTPS")
        if not loopback and (not isinstance(api_key, str) or not api_key.strip()):
            raise ValueError("remote language provider requires an API key")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be non-empty")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not 1 <= timeout_seconds <= 180:
            raise ValueError("timeout_seconds must be between 1 and 180")
        self.api_base = api_base.rstrip("/")
        self.model = model.strip()
        self.api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self.provider_name = provider_name
        self.timeout_seconds = float(timeout_seconds)

    @classmethod
    def from_environment(cls):
        import os
        api_base = os.environ.get("ADGI_LLM_API_BASE", "").strip()
        model = os.environ.get("ADGI_LLM_MODEL", "").strip()
        api_key = os.environ.get("ADGI_LLM_API_KEY")
        provider_name = os.environ.get("ADGI_LLM_PROVIDER", "openai-compatible").strip()
        if not api_base or not model:
            return None
        return cls(api_base=api_base, model=model, api_key=api_key,
                   provider_name=provider_name or "openai-compatible",
                   timeout_seconds=float(os.environ.get("ADGI_LLM_TIMEOUT_SECONDS", "30")))

    def generate_intent_draft(self, request: LanguageRequest) -> ProviderResponse:
        system_prompt = (
            "You are ADGI's production natural-language understanding engine. Return exactly one "
            "JSON object matching the declared semantic-frame contract. Interpret the current "
            "utterance together with the provenance-labelled conversation context. Handle Chinese "
            "and English, colloquial phrasing, typos, ellipsis, anaphora/coreference, corrections, "
            "negation scope, modality, conditions, temporal references, quantities, comparisons, "
            "multi-intent requests and nested clauses. Preserve who did what to whom, when, under "
            "which conditions, with what polarity and certainty. Distinguish a user's explicit "
            "assertion from a prior model candidate, a tool observation and an unresolved inference. "
            "A later correction may supersede an earlier user statement only within the correction's "
            "clear scope; retain unresolved contradictions and ask a targeted question. Never invent "
            "missing entities, dates, identities, permissions, facts or confirmations. If multiple "
            "referents or interpretations remain plausible, expose alternatives in ambiguities and "
            "ask the minimum useful clarification rather than guessing. Every coreference record must be an object "
            "with mention and resolution_status (resolved, ambiguous or unresolved), plus evidence_text. "
            "For a resolved reference, include referent_id and source_turn_id. For an ambiguous reference, "
            "omit referent_id and include candidate_referent_ids with every plausible prior-user-entity ID. "
            "For an unresolved reference with no grounded candidate, do not invent an ID. Resolve only against "
            "earlier recent_turns whose role is user and source is user_input; never resolve from assistant "
            "model_candidate turns, tool observations, future turns or unsupported world assumptions. "
            "Use the exact turn_id supplied in context as source_turn_id. Extract speech_act, user_goal, "
            "entities, relations, constraints, temporal_context, coreferences, ambiguities and "
            "clarification_questions. Every relation must be an object with subject, predicate and "
            "object; use a precise predicate such as belongs_to, causes, precedes, follows, "
            "conditional_on, compares_to or part_of. Include polarity (positive, negative or uncertain) "
            "when the relation is negated or uncertain, and preserve temporal and condition scope. "
            "Do not turn correlation into a causes relation; do not infer a causal direction unless "
            "the utterance states it. For temporal ordering, subject and object are event descriptions "
            "and predicate must state the direction (precedes or follows). Preserve the source wording "
            "in evidence_text when a relation could otherwise be ambiguous. Represent each constraint as an object "
            "with text (source wording), target (normalized action or field), polarity (positive, negative or "
            "uncertain), and any applicable modality, condition and temporal_scope. Split contrastive clauses "
            "into separate constraint records so polarity stays attached to its own target. In particular, "
            "in '不是不要查询，而是不要修改', querying is not negated while modifying is negated; do not "
            "attach the second clause's negation to the first action. In '不要删除，只查询', deletion is "
            "negative and querying is positive. Use operation_hint as a semantic verb phrase, never a capability "
            "identifier. arguments are untrusted candidate values, never authorization. Never choose "
            "a tool, capability, plan executor, policy outcome or side effect. Never claim that an "
            "action occurred. For unclear intent use operation_hint='clarify'. Confidence is a "
            "calibrated estimate only if the serving model supports it; otherwise omit it. "
            "Return only fields from this schema: operation_hint, arguments, user_goal, speech_act, "
            "entities, relations, constraints, temporal_context, coreferences, ambiguities, "
            "clarification_questions, response_draft, language, confidence."
        )
        user_payload = {"text": request.text, "context": dict(request.context)}
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, allow_nan=False)}
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "response_format": {"type": "json_object"}
        }
        encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        http_request = Request(self.api_base + "/chat/completions", data=encoded,
                               headers=headers, method="POST")
        try:
            with urlopen(http_request, timeout=self.timeout_seconds) as response:
                raw_bytes = response.read(2_000_001)
                if len(raw_bytes) > 2_000_000:
                    raise LanguageProviderError("provider response exceeds 2 MB limit")
                payload = json.loads(raw_bytes.decode("utf-8"))
        except HTTPError as exc:
            # Do not expose request headers or credential-bearing objects.
            detail = exc.read(2048).decode("utf-8", errors="replace")
            raise LanguageProviderError(f"provider HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise LanguageProviderUnavailable(f"provider transport failure: {type(exc).__name__}") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LanguageProviderContractError("provider returned invalid JSON response") from exc
        try:
            choice = payload["choices"][0]
            message = choice["message"]
            content = message["content"]
            if not isinstance(content, str):
                raise TypeError("assistant content is not text")
            draft = json.loads(content)
            if not isinstance(draft, Mapping):
                raise TypeError("assistant content is not a JSON object")
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LanguageProviderContractError(f"provider response did not contain a valid JSON intent draft: {exc}") from exc
        usage = payload.get("usage")
        raw_meta = {
            "response_id": payload.get("id"),
            "system_fingerprint": payload.get("system_fingerprint"),
            "usage": usage if isinstance(usage, Mapping) else {},
        }
        return ProviderResponse(
            provider=self.provider_name,
            model=str(payload.get("model") or self.model),
            model_version=str(payload.get("system_fingerprint") or payload.get("model") or self.model),
            intent_draft=draft,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            cost=None,
            raw_response=raw_meta,
        )
