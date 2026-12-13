"""Provider-neutral language model boundary for ADGI.

Providers may draft language interpretations only. They do not select or invoke
capabilities, satisfy policy gates, confirm user intent, or perform side effects.
No network client or credential handling is implemented in this module.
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
    return {"operation_hint": operation.strip(), "arguments": clean_arguments,
            "requires_adgi_resolution": True, "requires_policy_validation": True,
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
