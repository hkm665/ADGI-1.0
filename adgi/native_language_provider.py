"""Native ADGI Transformer adapter for the existing language-provider boundary.

This connects a trained native checkpoint to NLPSystem. It does not make an
untrained checkpoint capable of instruction following: semantic quality must
be established by the live NLP benchmark before deployment.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

try:
    import torch
except ImportError as exc:
    torch = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

from .language_provider import (
    LanguageRequest,
    ProviderResponse,
    validate_intent_draft,
)
from .native_training import CHECKPOINT_SCHEMA, load_native_checkpoint
from .native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from .native_tokenizer import ByteBPETokenizer


class NativeLanguageProviderError(RuntimeError):
    """Native checkpoint or generation contract failure."""


class NativeTransformerLanguageProvider:
    """Run a local ADGI checkpoint as a candidate-only semantic-frame provider."""

    provider_name = "adgi-native-transformer"

    def __init__(
        self,
        model: Any,
        *,
        tokenizer: Any = None,
        device: str = "cpu",
        model_version: str = "unversioned",
        checkpoint_digest: str = "in-memory",
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for the native language provider") from _TORCH_IMPORT_ERROR
        if not callable(getattr(model, "generate", None)) or not hasattr(model, "config"):
            raise TypeError("model must expose config and generate()")
        self.model = model
        self.tokenizer = tokenizer or ByteTokenizer()
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        self.model_version = str(model_version)
        self.checkpoint_digest = str(checkpoint_digest)

    @classmethod
    def from_checkpoint(cls, path: str | os.PathLike[str], *, device: str = "cpu"):
        """Load a versioned native checkpoint using the restricted weights-only loader."""
        if torch is None:
            raise RuntimeError("PyTorch is required for the native language provider") from _TORCH_IMPORT_ERROR
        checkpoint = Path(path)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"native checkpoint does not exist: {checkpoint}")
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
            raise NativeLanguageProviderError("unsupported native checkpoint schema")
        config_payload = payload.get("model_config")
        if not isinstance(config_payload, dict):
            raise NativeLanguageProviderError("checkpoint model_config must be an object")
        try:
            config = NativeTransformerConfig(**config_payload)
            config.validate()
            model = build_model(config)
            metadata = load_native_checkpoint(checkpoint, model, map_location=device)
            tokenizer_metadata = metadata.get("tokenizer_metadata") or {}
            tokenizer_name = tokenizer_metadata.get("tokenizer")
            if tokenizer_name in (None, "utf8-byte-v1"):
                tokenizer = ByteTokenizer()
            elif tokenizer_name == ByteBPETokenizer.tokenizer_id:
                tokenizer = ByteBPETokenizer.from_metadata(tokenizer_metadata)
            else:
                raise NativeLanguageProviderError(
                    f"checkpoint tokenizer is incompatible: {tokenizer_name}"
                )
            if config.vocab_size != tokenizer.vocab_size:
                raise NativeLanguageProviderError(
                    "checkpoint model vocabulary does not match tokenizer metadata"
                )
        except Exception as exc:
            raise NativeLanguageProviderError(
                f"native checkpoint could not be loaded: {type(exc).__name__}"
            ) from exc
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        training_state = metadata.get("training_state") or {}
        version = str(training_state.get("model_version") or digest[:16])
        return cls(
            model,
            tokenizer=tokenizer,
            device=device,
            model_version=version,
            checkpoint_digest=digest,
        )

    @classmethod
    def from_environment(cls):
        checkpoint = os.environ.get("ADGI_NATIVE_CHECKPOINT", "").strip()
        if not checkpoint:
            return None
        device = os.environ.get("ADGI_NATIVE_DEVICE", "cpu").strip() or "cpu"
        return cls.from_checkpoint(checkpoint, device=device)

    @staticmethod
    def _prompt(text: str, context: Mapping[str, Any]) -> str:
        # Keep the byte-tokenized prompt compact: every UTF-8 byte consumes one
        # model position. Long prose schemas otherwise crowd out the utterance.
        payload = {"text": text, "context": dict(context)}
        return (
            "Return one JSON semantic frame. Parse intent, entities, relations, "
            "negation, conditions, time, quantities, coreference and ambiguity. "
            "Use only supported context; never invent facts or execute actions. "
            "If unclear, ask a concise question. Required keys: operation_hint, "
            "arguments. Optional: user_goal, speech_act, entities, relations, "
            "constraints, temporal_context, coreferences, ambiguities, "
            "clarification_questions, response_draft, language. JSON only.\\n"
            + json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            + "\\nJSON:"
        )

    def _fit_prompt(self, request: LanguageRequest, max_new_tokens: int) -> tuple[str, bool]:
        context = json.loads(json.dumps(dict(request.context), ensure_ascii=False))
        prompt = self._prompt(request.text, context)
        context_truncated = False
        budget = self.model.config.max_seq_len - max_new_tokens
        while len(self.tokenizer.encode(prompt, add_bos=True)) > budget:
            candidates = context.get("prior_interpretation_candidates")
            turns = context.get("recent_turns")
            if isinstance(candidates, list) and candidates:
                candidates.pop(0)
            elif isinstance(turns, list) and turns:
                turns.pop(0)
            else:
                raise NativeLanguageProviderError(
                    "current utterance and required prompt exceed native model context window"
                )
            context["context_truncated"] = True
            context_truncated = True
            prompt = self._prompt(request.text, context)
        return prompt, context_truncated

    def generate_intent_draft(self, request: LanguageRequest) -> ProviderResponse:
        if not isinstance(request, LanguageRequest):
            raise TypeError("request must be LanguageRequest")
        max_new_tokens = min(request.max_tokens, max(16, min(256, self.model.config.max_seq_len // 3)))
        prompt, context_truncated = self._fit_prompt(request, max_new_tokens)
        input_ids = torch.tensor(
            [self.tokenizer.encode(prompt, add_bos=True)],
            dtype=torch.long,
            device=self.device,
        )
        self.model.eval()
        with torch.inference_mode():
            generated = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=ByteTokenizer.EOS,
            )
        new_tokens = generated[0, input_ids.shape[1]:].detach().cpu().tolist()
        generated_text = self.tokenizer.decode(new_tokens).strip()
        if generated_text.startswith("```"):
            generated_text = generated_text.removeprefix("```json").removeprefix("```").strip()
            if generated_text.endswith("```"):
                generated_text = generated_text[:-3].strip()
        try:
            draft = json.loads(generated_text)
        except json.JSONDecodeError as exc:
            raise NativeLanguageProviderError(
                "native model did not return a complete JSON semantic frame"
            ) from exc
        if not isinstance(draft, Mapping):
            raise NativeLanguageProviderError("native model output must be a JSON object")
        clean = validate_intent_draft(draft)
        return ProviderResponse(
            provider=self.provider_name,
            model="ADGI-Native-Transformer",
            model_version=self.model_version,
            intent_draft=clean,
            finish_reason="stop" if ByteTokenizer.EOS in new_tokens else "length_or_limit",
            raw_response={
                "checkpoint_sha256": self.checkpoint_digest,
                "generated_token_count": len(new_tokens),
                "output_validated": True,
                "context_truncated": context_truncated,
            },
        )
