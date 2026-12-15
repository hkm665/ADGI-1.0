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
from .native_semantic_prompt import (
    SEMANTIC_FRAME_PROMPT_V1,
    SUPPORTED_SEMANTIC_FRAME_PROMPTS,
    build_semantic_frame_prompt,
)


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
        prompt_contract_version: str = SEMANTIC_FRAME_PROMPT_V1,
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
        if prompt_contract_version not in SUPPORTED_SEMANTIC_FRAME_PROMPTS:
            raise ValueError(f"unsupported checkpoint prompt contract: {prompt_contract_version!r}")
        self.prompt_contract_version = prompt_contract_version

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
            prompt_contract_version = tokenizer_metadata.get(
                "prompt_contract_version", SEMANTIC_FRAME_PROMPT_V1
            )
            if prompt_contract_version not in SUPPORTED_SEMANTIC_FRAME_PROMPTS:
                raise NativeLanguageProviderError(
                    f"checkpoint prompt contract is incompatible: {prompt_contract_version}"
                )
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
            prompt_contract_version=prompt_contract_version,
        )

    @classmethod
    def from_environment(cls):
        checkpoint = os.environ.get("ADGI_NATIVE_CHECKPOINT", "").strip()
        if not checkpoint:
            return None
        device = os.environ.get("ADGI_NATIVE_DEVICE", "cpu").strip() or "cpu"
        return cls.from_checkpoint(checkpoint, device=device)

    def _prompt(self, text: str, context: Mapping[str, Any]) -> str:
        # The checkpoint pins the same prompt contract used to construct its SFT data.
        return build_semantic_frame_prompt(
            text, context, version=self.prompt_contract_version
        )

    def _fit_prompt(self, request: LanguageRequest) -> tuple[str, bool, int, dict[str, Any]]:
        context = json.loads(json.dumps(dict(request.context), ensure_ascii=False))
        manifest = context.get("context_loss_manifest", {})
        if not isinstance(manifest, dict):
            manifest = {}
        dropped_turn_ids: list[str] = []
        dropped_interpretation_ids: list[str] = []
        dropped_update_event_ids: list[str] = []
        compact_manifest = False

        def update_manifest() -> None:
            summary = {
                "dropped_turn_count": len(dropped_turn_ids),
                "dropped_interpretation_count": len(dropped_interpretation_ids),
                "dropped_update_event_count": len(dropped_update_event_ids),
                "dropped_ids_sha256": hashlib.sha256(json.dumps({
                    "turn_ids": dropped_turn_ids,
                    "interpretation_ids": dropped_interpretation_ids,
                    "update_event_ids": dropped_update_event_ids,
                }, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest(),
            }
            # Keep previews in the out-of-band audit manifest even when the
            # prompt context has been compacted. Compactness applies only to
            # model input; it must not erase audit detail from the response.
            def preview(values: list[str]) -> list[str]:
                return values if len(values) <= 8 else values[:4] + values[-4:]
            summary["dropped_turn_ids_preview"] = preview(dropped_turn_ids)
            summary["dropped_interpretation_ids_preview"] = preview(dropped_interpretation_ids)
            summary["dropped_update_event_ids_preview"] = preview(dropped_update_event_ids)
            if dropped_turn_ids or dropped_interpretation_ids or dropped_update_event_ids:
                manifest["native_token_budget"] = summary
                # The full audit manifest is returned out-of-band. Injecting it
                # back into a tiny model context defeats the trimming operation.
                if compact_manifest:
                    context.pop("context_loss_manifest", None)
                else:
                    context["context_loss_manifest"] = manifest

        context_truncated = bool(context.get("context_truncated", False))
        if context_truncated:
            context["context_continuity_status"] = "incomplete_requires_clarification"
            rules = context.setdefault("context_rules", [])
            warning = (
                "Some earlier conversation context was omitted; do not resolve references "
                "or constraints that depend on omitted context; ask for clarification."
            )
            if isinstance(rules, list) and warning not in rules:
                rules.append(warning)
        desired_output = min(
            request.max_tokens,
            256,
            max(16, self.model.config.max_seq_len // 3),
        )
        while True:
            update_manifest()
            prompt = self._prompt(request.text, context)
            prompt_tokens = len(self.tokenizer.encode(prompt, add_bos=True))
            available_output = self.model.config.max_seq_len - prompt_tokens
            if available_output >= desired_output:
                return (
                    prompt, context_truncated, desired_output,
                    json.loads(json.dumps(manifest, ensure_ascii=False)),
                )
            update_ledger = context.get("discourse_update_ledger")
            candidates = context.get("prior_interpretation_candidates")
            turns = context.get("recent_turns")
            if isinstance(update_ledger, list) and update_ledger:
                item = update_ledger.pop(0)
                event_id = item.get("event_id", "") if isinstance(item, Mapping) else ""
                dropped_update_event_ids.append(str(event_id))
            elif isinstance(candidates, list) and candidates:
                item = candidates.pop(0)
                dropped_interpretation_ids.append(str(item.get("interpretation_id", "")))
            elif isinstance(turns, list) and turns:
                item = turns.pop(0)
                dropped_turn_ids.append(str(item.get("turn_id", "")))
            else:
                if context_truncated and not compact_manifest:
                    compact_manifest = True
                    # Keep only the minimal continuity signal in model input.
                    # Detailed loss counts and digests remain in the returned
                    # manifest, not in the token-constrained prompt.
                    context = {
                        "context_truncated": True,
                        "context_continuity_status": "incomplete_requires_clarification",
                        "context_rules": ["History omitted; ask, don't guess."],
                    }
                    continue
                if available_output < 16:
                    raise NativeLanguageProviderError(
                        "current utterance exceeds native model context window"
                    )
                return (
                    prompt, context_truncated, available_output,
                    json.loads(json.dumps(manifest, ensure_ascii=False)),
                )
            context_truncated = True
            context["context_truncated"] = True
            context["context_continuity_status"] = "incomplete_requires_clarification"
            rules = context.setdefault("context_rules", [])
            warning = (
                "Some prior context was omitted by the token budget; do not resolve "
                "references or constraints that depend on omitted context; ask for clarification."
            )
            if isinstance(rules, list) and warning not in rules:
                rules.append(warning)

    def generate_intent_draft(self, request: LanguageRequest) -> ProviderResponse:
        if not isinstance(request, LanguageRequest):
            raise TypeError("request must be LanguageRequest")
        prompt, context_truncated, max_new_tokens, context_loss_manifest = self._fit_prompt(request)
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
                "context_continuity_status": (
                    "incomplete_requires_clarification" if context_truncated else "complete"
                ),
                "context_loss_manifest": context_loss_manifest,
            },
        )
