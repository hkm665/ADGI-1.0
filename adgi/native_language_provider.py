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
        cognitive_state_mode: str = "pooled",
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for the native language provider") from _TORCH_IMPORT_ERROR
        if not callable(getattr(model, "generate", None)) or not hasattr(model, "config"):
            raise TypeError("model must expose config and generate()")
        resolved_tokenizer = tokenizer if tokenizer is not None else ByteTokenizer()
        if not callable(getattr(resolved_tokenizer, "encode", None)) or not callable(getattr(resolved_tokenizer, "decode", None)):
            raise TypeError("tokenizer must expose encode() and decode()")
        tokenizer_vocab_size = getattr(resolved_tokenizer, "vocab_size", None)
        model_vocab_size = getattr(model.config, "vocab_size", None)
        if isinstance(tokenizer_vocab_size, bool) or not isinstance(tokenizer_vocab_size, int):
            raise NativeLanguageProviderError("tokenizer must declare an integer vocab_size")
        if isinstance(model_vocab_size, bool) or not isinstance(model_vocab_size, int):
            raise NativeLanguageProviderError("model config must declare an integer vocab_size")
        if tokenizer_vocab_size != model_vocab_size:
            raise NativeLanguageProviderError(
                f"model vocabulary ({model_vocab_size}) does not match tokenizer vocabulary ({tokenizer_vocab_size})"
            )
        self.model = model
        self.tokenizer = resolved_tokenizer
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        self.model_version = str(model_version)
        self.checkpoint_digest = str(checkpoint_digest)
        self.tokenizer_id = getattr(
            self.tokenizer,
            "tokenizer_id",
            "utf8-byte-v1" if isinstance(self.tokenizer, ByteTokenizer) else None,
        )
        self.tokenizer_fingerprint = getattr(self.tokenizer, "fingerprint", None)
        if self.tokenizer_fingerprint is None and self.tokenizer_id is not None:
            # Legacy byte tokenizers have no serialized metadata. Give their
            # fixed encoding contract a stable identity instead of an empty field.
            identity = {
                "schema": "adgi-tokenizer-identity-v1",
                "tokenizer": self.tokenizer_id,
                "vocab_size": self.tokenizer.vocab_size,
            }
            canonical = json.dumps(
                identity, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            self.tokenizer_fingerprint = hashlib.sha256(canonical).hexdigest()
        if prompt_contract_version not in SUPPORTED_SEMANTIC_FRAME_PROMPTS:
            raise ValueError(f"unsupported checkpoint prompt contract: {prompt_contract_version!r}")
        self.prompt_contract_version = prompt_contract_version
        if cognitive_state_mode not in ("pooled", "cross_attention"):
            raise ValueError("cognitive_state_mode must be 'pooled' or 'cross_attention'")
        self.cognitive_state_mode = cognitive_state_mode
        if getattr(self.model.config, "enable_lcsi", False) and not callable(
            getattr(self.model, "encode_cognitive_state_records", None)
        ):
            raise TypeError("LCSI-enabled model must expose encode_cognitive_state_records()")

    @property
    def checkpoint_manifest(self) -> dict[str, Any]:
        """Return the inference identity binding model checkpoint and tokenizer snapshot."""
        return {
            "schema": "adgi-native-inference-manifest-v1",
            "checkpoint_sha256": self.checkpoint_digest,
            "model_version": self.model_version,
            "tokenizer": self.tokenizer_id,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "vocab_size": self.tokenizer.vocab_size,
            "prompt_contract_version": self.prompt_contract_version,
        }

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
        if not isinstance(training_state, Mapping):
            raise NativeLanguageProviderError("checkpoint training_state must be an object")
        training_config = training_state.get("training_config", {})
        if not isinstance(training_config, Mapping):
            raise NativeLanguageProviderError("checkpoint training_config must be an object")
        cognitive_state_mode = training_config.get("cognitive_state_mode", "pooled")
        if cognitive_state_mode not in ("pooled", "cross_attention"):
            raise NativeLanguageProviderError("checkpoint cognitive_state_mode is unsupported")
        if cognitive_state_mode == "cross_attention" and not config.enable_lcsi:
            raise NativeLanguageProviderError(
                "cross_attention checkpoint mode requires an LCSI-enabled model"
            )
        version = str(training_state.get("model_version") or digest[:16])
        return cls(
            model,
            tokenizer=tokenizer,
            device=device,
            model_version=version,
            checkpoint_digest=digest,
            prompt_contract_version=prompt_contract_version,
            cognitive_state_mode=cognitive_state_mode,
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

    def _fit_prompt(self, request: LanguageRequest) -> tuple[str, bool, int, dict[str, Any], dict[str, Any]]:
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
                    json.loads(json.dumps(manifest, ensure_ascii=False)), context,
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
                    json.loads(json.dumps(manifest, ensure_ascii=False)), context,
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

    def _encode_cognitive_state_context(self, context: Mapping[str, Any]):
        """Encode only provenance-typed, explicitly non-authoritative dialogue state."""
        if not getattr(self.model.config, "enable_lcsi", False):
            return None, None, {"enabled": False, "record_count": 0, "token_count": 0}
        records: list[tuple[int, str]] = []
        turns = context.get("recent_turns", [])
        if isinstance(turns, list):
            for turn in turns[-16:]:
                if not isinstance(turn, Mapping):
                    continue
                if turn.get("role") != "user" or turn.get("source") != "user_input":
                    continue
                content = turn.get("content")
                if isinstance(content, str) and content.strip():
                    records.append((0, "USER_STATEMENT_UNVERIFIED: " + content.strip()))
        candidates = context.get("prior_interpretation_candidates", [])
        if isinstance(candidates, list):
            for item in candidates[-8:]:
                if not isinstance(item, Mapping):
                    continue
                frame = item.get("semantic_frame")
                if item.get("epistemic_status") != "candidate_not_verified_fact" or not isinstance(frame, Mapping):
                    continue
                encoded = json.dumps(dict(frame), ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False)
                records.append((1, "UNVERIFIED_MODEL_INTERPRETATION: " + encoded))
        valid_user_turn_ids = {
            turn.get("turn_id")
            for turn in turns
            if isinstance(turn, Mapping)
            and turn.get("role") == "user"
            and turn.get("source") == "user_input"
            and isinstance(turn.get("turn_id"), str)
        } if isinstance(turns, list) else set()
        updates = context.get("discourse_update_ledger", [])
        if isinstance(updates, list):
            for item in updates[-8:]:
                if not isinstance(item, Mapping):
                    continue
                validation = item.get("target_validation")
                update = item.get("update")
                if (
                    not isinstance(validation, Mapping)
                    or validation.get("status") != "resolved_user_turn"
                    or item.get("target_turn_id") not in valid_user_turn_ids
                    or item.get("epistemic_status") != "candidate_not_verified_fact"
                    or item.get("applied") is not False
                    or not isinstance(update, Mapping)
                ):
                    continue
                encoded = json.dumps({
                    "target_turn_id": item.get("target_turn_id"),
                    "update": dict(update),
                    "status": "unapplied_candidate",
                }, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                records.append((2, "UNAPPLIED_DIALOGUE_UPDATE_PROPOSAL: " + encoded))
        # Keep the newest records per channel, then allocate the bounded
        # state budget fairly. Without interleaving, 16 long user turns can
        # consume all 2,048 ByteTokenizer tokens before any interpretation or
        # unapplied correction reaches the model.
        records = records[-32:]
        by_channel = {
            channel_id: [item for item in records if item[0] == channel_id][::-1]
            for channel_id in (0, 1, 2)
        }
        channel_weights = ((0, 2), (1, 1), (2, 1))
        scheduled: list[tuple[int, str]] = []
        while any(by_channel.values()):
            for channel_id, weight in channel_weights:
                for _ in range(weight):
                    if by_channel[channel_id]:
                        scheduled.append(by_channel[channel_id].pop(0))
        token_rows: list[tuple[int, list[int]]] = []
        total_tokens = 0
        omitted_record_count = 0
        omitted_token_count = 0
        for channel_id, text in scheduled:
            token_ids = self.tokenizer.encode(text, add_bos=False)
            if not token_ids:
                continue
            remaining = 2048 - total_tokens
            # Cognitive-state rows are atomic records. Never cut a token stream
            # mid-record or mid-JSON; omit it and expose the loss in the manifest.
            if len(token_ids) > 128 or len(token_ids) > remaining:
                omitted_record_count += 1
                omitted_token_count += len(token_ids)
                continue
            token_rows.append((channel_id, token_ids))
            total_tokens += len(token_ids)
        if not token_rows:
            return None, None, {
                "enabled": True, "record_count": 0, "token_count": 0,
                "omitted_record_count": omitted_record_count,
                "omitted_token_count": omitted_token_count,
            }
        max_length = max(len(row[1]) for row in token_rows)
        ids = torch.full((1, len(token_rows), max_length), ByteTokenizer.PAD,
                         dtype=torch.long, device=self.device)
        types = torch.zeros_like(ids)
        mask = torch.zeros_like(ids)
        channel_counts: dict[str, int] = {}
        for index, (channel_id, token_ids) in enumerate(token_rows):
            length = len(token_ids)
            ids[0, index, :length] = torch.tensor(token_ids, dtype=torch.long, device=self.device)
            types[0, index, :length] = channel_id
            mask[0, index, :length] = 1
            channel_counts[str(channel_id)] = channel_counts.get(str(channel_id), 0) + 1
        vectors, record_mask = self.model.encode_cognitive_state_records(ids, types, mask)
        return vectors, record_mask, {
            "enabled": True,
            "mode": self.cognitive_state_mode,
            "record_count": len(token_rows),
            "token_count": total_tokens,
            "channel_counts": channel_counts,
            "omitted_record_count": omitted_record_count,
            "omitted_token_count": omitted_token_count,
        }

    def generate_intent_draft(self, request: LanguageRequest) -> ProviderResponse:
        if not isinstance(request, LanguageRequest):
            raise TypeError("request must be LanguageRequest")
        prompt, context_truncated, max_new_tokens, context_loss_manifest, fitted_context = self._fit_prompt(request)
        input_ids = torch.tensor(
            [self.tokenizer.encode(prompt, add_bos=True)],
            dtype=torch.long,
            device=self.device,
        )
        self.model.eval()
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "eos_token_id": ByteTokenizer.EOS,
        }
        with torch.inference_mode():
            cognitive_state_vectors, cognitive_state_mask, cognitive_state_manifest = (
                self._encode_cognitive_state_context(fitted_context)
            )
            if cognitive_state_vectors is not None:
                generation_kwargs.update({
                    "cognitive_state_vectors": cognitive_state_vectors,
                    "cognitive_state_mask": cognitive_state_mask,
                    "cognitive_state_mode": self.cognitive_state_mode,
                })
            generated = self.model.generate(input_ids, **generation_kwargs)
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
                "checkpoint_manifest": self.checkpoint_manifest,
                "generated_token_count": len(new_tokens),
                "output_validated": True,
                "context_truncated": context_truncated,
                "context_continuity_status": (
                    "incomplete_requires_clarification" if context_truncated else "complete"
                ),
                "context_loss_manifest": context_loss_manifest,
                "cognitive_state": cognitive_state_manifest,
            },
        )
