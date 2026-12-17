"""Bounded long-input inference with immutable byte-exact evidence spans.

This first runtime layer deliberately separates three facts:
- raw source bytes are retained exactly;
- every tokenizer token is assigned to exactly one inference window;
- model computation is performed window-by-window through the complete model.

Retrieval here is a deterministic lexical baseline over retained source spans. It
is not presented as learned semantic memory; that is a separately gated adapter.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Any


@dataclass(frozen=True)
class EvidenceSpan:
    source_id: str
    chunk_index: int
    byte_start: int
    byte_end: int
    token_start: int
    token_end: int
    text: str
    hidden_state_digest: str


@dataclass(frozen=True)
class ContextSource:
    source_id: str
    sha256: str
    raw_bytes: bytes
    token_count: int
    spans: tuple[EvidenceSpan, ...]


class RuntimeContextError(ValueError):
    """Raised when an input cannot be represented without losing source bytes."""


class LongContextRuntime:
    """Process long UTF-8 input through bounded windows and preserve exact evidence.

    The model is called on every window without selecting a layer range, so its
    normal forward path executes all configured physical Transformer layers.
    Position IDs reset per window; cross-window dependencies are not claimed to
    be equivalent to dense global attention.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        chunk_tokens: int = 4096,
        max_input_bytes: int = 614400,
        require_48_layers: bool = True,
    ) -> None:
        if isinstance(chunk_tokens, bool) or not isinstance(chunk_tokens, int) or chunk_tokens <= 0:
            raise RuntimeContextError("chunk_tokens must be a positive integer")
        if isinstance(max_input_bytes, bool) or not isinstance(max_input_bytes, int) or max_input_bytes <= 0:
            raise RuntimeContextError("max_input_bytes must be a positive integer")
        config = getattr(model, "config", None)
        if config is None or not isinstance(getattr(config, "n_layers", None), int):
            raise RuntimeContextError("model must expose config.n_layers")
        physical_layers = getattr(model, "layers", None)
        if physical_layers is None or len(physical_layers) != config.n_layers:
            raise RuntimeContextError("model physical layer stack must match config.n_layers")
        if require_48_layers and (config.n_layers != 48 or len(physical_layers) != 48):
            raise RuntimeContextError("canonical runtime requires exactly 48 physical Transformer layers")
        model_limit = getattr(config, "max_seq_len", None)
        if not isinstance(model_limit, int) or model_limit <= 0:
            raise RuntimeContextError("model must expose a positive config.max_seq_len")
        if chunk_tokens > model_limit:
            raise RuntimeContextError("chunk_tokens cannot exceed model.config.max_seq_len")
        if not callable(getattr(tokenizer, "encode", None)):
            raise RuntimeContextError("tokenizer must expose encode(text, add_bos, add_eos)")
        self.model = model
        self.tokenizer = tokenizer
        self.chunk_tokens = chunk_tokens
        self.max_input_bytes = max_input_bytes
        self.require_48_layers = require_48_layers
        self.sources: dict[str, ContextSource] = {}

    def _token_bytes(self, token_ids: list[int]) -> list[bytes]:
        pieces = getattr(self.tokenizer, "_pieces", None)
        if pieces is not None:
            try:
                return [pieces[token_id] for token_id in token_ids]
            except (IndexError, TypeError):
                raise RuntimeContextError("tokenizer emitted an ID without a reversible byte piece")
        # Native byte tokenizer fallback: IDs 4..259 map to individual UTF-8 bytes.
        if all(4 <= token_id < 260 for token_id in token_ids):
            return [bytes((token_id - 4,)) for token_id in token_ids]
        raise RuntimeContextError("tokenizer must expose reversible byte pieces for exact source offsets")

    def process_text(self, source_id: str, text: str) -> ContextSource:
        if not isinstance(source_id, str) or not source_id.strip():
            raise RuntimeContextError("source_id must be a non-empty string")
        if not isinstance(text, str):
            raise TypeError("text must be str")
        raw = text.encode("utf-8", errors="strict")
        if len(raw) > self.max_input_bytes:
            raise RuntimeContextError(
                f"input is {len(raw)} UTF-8 bytes; limit is {self.max_input_bytes}"
            )
        if source_id in self.sources:
            raise RuntimeContextError(f"source_id already exists: {source_id}")

        token_ids = list(self.tokenizer.encode(text, add_bos=False, add_eos=False))
        pieces = self._token_bytes(token_ids)
        reconstructed = b"".join(pieces)
        if reconstructed != raw:
            raise RuntimeContextError("tokenizer output is not byte-exact; refusing lossy evidence indexing")

        try:
            import torch
        except ImportError as exc:
            raise RuntimeContextError("PyTorch is required for model inference") from exc

        device = next(self.model.parameters()).device
        byte_offsets = [0]
        for piece in pieces:
            byte_offsets.append(byte_offsets[-1] + len(piece))
        spans: list[EvidenceSpan] = []
        layer_calls = [0 for _ in self.model.layers]
        hook_handles = [
            layer.register_forward_hook(
                lambda _module, _inputs, _output, index=index: layer_calls.__setitem__(
                    index, layer_calls[index] + 1
                )
            )
            for index, layer in enumerate(self.model.layers)
        ]
        was_training = bool(self.model.training)
        try:
            self.model.eval()
            with torch.inference_mode():
                token_start = 0
                chunk_index = 0
                while token_start < len(token_ids):
                    token_end = min(token_start + self.chunk_tokens, len(token_ids))
                    # UTF-8 code points may span multiple byte tokens. Move the
                    # window edge backward to the previous valid code-point boundary.
                    while token_end > token_start:
                        candidate = raw[byte_offsets[token_start]:byte_offsets[token_end]]
                        try:
                            candidate.decode("utf-8", errors="strict")
                            break
                        except UnicodeDecodeError:
                            token_end -= 1
                    if token_end == token_start:
                        raise RuntimeContextError(
                            "chunk_tokens is too small to contain the next complete UTF-8 code point"
                        )
                    window = token_ids[token_start:token_end]
                    input_ids = torch.tensor([window], dtype=torch.long, device=device)
                    result = self.model(
                        input_ids,
                        compute_logits=False,
                        return_hidden_states=True,
                    )
                    hidden = result.get("hidden_states") if isinstance(result, dict) else None
                    if hidden is None or hidden.ndim != 3 or hidden.shape[1] != len(window):
                        raise RuntimeContextError("model must return [batch, tokens, hidden] hidden_states")
                    if any(count != 1 for count in layer_calls):
                        raise RuntimeContextError(
                            "each physical Transformer layer must execute exactly once per inference window"
                        )
                    layer_calls[:] = [0 for _ in layer_calls]
                    byte_start, byte_end = byte_offsets[token_start], byte_offsets[token_end]
                    chunk_bytes = raw[byte_start:byte_end]
                    if b"".join(pieces[token_start:token_end]) != chunk_bytes:
                        raise RuntimeContextError("chunk byte coverage mismatch")
                    spans.append(EvidenceSpan(
                        source_id=source_id,
                        chunk_index=chunk_index,
                        byte_start=byte_start,
                        byte_end=byte_end,
                        token_start=token_start,
                        token_end=token_end,
                        text=chunk_bytes.decode("utf-8", errors="strict"),
                        hidden_state_digest=hashlib.sha256(
                            hidden.detach().float().cpu().contiguous().numpy().tobytes()
                        ).hexdigest(),
                    ))
                    token_start = token_end
                    chunk_index += 1
    
        finally:
            for handle in hook_handles:
                handle.remove()
            self.model.train(was_training)
        if byte_offsets[-1] != len(raw):
            raise RuntimeContextError("token byte offsets do not cover the complete source")
        source = ContextSource(
            source_id=source_id,
            sha256=hashlib.sha256(raw).hexdigest(),
            raw_bytes=raw,
            token_count=len(token_ids),
            spans=tuple(spans),
        )
        self.sources[source_id] = source
        return source

    @staticmethod
    def _terms(text: str) -> set[str]:
        return {term.casefold() for term in re.findall(r"\w+", text, flags=re.UNICODE) if term}

    def retrieve_evidence(self, query: str, *, top_k: int = 5) -> list[EvidenceSpan]:
        if not isinstance(query, str) or not query.strip():
            raise RuntimeContextError("query must be non-empty text")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise RuntimeContextError("top_k must be a positive integer")
        terms = self._terms(query)
        if not terms:
            return []
        ranked = []
        for source in self.sources.values():
            for span in source.spans:
                span_terms = self._terms(span.text)
                overlap = len(terms & span_terms)
                if overlap:
                    ranked.append((overlap, source.source_id, span.chunk_index, span))
        ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [item[3] for item in ranked[:top_k]]

    def get_evidence_bytes(self, span: EvidenceSpan) -> bytes:
        source = self.sources.get(span.source_id)
        if source is None:
            raise RuntimeContextError("evidence source is not present in this runtime")
        if not (0 <= span.byte_start <= span.byte_end <= len(source.raw_bytes)):
            raise RuntimeContextError("evidence span is outside its immutable source")
        raw = source.raw_bytes[span.byte_start:span.byte_end]
        if raw.decode("utf-8", errors="strict") != span.text:
            raise RuntimeContextError("evidence span no longer matches retained source bytes")
        return raw
