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
import ctypes
import hashlib
import re
from typing import Any

from adgi.context_intake import DEFAULT_MAX_REQUEST_BYTES, DEFAULT_MAX_RETAINED_SOURCE_BYTES

from adgi.context_budget import (
    CANONICAL_CONTEXT_WINDOW_TOKENS,
    ContextBudget,
    ContextBudgetError,
    calculate_context_budget_from_token_count,
)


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
    memory_id: int | None = None
    retrieved_memory_ids: tuple[int, ...] = ()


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
        max_input_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
        max_retained_bytes: int = DEFAULT_MAX_RETAINED_SOURCE_BYTES,
        require_48_layers: bool = True,
        causal_memory: Any | None = None,
    ) -> None:
        if isinstance(chunk_tokens, bool) or not isinstance(chunk_tokens, int) or chunk_tokens <= 0:
            raise RuntimeContextError("chunk_tokens must be a positive integer")
        if isinstance(max_input_bytes, bool) or not isinstance(max_input_bytes, int) or max_input_bytes <= 0:
            raise RuntimeContextError("max_input_bytes must be a positive integer")
        if isinstance(max_retained_bytes, bool) or not isinstance(max_retained_bytes, int) or max_retained_bytes < max_input_bytes:
            raise RuntimeContextError("max_retained_bytes must be an integer >= max_input_bytes")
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
        self.max_retained_bytes = max_retained_bytes
        self._retained_bytes = 0
        self.require_48_layers = require_48_layers
        if causal_memory is not None:
            if not bool(getattr(config, "enable_lcsi", False)):
                raise RuntimeContextError(
                    "causal memory injection requires model.config.enable_lcsi=True"
                )
            if getattr(causal_memory, "d_model", None) != getattr(config, "d_model", None):
                raise RuntimeContextError("causal memory d_model must match the Transformer")
            if not callable(getattr(model, "token_embedding", None)):
                raise RuntimeContextError("causal memory integration requires model.token_embedding")
            try:
                model_parameter = next(model.parameters())
                memory_parameter = next(causal_memory.parameters())
            except (AttributeError, StopIteration, TypeError) as exc:
                raise RuntimeContextError("model and causal memory must expose parameters") from exc
            if model_parameter.device != memory_parameter.device or model_parameter.dtype != memory_parameter.dtype:
                raise RuntimeContextError("model and causal memory parameters must share device and dtype")
            if not callable(getattr(causal_memory, "empty_state", None)) or not callable(
                getattr(causal_memory, "retrieve", None)
            ) or not callable(getattr(causal_memory, "write", None)):
                raise RuntimeContextError("causal_memory must implement empty_state, retrieve and write")
        self.causal_memory = causal_memory
        self.sources: dict[str, ContextSource] = {}
        self._source_sessions: dict[str, str] = {}
        self._session_sources: dict[str, set[str]] = {}
        self._session_memory_states: dict[str, Any] = {}
        self._session_positions: dict[str, int] = {}
        self._session_memory_evidence: dict[str, dict[int, EvidenceSpan]] = {}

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

    def process_request(
        self,
        source_id: str,
        raw_bytes: bytes,
        *,
        serialized_prompt: str,
        session_id: str | None = None,
        context_window_tokens: int = CANONICAL_CONTEXT_WINDOW_TOKENS,
        output_reserve_tokens: int = 8192,
    ) -> tuple[ContextSource, ContextBudget]:
        """Enforce the complete serialized request budget before model execution.

        The caller must pass the exact canonical serialization sent to the model,
        including system/history/user framing/retrieval/tool content. `raw_bytes`
        remains independently bounded by a configurable raw-input safety guard
        (4 MiB by default), not by the model's token context window. The complete serialized prompt, not merely raw user text,
        is then tokenized and passed through every model window. The serializer
        must include the exact user text as a substring so inclusion is checked.
        """
        if not isinstance(raw_bytes, bytes):
            raise TypeError("raw_bytes must be bytes")
        if len(raw_bytes) > self.max_input_bytes:
            raise RuntimeContextError(
                f"input is {len(raw_bytes)} UTF-8 bytes; limit is {self.max_input_bytes}"
            )
        try:
            raw_text = raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise RuntimeContextError("input bytes are not valid UTF-8") from exc
        if not isinstance(serialized_prompt, str) or raw_text not in serialized_prompt:
            raise RuntimeContextError(
                "serialized_prompt must contain the exact decoded current user input"
            )
        # Tokenize once. The exact same IDs are used for admission, byte
        # reconstruction/evidence offsets, and every model window.
        try:
            token_ids = list(self.tokenizer.encode(
                serialized_prompt, add_bos=False, add_eos=False
            ))
            budget = calculate_context_budget_from_token_count(
                len(token_ids),
                window_tokens=context_window_tokens,
                output_reserve_tokens=output_reserve_tokens,
            )
        except (ContextBudgetError, TypeError, ValueError) as exc:
            raise RuntimeContextError(str(exc)) from exc
        # Run the exact admitted token stream through the actual model windows.
        source = self.process_text(
            source_id, serialized_prompt, session_id=session_id,
            enforce_input_byte_limit=False, _pretokenized_ids=token_ids,
        )
        return source, budget

    def process_bytes(
        self, source_id: str, raw_bytes: bytes, *, session_id: str | None = None
    ) -> ContextSource:
        """Accept raw UTF-8 bytes without replacement decoding or silent truncation."""
        if not isinstance(raw_bytes, bytes):
            raise TypeError("raw_bytes must be bytes")
        if len(raw_bytes) > self.max_input_bytes:
            raise RuntimeContextError(
                f"input is {len(raw_bytes)} UTF-8 bytes; limit is {self.max_input_bytes}"
            )
        try:
            text = raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise RuntimeContextError("input bytes are not valid UTF-8") from exc
        return self.process_text(source_id, text, session_id=session_id)

    def process_text(
        self, source_id: str, text: str, *, session_id: str | None = None,
        enforce_input_byte_limit: bool = True,
        _pretokenized_ids: list[int] | None = None,
    ) -> ContextSource:
        if not isinstance(source_id, str) or not source_id.strip():
            raise RuntimeContextError("source_id must be a non-empty string")
        if not isinstance(text, str):
            raise TypeError("text must be str")
        raw = text.encode("utf-8", errors="strict")
        if enforce_input_byte_limit and len(raw) > self.max_input_bytes:
            raise RuntimeContextError(
                f"input is {len(raw)} UTF-8 bytes; limit is {self.max_input_bytes}"
            )
        if source_id in self.sources:
            raise RuntimeContextError(f"source_id already exists: {source_id}")
        if self._retained_bytes + len(raw) > self.max_retained_bytes:
            raise RuntimeContextError(
                f"retained source bytes would exceed configured limit {self.max_retained_bytes}"
            )
        if session_id is None:
            session_id = source_id
        if not isinstance(session_id, str) or not session_id.strip():
            raise RuntimeContextError("session_id must be a non-empty string")

        token_ids = (
            list(_pretokenized_ids) if _pretokenized_ids is not None
            else list(self.tokenizer.encode(text, add_bos=False, add_eos=False))
        )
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
        memory_state = None
        memory_position = self._session_positions.get(session_id, 0)
        memory_evidence = dict(self._session_memory_evidence.get(session_id, {}))
        if self.causal_memory is not None:
            memory_state = self._session_memory_states.get(session_id)
            if memory_state is None:
                memory_state = self.causal_memory.empty_state(
                    1,
                    device=device,
                    dtype=self.model.token_embedding.weight.dtype,
                )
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
        was_memory_training = bool(self.causal_memory.training) if self.causal_memory is not None else False
        try:
            self.model.eval()
            if self.causal_memory is not None:
                self.causal_memory.eval()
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
                    model_kwargs = {
                        "compute_logits": False,
                        "return_hidden_states": True,
                    }
                    memory_read = None
                    if self.causal_memory is not None:
                        query_vector = self.model.token_embedding(input_ids).mean(dim=1)
                        memory_read = self.causal_memory.retrieve(
                            query_vector,
                            memory_state,
                            current_position=memory_position,
                        )
                        if memory_read.values.shape[1] > 0 and bool(memory_read.mask.any().item()):
                            model_kwargs.update({
                                "cognitive_state_vectors": memory_read.values,
                                "cognitive_state_mask": memory_read.mask,
                                "cognitive_state_mode": "cross_attention",
                            })
                    result = self.model(input_ids, **model_kwargs)
                    hidden = result.get("hidden_states") if isinstance(result, dict) else None
                    if (
                        hidden is None or hidden.ndim != 3 or hidden.shape[0] != 1
                        or hidden.shape[1] != len(window)
                        or hidden.shape[2] != self.model.config.d_model
                    ):
                        raise RuntimeContextError("model must return [1, tokens, d_model] hidden_states")
                    if any(count != 1 for count in layer_calls):
                        raise RuntimeContextError(
                            "each physical Transformer layer must execute exactly once per inference window"
                        )
                    layer_calls[:] = [0 for _ in layer_calls]
                    byte_start, byte_end = byte_offsets[token_start], byte_offsets[token_end]
                    chunk_bytes = raw[byte_start:byte_end]
                    if b"".join(pieces[token_start:token_end]) != chunk_bytes:
                        raise RuntimeContextError("chunk byte coverage mismatch")
                    memory_id = None
                    retrieved_ids: tuple[int, ...] = ()
                    if self.causal_memory is not None:
                        parent_ids = None
                        if memory_read is not None and memory_read.memory_ids.numel():
                            valid_ids = memory_read.memory_ids[0][memory_read.mask[0]]
                            retrieved_ids = tuple(int(value) for value in valid_ids.tolist())
                            parent_ids = valid_ids.unsqueeze(0)
                        memory_state = self.causal_memory.write(
                            hidden,
                            memory_state,
                            position_start=memory_position,
                            position_end=memory_position + len(window),
                            parent_memory_ids=parent_ids,
                        )
                        active_memory_ids = set(int(value) for value in memory_state.memory_ids[0].tolist())
                        memory_evidence = {
                            key: value for key, value in memory_evidence.items()
                            if key in active_memory_ids
                        }
                        memory_id = int(memory_state.memory_ids[0, -1].item())
                    hidden_bytes = (
                        hidden.detach().cpu().contiguous()
                        .view(torch.uint8).reshape(-1)
                    )
                    hidden_state_digest = hashlib.sha256(
                        str(hidden.dtype).encode("ascii") + b"\0"
                        + ctypes.string_at(hidden_bytes.data_ptr(), hidden_bytes.numel())
                    ).hexdigest()
                    span = EvidenceSpan(
                        source_id=source_id,
                        chunk_index=chunk_index,
                        byte_start=byte_start,
                        byte_end=byte_end,
                        token_start=token_start,
                        token_end=token_end,
                        text=chunk_bytes.decode("utf-8", errors="strict"),
                        hidden_state_digest=hidden_state_digest,
                        memory_id=memory_id,
                        retrieved_memory_ids=retrieved_ids,
                    )
                    spans.append(span)
                    if memory_id is not None:
                        memory_evidence[memory_id] = span
                    memory_position += len(window)
                    token_start = token_end
                    chunk_index += 1
    
        finally:
            for handle in hook_handles:
                handle.remove()
            self.model.train(was_training)
            if self.causal_memory is not None:
                self.causal_memory.train(was_memory_training)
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
        self._retained_bytes += len(raw)
        self._source_sessions[source_id] = session_id
        self._session_sources.setdefault(session_id, set()).add(source_id)
        if self.causal_memory is not None:
            self._session_memory_states[session_id] = memory_state
            self._session_positions[session_id] = memory_position
            self._session_memory_evidence[session_id] = memory_evidence
        return source

    def release_source(self, source_id: str) -> bool:
        """Release one retained source and its private causal-memory session.

        A source in a shared causal-memory session cannot be removed alone:
        its memory slots may be parents of other sources. Use release_session()
        to remove the complete shared session atomically from runtime indexes.
        """
        if not isinstance(source_id, str) or not source_id.strip():
            raise RuntimeContextError("source_id must be a non-empty string")
        source = self.sources.get(source_id)
        if source is None:
            return False
        session_id = self._source_sessions.get(source_id)
        session_sources = self._session_sources.get(session_id, set())
        if self.causal_memory is not None and len(session_sources) > 1:
            raise RuntimeContextError(
                "cannot release one source from a shared causal-memory session; release the complete session"
            )

        self.sources.pop(source_id)
        self._retained_bytes -= len(source.raw_bytes)
        self._source_sessions.pop(source_id, None)
        if session_id is not None:
            session_sources.discard(source_id)
            if not session_sources:
                self._session_sources.pop(session_id, None)
                self._session_memory_states.pop(session_id, None)
                self._session_positions.pop(session_id, None)
                self._session_memory_evidence.pop(session_id, None)
        return True

    def release_session(self, session_id: str) -> int:
        """Release every source and causal-memory state owned by one session."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise RuntimeContextError("session_id must be a non-empty string")
        source_ids = tuple(self._session_sources.get(session_id, set()))
        removed = 0
        for source_id in source_ids:
            source = self.sources.pop(source_id, None)
            if source is not None:
                self._retained_bytes -= len(source.raw_bytes)
                removed += 1
            self._source_sessions.pop(source_id, None)
        self._session_sources.pop(session_id, None)
        self._session_memory_states.pop(session_id, None)
        self._session_positions.pop(session_id, None)
        self._session_memory_evidence.pop(session_id, None)
        return removed

    def retrieve_causal_evidence(
        self, query: str, *, session_id: str, top_k: int | None = None
    ) -> list[EvidenceSpan]:
        """Retrieve prior source spans using the supplied learned causal-memory module."""
        if self.causal_memory is None:
            raise RuntimeContextError("no learned causal-memory module was configured")
        if not isinstance(query, str) or not query.strip():
            raise RuntimeContextError("query must be non-empty text")
        if not isinstance(session_id, str) or not session_id.strip():
            raise RuntimeContextError("session_id must be a non-empty string")
        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0):
            raise RuntimeContextError("top_k must be a non-negative integer or None")
        state = self._session_memory_states.get(session_id)
        if state is None:
            return []
        token_ids = list(self.tokenizer.encode(query, add_bos=False, add_eos=False))
        if not token_ids:
            return []
        if len(token_ids) > self.chunk_tokens:
            token_ids = token_ids[:self.chunk_tokens]
        try:
            import torch
        except ImportError as exc:
            raise RuntimeContextError("PyTorch is required for causal evidence retrieval") from exc
        device = self.model.token_embedding.weight.device
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        query_vector = self.model.token_embedding(input_ids).mean(dim=1)
        was_training = bool(self.causal_memory.training)
        try:
            self.causal_memory.eval()
            with torch.inference_mode():
                read = self.causal_memory.retrieve(
                    query_vector,
                    state,
                    current_position=self._session_positions[session_id],
                )
        finally:
            self.causal_memory.train(was_training)
        evidence_map = self._session_memory_evidence.get(session_id, {})
        ranked = []
        for index, memory_id in enumerate(read.memory_ids[0].tolist()):
            if not bool(read.mask[0, index].item()):
                continue
            span = evidence_map.get(int(memory_id))
            if span is not None:
                ranked.append((float(read.scores[0, index].item()), span))
        ranked.sort(key=lambda item: -item[0])
        limit = len(ranked) if top_k is None else top_k
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise RuntimeContextError("top_k must be a non-negative integer or None")
        return [span for _, span in ranked[:limit]]

    @staticmethod
    def _terms(text: str) -> set[str]:
        return {term.casefold() for term in re.findall(r"\w+", text, flags=re.UNICODE) if term}

    def retrieve_evidence(
        self, query: str, *, top_k: int = 5,
        source_ids: tuple[str, ...] | list[str] | None = None,
    ) -> list[EvidenceSpan]:
        if not isinstance(query, str) or not query.strip():
            raise RuntimeContextError("query must be non-empty text")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise RuntimeContextError("top_k must be a positive integer")
        if source_ids is None:
            sources = tuple(self.sources.values())
        else:
            if not isinstance(source_ids, (list, tuple)) or any(
                not isinstance(source_id, str) or not source_id.strip()
                for source_id in source_ids
            ):
                raise RuntimeContextError("source_ids must be a list or tuple of non-empty strings")
            if len(set(source_ids)) != len(source_ids):
                raise RuntimeContextError("source_ids must not contain duplicates")
            missing = sorted(set(source_ids) - set(self.sources))
            if missing:
                raise RuntimeContextError("one or more requested evidence sources are unavailable")
            sources = tuple(self.sources[source_id] for source_id in source_ids)
        terms = self._terms(query)
        if not terms:
            return []
        ranked = []
        for source in sources:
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
