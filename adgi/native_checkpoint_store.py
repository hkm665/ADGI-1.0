"""Native Transformer checkpoint integration with the durable checkpoint store.

Restore is prepared on deep-copied candidate objects. The caller's live model,
optimizer, replay buffer, data provider and RNG stream are not activated here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import struct
from collections.abc import Mapping as MappingABC
from contextlib import contextmanager
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .checkpoint_store import CheckpointStore
try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None


from .native_training import (
    CHECKPOINT_SCHEMA,
    _capture_runtime_state,
    _read_data_source_state,
    _restore_data_source_state,
    _restore_runtime_state,
    load_native_checkpoint,
    save_native_checkpoint,
)


@dataclass
class NativeCheckpointCandidate:
    """A fully restored but not-yet-activated candidate training state."""

    model: Any
    optimizer: Any
    replay_buffer: Any
    data_stateful: Any
    training_state: Mapping[str, Any]
    tokenizer_metadata: Mapping[str, Any]
    runtime_state: Mapping[str, Any] | None
    store_head: Mapping[str, Any]
    continual_learning_state: Mapping[str, Any] | None = None


def _stable_checkpoint_state_digest(value: Any) -> str:
    """Hash a checkpoint tree by logical tensor/value content, not ZIP bytes.

    torch.save container bytes may vary between equivalent serializations. The
    idempotency identity must therefore describe the restored state itself.
    """
    digest = hashlib.sha256()

    def update(item: Any) -> None:
        if torch is not None and isinstance(item, torch.Tensor):
            # clone() forces an exact-size storage even when the input is
            # already contiguous but is a view into a larger backing allocation.
            tensor = item.detach().to(device="cpu").clone(
                memory_format=torch.contiguous_format
            )
            if tensor.layout != torch.strided:
                raise TypeError("checkpoint state digest supports dense strided tensors only")
            digest.update(b"T")
            update(str(tensor.dtype))
            update(tuple(tensor.shape))
            digest.update(struct.pack(">Q", tensor.numel() * tensor.element_size()))
            # The clone above gives this tensor an exact-size storage. Read
            # storage bytes directly so hashing works without NumPy, including
            # bfloat16 and empty tensors.
            digest.update(bytes(tensor.untyped_storage()))
        elif item is None:
            digest.update(b"N")
        elif isinstance(item, bool):
            digest.update(b"B1" if item else b"B0")
        elif isinstance(item, int):
            encoded = str(item).encode("ascii")
            digest.update(b"I" + struct.pack(">Q", len(encoded)) + encoded)
        elif isinstance(item, float):
            if not (float("-inf") < item < float("inf")):
                raise ValueError("checkpoint state digest rejects non-finite floats")
            digest.update(b"F" + struct.pack(">d", item))
        elif isinstance(item, str):
            encoded = item.encode("utf-8")
            digest.update(b"S" + struct.pack(">Q", len(encoded)) + encoded)
        elif isinstance(item, bytes):
            digest.update(b"Y" + struct.pack(">Q", len(item)) + item)
        elif isinstance(item, MappingABC):
            digest.update(b"M" + struct.pack(">Q", len(item)))
            for key in sorted(item, key=lambda entry: (type(entry).__name__, repr(entry))):
                update(key)
                update(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update((b"L" if isinstance(item, list) else b"Q") + struct.pack(">Q", len(item)))
            for entry in item:
                update(entry)
        else:
            raise TypeError(
                f"unsupported checkpoint state value for stable digest: {type(item).__name__}"
            )

    update(value)
    return digest.hexdigest()


def save_native_checkpoint_to_store(
    store: CheckpointStore,
    session_id: str,
    owner: str,
    fencing_token: int,
    *,
    expected_generation: int,
    expected_parent_digest: str | None,
    idempotency_key: str,
    model: Any,
    optimizer: Any = None,
    training_state: Mapping[str, Any] | None = None,
    tokenizer_metadata: Mapping[str, Any] | None = None,
    **checkpoint_state: Any,
) -> dict[str, Any]:
    """Serialize a native checkpoint and commit it through the fenced object store."""
    with tempfile.TemporaryDirectory(prefix="adgi-native-checkpoint-") as directory:
        path = Path(directory) / "native-checkpoint.pt"
        save_native_checkpoint(
            path,
            model,
            optimizer=optimizer,
            training_state=training_state,
            tokenizer_metadata=tokenizer_metadata,
            **checkpoint_state,
        )
        payload = path.read_bytes()
        try:
            if torch is None:
                raise RuntimeError("PyTorch is required to inspect a native checkpoint")
            checkpoint_payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ValueError(
                f"unable to inspect serialized native checkpoint state: {exc}"
            ) from exc

    metadata = {
        "native_checkpoint_schema": CHECKPOINT_SCHEMA,
        "model_config": model.config.to_dict(),
        "tokenizer_metadata": dict(tokenizer_metadata or {}),
        "checkpoint_state_sha256": _stable_checkpoint_state_digest(checkpoint_payload),
    }
    # Resolve a lost-response retry before consulting the current head or lease.
    # This permits a previously committed identical request to be acknowledged
    # after lease expiry, without advancing the generation a second time.
    prior = store.get_commit(session_id, idempotency_key)
    if prior is not None:
        if prior["manifest"]["metadata"] != metadata:
            from .checkpoint_store import IdempotencyConflict
            raise IdempotencyConflict(
                "idempotency key was already committed with different checkpoint bytes or metadata"
            )
        prior["replayed"] = True
        return prior
    return store.commit_checkpoint(
        session_id,
        owner,
        fencing_token,
        expected_generation=expected_generation,
        expected_parent_digest=expected_parent_digest,
        idempotency_key=idempotency_key,
        payload=payload,
        metadata=metadata,
    )


def restore_native_checkpoint_candidate(
    store: CheckpointStore,
    session_id: str,
    model: Any,
    *,
    optimizer: Any = None,
    replay_buffer: Any = None,
    data_stateful: Any = None,
    map_location: Any = "cpu",
    **load_options: Any,
) -> NativeCheckpointCandidate:
    """Prepare a checkpoint restore on isolated copies without mutating live state.

    The optimizer is deep-copied together with its model so parameter references
    remain connected to the candidate model. A stateful data provider must expose
    clone_for_restore() returning an independent provider with state_dict(),
    load_state_dict() and, for strict preflight, validate_state_dict(state).
    The returned candidate is not active until the caller atomically switches its
    training references and restores its RNG state.
    """
    head = store.get_head(session_id)
    if head is None:
        raise ValueError(f"checkpoint session {session_id!r} has no committed head")

    original_rng = _capture_runtime_state()
    try:
        candidate_model, candidate_optimizer, candidate_replay = copy.deepcopy(
            (model, optimizer, replay_buffer)
        )
        candidate_data = None
        if data_stateful is not None:
            clone = getattr(data_stateful, "clone_for_restore", None)
            if not callable(clone):
                raise TypeError("stateful data provider must implement clone_for_restore()")
            candidate_data = clone()
            if candidate_data is data_stateful or candidate_data is None:
                raise ValueError("clone_for_restore() must return an independent provider")
            if not callable(getattr(candidate_data, "state_dict", None)) or not callable(
                getattr(candidate_data, "load_state_dict", None)
            ):
                raise TypeError("candidate data provider must implement state_dict/load_state_dict")

        with tempfile.TemporaryDirectory(prefix="adgi-native-restore-") as directory:
            path = Path(directory) / "native-checkpoint.pt"
            path.write_bytes(head["payload"])

            if candidate_data is not None:
                validator = getattr(candidate_data, "validate_state_dict", None)
                if validator is not None and not callable(validator):
                    raise TypeError("candidate validate_state_dict must be callable")
                if load_options.get("require_data_source_preflight", False) and not callable(validator):
                    raise TypeError(
                        "strict candidate restore requires provider validate_state_dict(state)"
                    )
                caller_validator = load_options.pop("data_source_validator", None)
                if caller_validator is not None and not callable(caller_validator):
                    raise TypeError("data_source_validator must be callable")
                validators = [
                    callback for callback in (validator, caller_validator)
                    if callable(callback)
                ]
                if validators:
                    def validate_candidate_data(state):
                        for callback in validators:
                            callback(state)
                    load_options["data_source_validator"] = validate_candidate_data
                current_data_state = _read_data_source_state(candidate_data)
                if current_data_state is not None:
                    load_options.setdefault(
                        "expected_data_source_identity",
                        {
                            key: current_data_state[key]
                            for key in ("schema", "source_fingerprint", "sampler_fingerprint")
                        },
                    )

            restored = load_native_checkpoint(
                path,
                candidate_model,
                optimizer=candidate_optimizer,
                replay_buffer=candidate_replay,
                map_location=map_location,
                **load_options,
            )
            saved_data_state = restored.get("data_source_state")
            if saved_data_state is not None:
                if candidate_data is None:
                    raise ValueError(
                        "checkpoint contains data-source state but no cloneable candidate provider was supplied"
                    )
                _restore_data_source_state(candidate_data, saved_data_state)

        return NativeCheckpointCandidate(
            model=candidate_model,
            optimizer=candidate_optimizer,
            replay_buffer=candidate_replay,
            data_stateful=candidate_data,
            training_state=restored["training_state"],
            tokenizer_metadata=restored["tokenizer_metadata"],
            runtime_state=restored.get("runtime_state"),
            store_head={key: value for key, value in head.items() if key != "payload"},
            continual_learning_state=restored.get("continual_learning_state"),
        )
    finally:
        # Candidate validation must not advance the live process RNG stream.
        _restore_runtime_state(original_rng)


def activate_native_checkpoint_candidate_rng(candidate: NativeCheckpointCandidate) -> None:
    """Activate the saved RNG stream after the caller has swapped in candidate state."""
    if candidate.runtime_state is not None:
        _restore_runtime_state(candidate.runtime_state)


@dataclass(frozen=True)
class NativeTrainingStateSnapshot:
    """One indivisible set of references consumed by a native training worker."""

    model: Any
    optimizer: Any
    replay_buffer: Any
    data_stateful: Any
    training_state: Mapping[str, Any]
    tokenizer_metadata: Mapping[str, Any]
    store_head: Mapping[str, Any]
    continual_learning_state: Mapping[str, Any] | None = None


class NativeTrainingStateHandle:
    """Atomically publish a complete candidate training state at a safe boundary.

    Workers should use training_snapshot() for a complete step or other safe
    boundary unit. The context holds the same lock as activation, so activation
    waits for active readers to leave before changing the bundle and global RNG.
    If RNG activation fails, both the previous bundle and previous RNG are restored.
    """

    def __init__(self, initial: NativeTrainingStateSnapshot | None = None):
        self._lock = threading.RLock()
        self._active = initial

    def snapshot(self) -> NativeTrainingStateSnapshot:
        with self._lock:
            if self._active is None:
                raise RuntimeError("no native training state has been activated")
            return self._active

    @contextmanager
    def training_snapshot(self):
        """Hold activation off while a worker consumes one coherent state bundle."""
        with self._lock:
            if self._active is None:
                raise RuntimeError("no native training state has been activated")
            yield self._active

    def activate(self, candidate: NativeCheckpointCandidate) -> NativeTrainingStateSnapshot:
        if not isinstance(candidate, NativeCheckpointCandidate):
            raise TypeError("candidate must be a NativeCheckpointCandidate")
        if candidate.model is None:
            raise ValueError("candidate model is required")
        if not isinstance(candidate.training_state, Mapping):
            raise TypeError("candidate training_state must be a mapping")
        if not isinstance(candidate.tokenizer_metadata, Mapping):
            raise TypeError("candidate tokenizer_metadata must be a mapping")
        if not isinstance(candidate.store_head, Mapping):
            raise TypeError("candidate store_head must be a mapping")
        if candidate.continual_learning_state is not None and not isinstance(
            candidate.continual_learning_state, Mapping
        ):
            raise TypeError("candidate continual_learning_state must be a mapping or None")

        replacement = NativeTrainingStateSnapshot(
            model=candidate.model,
            optimizer=candidate.optimizer,
            replay_buffer=candidate.replay_buffer,
            data_stateful=candidate.data_stateful,
            training_state=candidate.training_state,
            tokenizer_metadata=candidate.tokenizer_metadata,
            store_head=candidate.store_head,
            continual_learning_state=candidate.continual_learning_state,
        )
        with self._lock:
            previous = self._active
            previous_rng = _capture_runtime_state() if candidate.runtime_state is not None else None
            self._active = replacement
            try:
                if candidate.runtime_state is not None:
                    _restore_runtime_state(candidate.runtime_state)
            except BaseException:
                self._active = previous
                if previous_rng is not None:
                    _restore_runtime_state(previous_rng)
                raise
            return replacement


def activate_native_checkpoint_candidate(
    handle: NativeTrainingStateHandle,
    candidate: NativeCheckpointCandidate,
) -> NativeTrainingStateSnapshot:
    """Atomically publish candidate references and activate their saved RNG state."""
    if not isinstance(handle, NativeTrainingStateHandle):
        raise TypeError("handle must be a NativeTrainingStateHandle")
    return handle.activate(candidate)
