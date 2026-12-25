"""Native Transformer checkpoint integration with the durable checkpoint store.

Restore is prepared on deep-copied candidate objects. The caller's live model,
optimizer, replay buffer, data provider and RNG stream are not activated here.
"""
from __future__ import annotations

import copy
import ctypes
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

from .checkpoint_store import CheckpointStore, StaleFence
try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None


from .native_training import (
    CHECKPOINT_SCHEMA,
    _capture_runtime_state,
    _read_data_source_state,
    _restore_data_source_state,
    train_native_transformer,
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
    """Hash logical checkpoint values using bounded temporary tensor buffers."""
    digest = hashlib.sha256()
    tensor_chunk_bytes = 1024 * 1024

    def update(item: Any) -> None:
        if torch is not None and isinstance(item, torch.Tensor):
            tensor = item.detach().to(device="cpu")
            if tensor.layout != torch.strided:
                raise TypeError("checkpoint state digest supports dense strided tensors only")
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()
            digest.update(b"T")
            update(str(tensor.dtype))
            update(tuple(tensor.shape))
            byte_count = tensor.numel() * tensor.element_size()
            digest.update(struct.pack(">Q", byte_count))
            # Hash directly from the CPU tensor's logical data pointer in bounded
            # chunks. For contiguous CPU tensors this avoids a full-size clone and
            # avoids materializing bytes(tensor.untyped_storage()) in memory.
            pointer = tensor.data_ptr()
            offset = 0
            while offset < byte_count:
                count = min(tensor_chunk_bytes, byte_count - offset)
                digest.update(ctypes.string_at(pointer + offset, count))
                offset += count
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
        try:
            if torch is None:
                raise RuntimeError("PyTorch is required to inspect native checkpoint state")
            # Memory-map tensor storages while computing the logical digest.
            # The immutable object store then streams this file directly; do not
            # materialize another full checkpoint-sized bytes object in RAM.
            checkpoint_payload = torch.load(
                path, map_location="cpu", weights_only=True, mmap=True
            )
            checkpoint_state_sha256 = _stable_checkpoint_state_digest(checkpoint_payload)
            retry_payload = dict(checkpoint_payload)
            # Runtime RNG is captured at save time and may advance while a caller
            # retries a lost response. The committed checkpoint keeps its exact RNG
            # state, but retry identity is the same model/optimizer/data/training state.
            retry_payload.pop("runtime_state", None)
            checkpoint_retry_sha256 = _stable_checkpoint_state_digest(retry_payload)
            del retry_payload
            del checkpoint_payload
        except Exception as exc:
            raise ValueError(
                f"unable to inspect serialized native checkpoint state: {exc}"
            ) from exc
        metadata = {
            "native_checkpoint_schema": CHECKPOINT_SCHEMA,
            "model_config": model.config.to_dict(),
            "tokenizer_metadata": dict(tokenizer_metadata or {}),
            "checkpoint_state_sha256": checkpoint_state_sha256,
            "checkpoint_retry_sha256": checkpoint_retry_sha256,
        }
        # Native checkpoint serialization is a container format; its byte-level
        # archive digest is not the logical state identity. A retry may therefore
        # produce different archive bytes for the same tensors and metadata.
        # Resolve an existing idempotency key against the stable logical-state
        # digest plus the original generation/parent preconditions before asking
        # the generic object store to hash a newly serialized archive.
        prior = store.get_commit(session_id, idempotency_key)
        if prior is not None:
            same_preconditions = (
                expected_generation == prior["generation"] - 1
                and expected_parent_digest == prior["parent_digest"]
            )
            prior_metadata = dict(prior["manifest"]["metadata"])
            current_metadata = dict(metadata)
            # The stored checkpoint's runtime RNG digest remains immutable, but
            # it is not part of a retry request's identity: retrying must not
            # replace the RNG snapshot already committed for this epoch.
            prior_metadata.pop("checkpoint_state_sha256", None)
            current_metadata.pop("checkpoint_state_sha256", None)
            if not same_preconditions or prior_metadata != current_metadata:
                from .checkpoint_store import IdempotencyConflict
                raise IdempotencyConflict(
                    "idempotency key was already committed with different native checkpoint state or preconditions"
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
            payload=path,
            metadata=metadata,
        )


class NativeCheckpointStoreWriter:
    """Commit completed trainer epochs through a fenced checkpoint-store lease."""

    def __init__(
        self,
        store: CheckpointStore,
        session_id: str,
        owner: str,
        *,
        lease_seconds: float = 3600,
    ):
        self.store = store
        self.session_id = session_id
        self.owner = owner
        self.lease_seconds = lease_seconds
        lease = store.acquire_lease(
            session_id, owner, lease_seconds=lease_seconds,
        )
        self.fencing_token = lease["fencing_token"]
        self.generation = lease["generation"]
        self.parent_digest = lease["head_digest"]
        self._closed = False
        self.last_commit = None
        # Preserve the exact epoch-boundary RNG snapshot across an idempotent
        # retry. Re-capturing RNG after a lost commit response would serialize a
        # different logical checkpoint under the same idempotency key.
        self._runtime_state_by_idempotency_key: dict[str, Mapping[str, Any]] = {}
        # Keep the original compare-and-swap preconditions for each epoch key.
        # After a successful commit, self.generation/self.parent_digest advance;
        # a retry of that same key must still be checked against its first attempt.
        self._preconditions_by_idempotency_key: dict[str, tuple[int, str | None]] = {}

    @property
    def head(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "generation": self.generation,
            "object_digest": self.parent_digest,
            "fencing_token": self.fencing_token,
        }

    def __call__(
        self,
        *,
        model: Any,
        optimizer: Any,
        training_state: Mapping[str, Any],
        tokenizer_metadata: Mapping[str, Any] | None = None,
        continual_learning_state: Mapping[str, Any] | None = None,
        replay_buffer_state: Mapping[str, Any] | None = None,
        data_source_state: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("checkpoint store writer is closed")
        completed_epochs = training_state.get("completed_epochs")
        global_step = training_state.get("global_step")
        if (
            isinstance(completed_epochs, bool)
            or not isinstance(completed_epochs, int)
            or completed_epochs <= 0
            or isinstance(global_step, bool)
            or not isinstance(global_step, int)
            or global_step < 0
        ):
            raise ValueError("store checkpoint callback requires valid completed_epochs/global_step")
        idempotency_key = (
            f"native-epoch:{completed_epochs}:global-step:{global_step}"
        )
        runtime_state = self._runtime_state_by_idempotency_key.get(idempotency_key)
        if runtime_state is None:
            runtime_state = _capture_runtime_state()
            self._runtime_state_by_idempotency_key[idempotency_key] = runtime_state
        original_preconditions = self._preconditions_by_idempotency_key.get(idempotency_key)
        if original_preconditions is None:
            original_preconditions = (self.generation, self.parent_digest)
            self._preconditions_by_idempotency_key[idempotency_key] = original_preconditions
        # A previous commit may have succeeded even if its response was lost.
        # Check the ledger before renewing: an expired lease must not prevent
        # acknowledging an identical already-committed epoch.
        prior = self.store.get_commit(self.session_id, idempotency_key)
        if prior is None:
            try:
                self.store.renew_lease(
                    self.session_id,
                    self.owner,
                    self.fencing_token,
                    lease_seconds=self.lease_seconds,
                )
            except StaleFence:
                # Close the race where the commit landed between the first
                # lookup and lease renewal. Only replay if the ledger confirms it.
                prior = self.store.get_commit(self.session_id, idempotency_key)
                if prior is None:
                    raise
        committed = save_native_checkpoint_to_store(
            self.store,
            self.session_id,
            self.owner,
            self.fencing_token,
            expected_generation=original_preconditions[0],
            expected_parent_digest=original_preconditions[1],
            idempotency_key=idempotency_key,
            model=model,
            optimizer=optimizer,
            training_state=training_state,
            tokenizer_metadata=tokenizer_metadata,
            runtime_state=runtime_state,
            continual_learning_state=continual_learning_state,
            replay_buffer_state=replay_buffer_state,
            data_source_state=data_source_state,
        )
        self.generation = committed["generation"]
        self.parent_digest = committed["object_digest"]
        self.last_commit = committed
        return committed

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.store.release_lease(
                self.session_id, self.owner, self.fencing_token,
            )
        except StaleFence:
            # An expired/replaced lease is already unusable; do not mask the
            # original training/commit error while unwinding the writer.
            pass
        finally:
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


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
    """Prepare an isolated restore using a verified, bounded-memory file copy.

    The optimizer is deep-copied together with its model so parameter references
    remain connected to the candidate model. A stateful data provider must expose
    clone_for_restore() returning an independent provider with state_dict(),
    load_state_dict() and, for strict preflight, validate_state_dict(state).
    The returned candidate is not active until the caller atomically switches its
    training references and restores its RNG state.
    """
    with tempfile.TemporaryDirectory(prefix="adgi-native-restore-") as directory:
        path = Path(directory) / "native-checkpoint.pt"
        head = store.copy_head_to_file(session_id, path)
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
                store_head=head,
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


def resume_native_training_from_store(
    store: CheckpointStore,
    session_id: str,
    model: Any,
    *,
    owner: str,
    data_stateful: Any,
    train_batch_factory: Any,
    config: Any,
    tokenizer_metadata: Mapping[str, Any],
    optimizer: Any = None,
    replay_buffer: Any = None,
    validation_batches: Any = None,
    device: Any = None,
    lease_seconds: float = 3600,
    **training_options: Any,
) -> dict[str, Any]:
    """Restore an immutable store checkpoint in isolation, activate it, and train.

    The caller's model/optimizer/provider remain untouched. Training runs on
    candidate copies and commits each completed epoch through a fenced writer.
    The supplied data provider must implement clone_for_restore() and the
    train_batch_factory must build batches from the provider passed to it.
    """
    if not callable(train_batch_factory):
        raise TypeError("train_batch_factory must be callable")
    if not isinstance(tokenizer_metadata, Mapping):
        raise TypeError("tokenizer_metadata must be a mapping")
    forbidden = {"resume_from", "checkpoint_callback", "require_rng_state",
                 "require_data_source_state", "require_data_source_preflight"}
    overlap = forbidden.intersection(training_options)
    if overlap:
        raise TypeError(f"training_options contains managed arguments: {sorted(overlap)}")

    from .native_training import _require_torch
    _require_torch()
    import torch

    if optimizer is None:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    restore_device = device if device is not None else next(model.parameters()).device
    ewc_strength = training_options.get("ewc_strength", 0.0)
    ewc_state = training_options.get("ewc_state")
    replay_count = training_options.get("replay_count", 0)
    replay_seed = training_options.get("replay_seed", 0)
    require_matching_profile = training_options.get(
        "require_matching_execution_profile", False
    )

    writer = NativeCheckpointStoreWriter(
        store, session_id, owner, lease_seconds=lease_seconds,
    )
    try:
        candidate = restore_native_checkpoint_candidate(
            store,
            session_id,
            model,
            optimizer=optimizer,
            replay_buffer=replay_buffer,
            data_stateful=data_stateful,
            map_location=restore_device,
            expected_tokenizer_metadata=tokenizer_metadata,
            expected_ewc_state=ewc_state if ewc_strength > 0 else None,
            require_ewc_state=ewc_strength > 0,
            expected_ewc_strength=ewc_strength,
            expected_cognitive_state_mode=config.cognitive_state_mode,
            allow_legacy_pooled_mode=(config.cognitive_state_mode == "pooled"),
            expected_replay_config={
                "samples_per_epoch": replay_count,
                "seed": replay_seed,
            },
            require_replay_state=replay_count > 0,
            require_matching_execution_profile=require_matching_profile,
            require_rng_state=True,
            require_data_source_state=True,
            require_data_source_preflight=True,
        )
        handle = NativeTrainingStateHandle()
        snapshot = activate_native_checkpoint_candidate(handle, candidate)

        with tempfile.TemporaryDirectory(prefix="adgi-store-resume-") as directory:
            bootstrap_path = Path(directory) / "candidate-bootstrap.pt"
            save_native_checkpoint(
                bootstrap_path,
                snapshot.model,
                optimizer=snapshot.optimizer,
                training_state=snapshot.training_state,
                tokenizer_metadata=snapshot.tokenizer_metadata,
                continual_learning_state=snapshot.continual_learning_state,
                replay_buffer_state=(
                    snapshot.replay_buffer.state_dict()
                    if snapshot.replay_buffer is not None else None
                ),
                data_source_state=_read_data_source_state(snapshot.data_stateful),
            )
            result = train_native_transformer(
                snapshot.model,
                None,
                train_batch_factory=train_batch_factory,
                config=config,
                validation_batches=validation_batches,
                optimizer=snapshot.optimizer,
                checkpoint_callback=writer,
                resume_from=bootstrap_path,
                tokenizer_metadata=snapshot.tokenizer_metadata,
                device=device,
                replay_buffer=snapshot.replay_buffer,
                data_stateful=snapshot.data_stateful,
                require_rng_state=True,
                require_data_source_state=True,
                require_data_source_preflight=True,
                **training_options,
            )
        result["data_stateful"] = snapshot.data_stateful
        result["checkpoint_store_head"] = writer.head
        return result
    finally:
        writer.close()
