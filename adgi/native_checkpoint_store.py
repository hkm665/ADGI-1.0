"""Alpha.89 native Transformer integration with the durable checkpoint store.

The adapter preserves alpha.89's deterministic epoch sampler, frozen base
fingerprints and MRKE parent-checkpoint identity. Candidate restoration never
mutates caller-owned model/optimizer/loader objects or the live RNG stream.
"""
from __future__ import annotations

import copy
import ctypes
import hashlib
import struct
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping as MappingABC
from typing import Any, Mapping

from .checkpoint_store import CheckpointStore, IdempotencyConflict, StaleFence

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None

from .native_training import (
    CHECKPOINT_SCHEMA,
    _capture_runtime_state,
    _capture_sampler_checkpoint_state,
    _restore_runtime_state,
    load_native_checkpoint,
    save_native_checkpoint,
    train_native_transformer,
)


@dataclass
class NativeCheckpointCandidate:
    model: Any
    optimizer: Any
    replay_buffer: Any
    train_batches: Any
    training_state: Mapping[str, Any]
    tokenizer_metadata: Mapping[str, Any]
    base_fingerprint_manifest: Mapping[str, Any] | None
    runtime_state: Mapping[str, Any] | None
    store_head: Mapping[str, Any]
    checkpoint_payload: bytes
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
    base_fingerprint_manifest: Mapping[str, Any] | None = None,
    continual_learning_state: Mapping[str, Any] | None = None,
    replay_buffer_state: Mapping[str, Any] | None = None,
    runtime_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize and commit one complete alpha.89 checkpoint snapshot."""
    with tempfile.TemporaryDirectory(prefix="adgi-native-checkpoint-") as directory:
        path = Path(directory) / "native-checkpoint.pt"
        save_native_checkpoint(
            path,
            model,
            optimizer=optimizer,
            training_state=training_state,
            tokenizer_metadata=tokenizer_metadata,
            base_fingerprint_manifest=base_fingerprint_manifest,
            continual_learning_state=continual_learning_state,
            replay_buffer_state=replay_buffer_state,
            runtime_state=runtime_state,
        )
        try:
            if torch is None:
                raise RuntimeError("PyTorch is required to inspect native checkpoint state")
            checkpoint_payload = torch.load(
                path, map_location="cpu", weights_only=True, mmap=True
            )
            checkpoint_state_sha256 = _stable_checkpoint_state_digest(checkpoint_payload)
            del checkpoint_payload
        except Exception as exc:
            raise ValueError(
                f"unable to inspect serialized native checkpoint state: {exc}"
            ) from exc
        payload = path.read_bytes()

    training = dict(training_state or {})
    metadata = {
        "native_checkpoint_schema": CHECKPOINT_SCHEMA,
        "model_config": model.config.to_dict(),
        "tokenizer_metadata": dict(tokenizer_metadata or {}),
        "base_fingerprint_manifest": (
            dict(base_fingerprint_manifest) if base_fingerprint_manifest is not None else None
        ),
        "multi_round": training.get("multi_round"),
        "checkpoint_state_sha256": checkpoint_state_sha256,
    }
    prior = store.get_commit(session_id, idempotency_key)
    if prior is not None:
        if prior["manifest"]["metadata"] != metadata:
            raise IdempotencyConflict(
                "idempotency key was already committed with different native checkpoint state"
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


class NativeCheckpointStoreWriter:
    """Fenced epoch writer with a heartbeat for long alpha.89 training epochs."""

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
        lease = store.acquire_lease(session_id, owner, lease_seconds=lease_seconds)
        self.fencing_token = lease["fencing_token"]
        self.generation = lease["generation"]
        self.parent_digest = lease["head_digest"]
        self._closed = False
        self._lease_error: Exception | None = None
        self._heartbeat_stop = threading.Event()
        self._heartbeat_interval = max(0.001, float(lease_seconds) / 3.0)
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name=f"adgi-checkpoint-lease-{session_id}",
            daemon=True,
        )
        self._heartbeat_thread.start()
        self.last_commit = None

    def _heartbeat_loop(self) -> None:
        while not self._heartbeat_stop.wait(self._heartbeat_interval):
            try:
                self.store.renew_lease(
                    self.session_id,
                    self.owner,
                    self.fencing_token,
                    lease_seconds=self.lease_seconds,
                )
            except Exception as exc:
                self._lease_error = exc
                self._heartbeat_stop.set()
                return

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
        base_fingerprint_manifest: Mapping[str, Any] | None = None,
        continual_learning_state: Mapping[str, Any] | None = None,
        replay_buffer_state: Mapping[str, Any] | None = None,
        runtime_state: Mapping[str, Any] | None = None,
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
        multi_round = training_state.get("multi_round")
        round_id = (
            multi_round.get("round_id", "single")
            if isinstance(multi_round, Mapping) else "single"
        )
        idempotency_key = (
            f"native-round:{round_id}:epoch:{completed_epochs}:global-step:{global_step}"
        )
        prior = self.store.get_commit(self.session_id, idempotency_key)
        if prior is None:
            if self._lease_error is not None:
                raise StaleFence("checkpoint writer lease heartbeat failed") from self._lease_error
            try:
                self.store.renew_lease(
                    self.session_id, self.owner, self.fencing_token,
                    lease_seconds=self.lease_seconds,
                )
            except StaleFence:
                prior = self.store.get_commit(self.session_id, idempotency_key)
                if prior is None:
                    raise
        committed = save_native_checkpoint_to_store(
            self.store,
            self.session_id,
            self.owner,
            self.fencing_token,
            expected_generation=self.generation,
            expected_parent_digest=self.parent_digest,
            idempotency_key=idempotency_key,
            model=model,
            optimizer=optimizer,
            training_state=training_state,
            tokenizer_metadata=tokenizer_metadata,
            base_fingerprint_manifest=base_fingerprint_manifest,
            continual_learning_state=continual_learning_state,
            replay_buffer_state=replay_buffer_state,
            runtime_state=runtime_state,
        )
        self.generation = committed["generation"]
        self.parent_digest = committed["object_digest"]
        self.last_commit = committed
        return committed

    def close(self) -> None:
        if self._closed:
            return
        self._heartbeat_stop.set()
        if threading.current_thread() is not self._heartbeat_thread:
            self._heartbeat_thread.join()
        try:
            self.store.release_lease(
                self.session_id, self.owner, self.fencing_token,
            )
        except StaleFence:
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
    train_batches_factory: Any,
    optimizer: Any = None,
    replay_buffer: Any = None,
    map_location: Any = "cpu",
    expected_tokenizer_metadata: Mapping[str, Any] | None = None,
    expected_base_fingerprint_manifest: Mapping[str, Any] | None = None,
    expected_multi_round_metadata: Mapping[str, Any] | None = None,
    allow_multi_round_transition: bool = False,
    **load_options: Any,
) -> NativeCheckpointCandidate:
    """Restore a store object into isolated model/optimizer/replay/sampler candidates."""
    if not callable(train_batches_factory):
        raise TypeError("train_batches_factory must be callable")
    head = store.get_head(session_id)
    if head is None:
        raise ValueError(f"checkpoint session {session_id!r} has no committed head")
    candidate_model, candidate_optimizer, candidate_replay = copy.deepcopy(
        (model, optimizer, replay_buffer)
    )
    candidate_train_batches = train_batches_factory()
    if candidate_train_batches is None:
        raise ValueError("train_batches_factory returned no DataLoader")
    sampler = getattr(candidate_train_batches, "sampler", None)
    sampler_state_dict = getattr(sampler, "state_dict", None)
    sampler_load_state_dict = getattr(sampler, "load_state_dict", None)
    if not callable(sampler_state_dict) or not callable(sampler_load_state_dict):
        raise TypeError("candidate DataLoader must expose deterministic sampler state_dict/load_state_dict")
    sampler_state = _capture_sampler_checkpoint_state(candidate_train_batches)
    expected_sampler_config = {
        key: value for key, value in sampler_state.items()
        if key != "epoch"
    }
    with tempfile.TemporaryDirectory(prefix="adgi-native-restore-") as directory:
        path = Path(directory) / "native-checkpoint.pt"
        path.write_bytes(head["payload"])
        restored = load_native_checkpoint(
            path,
            candidate_model,
            optimizer=candidate_optimizer,
            replay_buffer=candidate_replay,
            map_location=map_location,
            expected_sampler_config=expected_sampler_config,
            expected_multi_round_metadata=expected_multi_round_metadata,
            allow_multi_round_transition=allow_multi_round_transition,
            expected_base_fingerprint_manifest=expected_base_fingerprint_manifest,
            require_rng_state=True,
            restore_rng_state=False,
            **load_options,
        )
        saved_sampler_state = restored["training_state"].get("sampler")
        if not isinstance(saved_sampler_state, Mapping):
            raise ValueError("checkpoint is missing deterministic sampler state")
        sampler_load_state_dict(dict(saved_sampler_state))
        if expected_tokenizer_metadata is not None and dict(
            restored["tokenizer_metadata"]
        ) != dict(expected_tokenizer_metadata):
            raise ValueError("checkpoint tokenizer metadata does not match the requested corpus")

    return NativeCheckpointCandidate(
        model=candidate_model,
        optimizer=candidate_optimizer,
        replay_buffer=candidate_replay,
        train_batches=candidate_train_batches,
        training_state=restored["training_state"],
        tokenizer_metadata=restored["tokenizer_metadata"],
        base_fingerprint_manifest=restored.get("base_fingerprint_manifest"),
        runtime_state=restored.get("runtime_state"),
        store_head={key: value for key, value in head.items() if key != "payload"},
        checkpoint_payload=head["payload"],
        continual_learning_state=restored.get("continual_learning_state"),
    )


@dataclass(frozen=True)
class NativeTrainingStateSnapshot:
    model: Any
    optimizer: Any
    replay_buffer: Any
    train_batches: Any
    training_state: Mapping[str, Any]
    tokenizer_metadata: Mapping[str, Any]
    base_fingerprint_manifest: Mapping[str, Any] | None
    store_head: Mapping[str, Any]
    continual_learning_state: Mapping[str, Any] | None = None


class NativeTrainingStateHandle:
    """Publish a complete model/optimizer/replay/sampler state at a safe boundary."""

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
        with self._lock:
            if self._active is None:
                raise RuntimeError("no native training state has been activated")
            yield self._active

    def activate(self, candidate: NativeCheckpointCandidate) -> NativeTrainingStateSnapshot:
        if not isinstance(candidate, NativeCheckpointCandidate):
            raise TypeError("candidate must be a NativeCheckpointCandidate")
        replacement = NativeTrainingStateSnapshot(
            model=candidate.model,
            optimizer=candidate.optimizer,
            replay_buffer=candidate.replay_buffer,
            train_batches=candidate.train_batches,
            training_state=candidate.training_state,
            tokenizer_metadata=candidate.tokenizer_metadata,
            base_fingerprint_manifest=candidate.base_fingerprint_manifest,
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
    if not isinstance(handle, NativeTrainingStateHandle):
        raise TypeError("handle must be a NativeTrainingStateHandle")
    return handle.activate(candidate)


def resume_native_training_from_store(
    store: CheckpointStore,
    session_id: str,
    model: Any,
    *,
    owner: str,
    train_batches_factory: Any,
    config: Any,
    tokenizer_metadata: Mapping[str, Any],
    base_fingerprint_manifest: Mapping[str, Any],
    validation_batches: Any = None,
    optimizer: Any = None,
    replay_buffer: Any = None,
    device: Any = None,
    lease_seconds: float = 3600,
    multi_round_metadata: Mapping[str, Any] | None = None,
    allow_multi_round_transition: bool = False,
    **training_options: Any,
) -> dict[str, Any]:
    """Resume a store checkpoint on isolated candidates, preserving MRKE file identity."""
    if not callable(train_batches_factory):
        raise TypeError("train_batches_factory must be callable")
    forbidden = {
        "resume_from", "checkpoint_callback", "require_rng_state",
        "train_batches", "optimizer", "replay_buffer", "multi_round_metadata",
        "allow_multi_round_transition", "base_fingerprint_manifest",
    }
    overlap = forbidden.intersection(training_options)
    if overlap:
        raise TypeError(f"training_options contains managed arguments: {sorted(overlap)}")
    if not isinstance(tokenizer_metadata, Mapping):
        raise TypeError("tokenizer_metadata must be a mapping")
    if not isinstance(base_fingerprint_manifest, Mapping):
        raise TypeError("base_fingerprint_manifest must be a mapping")

    import torch

    if optimizer is None:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
        )
    ewc_strength = training_options.get("ewc_strength", 0.0)
    ewc_state = training_options.get("ewc_state")
    replay_count = training_options.get("replay_count", 0)
    replay_seed = training_options.get("replay_seed", 0)

    writer = NativeCheckpointStoreWriter(
        store, session_id, owner, lease_seconds=lease_seconds,
    )
    try:
        candidate = restore_native_checkpoint_candidate(
            store,
            session_id,
            model,
            train_batches_factory=train_batches_factory,
            optimizer=optimizer,
            replay_buffer=replay_buffer,
            map_location=device if device is not None else next(model.parameters()).device,
            expected_tokenizer_metadata=tokenizer_metadata,
            expected_base_fingerprint_manifest=base_fingerprint_manifest,
            expected_multi_round_metadata=multi_round_metadata,
            allow_multi_round_transition=allow_multi_round_transition,
            expected_ewc_state=ewc_state if ewc_strength > 0 else None,
            require_ewc_state=ewc_strength > 0,
            expected_ewc_strength=ewc_strength,
            expected_cognitive_state_mode=config.cognitive_state_mode,
            allow_legacy_pooled_mode=(config.cognitive_state_mode == "pooled"),
            expected_replay_config={
                "samples_per_epoch": replay_count,
                "seed": replay_seed,
            },
            replay_buffer=replay_buffer,
            require_replay_state=replay_count > 0,
        )
        handle = NativeTrainingStateHandle()
        snapshot = activate_native_checkpoint_candidate(handle, candidate)
        with tempfile.TemporaryDirectory(prefix="adgi-store-resume-") as directory:
            # Write the exact immutable object bytes, not a reserialized copy.
            # The original SHA-256 is MRKE's parent-checkpoint identity.
            bootstrap_path = Path(directory) / "stored-parent-checkpoint.pt"
            bootstrap_path.write_bytes(candidate.checkpoint_payload)
            result = train_native_transformer(
                snapshot.model,
                snapshot.train_batches,
                config=config,
                validation_batches=validation_batches,
                optimizer=snapshot.optimizer,
                checkpoint_callback=writer,
                resume_from=bootstrap_path,
                tokenizer_metadata=snapshot.tokenizer_metadata,
                base_fingerprint_manifest=snapshot.base_fingerprint_manifest,
                device=device,
                ewc_state=ewc_state,
                replay_buffer=snapshot.replay_buffer,
                multi_round_metadata=multi_round_metadata,
                allow_multi_round_transition=allow_multi_round_transition,
                require_rng_state=True,
                **training_options,
            )
        result["train_batches"] = snapshot.train_batches
        result["checkpoint_store_head"] = writer.head
        return result
    finally:
        writer.close()
