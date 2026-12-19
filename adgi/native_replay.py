"""Governed, bounded replay memory for approved Native training examples."""
from __future__ import annotations
import hashlib, random, re
from collections import defaultdict, deque
from typing import Any, Mapping
try:
    import torch
except ImportError as exc:
    torch = None
    _TORCH_IMPORT_ERROR = exc

_SCHEMA = "adgi-approved-replay-buffer-v1"
_ALLOWED = {
    "input_ids", "attention_mask", "labels",
    "context_input_ids", "context_type_ids", "context_attention_mask",
    "cognitive_state_input_ids", "cognitive_state_type_ids",
    "cognitive_state_attention_mask", "cognitive_state_mode",
}
_REQUIRED = {"approval_id", "source_id", "source_dataset_sha256", "task_family", "source_split", "training_eligible"}

def _require_torch():
    if torch is None:
        raise RuntimeError("PyTorch is required for the Native replay buffer") from _TORCH_IMPORT_ERROR

def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value

def _provenance(value):
    if not isinstance(value, Mapping) or set(value) != _REQUIRED:
        raise ValueError(f"provenance must contain exactly: {sorted(_REQUIRED)}")
    result = dict(value)
    for key in ("approval_id", "source_id", "source_dataset_sha256", "task_family"):
        if not isinstance(result[key], str) or not result[key].strip():
            raise ValueError(f"provenance.{key} must be a non-empty string")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", result["source_dataset_sha256"]):
        raise ValueError("source_dataset_sha256 must be a 64-character SHA-256 hex digest")
    if result["source_split"] != "train":
        raise ValueError("replay accepts approved training-split examples only")
    if result["training_eligible"] is not True:
        raise ValueError("example is not explicitly approved for training")
    return result

def _clone_example(example):
    if not isinstance(example, Mapping) or "input_ids" not in example:
        raise TypeError("example must be a mapping containing input_ids")
    unknown = set(example) - _ALLOWED
    if unknown:
        raise ValueError(f"unsupported replay fields: {sorted(unknown)}")
    result = {}
    for key, value in example.items():
        if key == "cognitive_state_mode":
            if value not in ("pooled", "cross_attention"):
                raise ValueError("cognitive_state_mode must be 'pooled' or 'cross_attention'")
            result[key] = value
            continue
        expected_ndim = 2 if key.startswith("cognitive_state_") else 1
        if not isinstance(value, torch.Tensor) or value.ndim != expected_ndim or value.numel() == 0:
            raise ValueError(f"example field {key} must be a non-empty {expected_ndim}-dimensional tensor")
        if value.is_floating_point() and not torch.isfinite(value).all().item():
            raise ValueError(f"example field {key} contains non-finite values")
        result[key] = value.detach().to("cpu").clone()
    length = result["input_ids"].numel()
    for key in ("attention_mask", "labels"):
        if key in result and result[key].numel() != length:
            raise ValueError(f"example field {key} must match input_ids length")
    input_mask = result.get("attention_mask", torch.ones_like(result["input_ids"]))
    if int(input_mask.bool().sum().item()) <= 0:
        raise ValueError("replay example must contain at least one unmasked input token")
    if "labels" in result:
        valid_targets = result["labels"] != -100
        if not (valid_targets & input_mask.bool()).any().item():
            raise ValueError("replay example must contain at least one unmasked training target")
    integer_fields = (
        "input_ids", "labels", "context_input_ids", "context_type_ids",
        "cognitive_state_input_ids", "cognitive_state_type_ids",
    )
    for key in integer_fields:
        if key in result and (
            result[key].is_floating_point() or result[key].is_complex()
            or result[key].dtype == torch.bool
        ):
            raise ValueError(f"example field {key} must use an integer tensor dtype")
    mask_fields = ("attention_mask", "context_attention_mask", "cognitive_state_attention_mask")
    for key in mask_fields:
        if key in result:
            mask = result[key]
            if mask.is_floating_point() and not torch.isfinite(mask).all().item():
                raise ValueError(f"example field {key} contains non-finite mask values")
            if not torch.all((mask == 0) | (mask == 1)).item():
                raise ValueError(f"example field {key} must contain only zero/one values")
    if "context_type_ids" in result and "context_input_ids" not in result:
        raise ValueError("context_type_ids requires context_input_ids")
    if "context_attention_mask" in result and "context_input_ids" not in result:
        raise ValueError("context_attention_mask requires context_input_ids")
    if "context_input_ids" in result:
        context_length = result["context_input_ids"].numel()
        for key in ("context_type_ids", "context_attention_mask"):
            if key in result and result[key].numel() != context_length:
                raise ValueError(f"example field {key} must match context_input_ids length")
    cognitive_keys = {
        "cognitive_state_input_ids", "cognitive_state_type_ids",
        "cognitive_state_attention_mask",
    }
    present_cognitive = cognitive_keys.intersection(result)
    if present_cognitive and present_cognitive != cognitive_keys:
        raise ValueError("cognitive state replay records require all three tensors")
    if present_cognitive:
        shape = result["cognitive_state_input_ids"].shape
        if (
            result["cognitive_state_type_ids"].shape != shape
            or result["cognitive_state_attention_mask"].shape != shape
        ):
            raise ValueError("cognitive state replay tensors must have matching [records, tokens] shapes")
        if shape[0] > 32 or shape[1] > 128:
            raise ValueError("cognitive state replay records exceed the Native provider's 32x128 bound")
        if int(result["cognitive_state_attention_mask"].bool().sum().item()) > 2048:
            raise ValueError("cognitive state replay records exceed the 2048-token state budget")
    elif "cognitive_state_mode" in result:
        raise ValueError("cognitive_state_mode requires cognitive state token records")
    return result

def _fingerprint(example, provenance):
    digest = hashlib.sha256()
    for key in sorted(example):
        value = example[key]
        digest.update(key.encode())
        if isinstance(value, torch.Tensor):
            tensor = value.contiguous()
            digest.update(str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            # Viewing as bytes supports dtypes such as bfloat16 that NumPy cannot
            # represent directly, while preserving the exact tensor payload.
            digest.update(bytes(tensor.view(torch.uint8).untyped_storage()))
        else:
            digest.update(str(value).encode("utf-8"))
    for key in sorted(provenance):
        digest.update(key.encode())
        digest.update(str(provenance[key]).encode())
    return digest.hexdigest()

def _example_token_count(example):
    mask = example.get("attention_mask", torch.ones_like(example["input_ids"]))
    count = int(mask.bool().sum().item())
    if "context_input_ids" in example:
        context_mask = example.get(
            "context_attention_mask", torch.ones_like(example["context_input_ids"])
        )
        count += int(context_mask.bool().sum().item())
    if "cognitive_state_input_ids" in example:
        state_mask = example["cognitive_state_attention_mask"]
        count += int(state_mask.bool().sum().item())
    return count


class ApprovedReplayBuffer:
    """FIFO-bounded, provenance-aware rehearsal buffer with task-balanced sampling."""
    def __init__(self, *, max_examples=2048, max_tokens=1_000_000):
        _require_torch()
        self.max_examples = _positive_int(max_examples, "max_examples")
        self.max_tokens = _positive_int(max_tokens, "max_tokens")
        self._items = deque()
        self._fingerprints = set()
        self._token_count = 0

    def __len__(self):
        return len(self._items)

    @property
    def token_count(self):
        return self._token_count

    def add(self, example, *, provenance):
        _require_torch()
        clean = _clone_example(example)
        approved = _provenance(provenance)
        # Text, typed context and typed cognitive-state records all consume
        # the same bounded replay token budget.
        tokens = _example_token_count(clean)
        if tokens <= 0:
            raise ValueError("example must contain at least one unmasked input or context token")
        if tokens > self.max_tokens:
            return {"accepted": False, "reason": "example_exceeds_token_budget"}
        fingerprint = _fingerprint(clean, approved)
        if fingerprint in self._fingerprints:
            return {"accepted": False, "reason": "duplicate"}
        while self._items and (len(self._items) >= self.max_examples or self._token_count + tokens > self.max_tokens):
            evicted = self._items.popleft()
            self._fingerprints.remove(evicted["fingerprint"])
            self._token_count -= evicted["token_count"]
        self._items.append({"example": clean, "provenance": approved, "fingerprint": fingerprint, "token_count": tokens})
        self._fingerprints.add(fingerprint)
        self._token_count += tokens
        return {"accepted": True, "reason": "stored", "fingerprint": fingerprint}

    def add_batch(self, batch, *, provenance):
        _require_torch()
        if not isinstance(batch, Mapping) or "input_ids" not in batch:
            raise TypeError("batch must contain input_ids")
        unknown = set(batch) - _ALLOWED
        if unknown:
            raise ValueError(f"unsupported replay fields: {sorted(unknown)}")
        ids = batch["input_ids"]
        if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.shape[0] <= 0:
            raise ValueError("batch input_ids must be [batch, sequence]")
        size, length = ids.shape
        if not isinstance(provenance, list) or len(provenance) != size:
            raise ValueError("provenance must contain one approval record per example")
        for key, value in batch.items():
            if key == "cognitive_state_mode":
                if value not in ("pooled", "cross_attention"):
                    raise ValueError("cognitive_state_mode must be 'pooled' or 'cross_attention'")
                continue
            expected_ndim = 3 if key.startswith("cognitive_state_") else 2
            if not isinstance(value, torch.Tensor) or value.ndim != expected_ndim or value.shape[0] != size:
                raise ValueError(f"batch field {key} must have {expected_ndim} dimensions with matching batch size")
        for key in ("attention_mask", "labels"):
            if key in batch and batch[key].shape[1] != length:
                raise ValueError(f"batch field {key} must match input_ids sequence length")
        if "context_type_ids" in batch and "context_input_ids" not in batch:
            raise ValueError("context_type_ids requires context_input_ids")
        if "context_attention_mask" in batch and "context_input_ids" not in batch:
            raise ValueError("context_attention_mask requires context_input_ids")
        if "context_input_ids" in batch:
            context_length = batch["context_input_ids"].shape[1]
            for key in ("context_type_ids", "context_attention_mask"):
                if key in batch and batch[key].shape[1] != context_length:
                    raise ValueError(f"batch field {key} must match context_input_ids sequence length")
        cognitive_keys = {
            "cognitive_state_input_ids", "cognitive_state_type_ids",
            "cognitive_state_attention_mask",
        }
        present_cognitive = cognitive_keys.intersection(batch)
        if present_cognitive and present_cognitive != cognitive_keys:
            raise ValueError("cognitive state replay records require all three tensors")
        if present_cognitive:
            state_shape = batch["cognitive_state_input_ids"].shape
            if (
                batch["cognitive_state_type_ids"].shape != state_shape
                or batch["cognitive_state_attention_mask"].shape != state_shape
            ):
                raise ValueError("cognitive state replay tensors must have matching [batch, records, tokens] shapes")
        elif "cognitive_state_mode" in batch:
            raise ValueError("cognitive_state_mode requires cognitive state token records")
        # Validate every row before mutating live state: a bad later row must
        # not leave a valid prefix of the batch partially admitted.
        rows = []
        for index in range(size):
            example = {
                key: value[index] if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            clean = _clone_example(example)
            approved = _provenance(provenance[index])
            token_count = _example_token_count(clean)
            if token_count <= 0:
                raise ValueError("example must contain at least one unmasked input, context or cognitive-state token")
            rows.append((clean, approved))
        # The complete incoming batch must fit as a unit. FIFO eviction may
        # remove older buffer entries, but must never evict an earlier row from
        # the same batch while still reporting that row as admitted.
        if len(rows) > self.max_examples:
            return [
                {"accepted": False, "reason": "batch_rejected",
                 "detail": "batch_exceeds_example_capacity"}
                for _ in rows
            ]
        fingerprints = [_fingerprint(example, approved) for example, approved in rows]
        if len(set(fingerprints)) != len(fingerprints):
            return [
                {"accepted": False, "reason": "batch_rejected",
                 "detail": "duplicate_within_batch"}
                for _ in rows
            ]
        if set(fingerprints).intersection(self._fingerprints):
            return [
                {"accepted": False, "reason": "batch_rejected",
                 "detail": "duplicate"}
                for _ in rows
            ]
        row_token_counts = [_example_token_count(example) for example, _ in rows]
        if any(count > self.max_tokens for count in row_token_counts):
            detail = "example_exceeds_token_budget"
        elif sum(row_token_counts) > self.max_tokens:
            detail = "batch_exceeds_token_capacity"
        else:
            detail = None
        if detail is not None:
            return [
                {"accepted": False, "reason": "batch_rejected", "detail": detail}
                for _ in rows
            ]
        # Apply the complete batch to an isolated candidate state. FIFO
        # eviction is limited to pre-existing entries, then committed once.
        candidate = ApprovedReplayBuffer(
            max_examples=self.max_examples,
            max_tokens=self.max_tokens,
        )
        candidate._items = deque(self._items)
        candidate._fingerprints = set(self._fingerprints)
        candidate._token_count = self._token_count
        results = [
            candidate.add(example, provenance=approved)
            for example, approved in rows
        ]
        rejected = next((result for result in results if not result["accepted"]), None)
        if rejected is not None:
            return [
                {"accepted": False, "reason": "batch_rejected",
                 "detail": rejected["reason"]}
                for _ in results
            ]
        self._items = candidate._items
        self._fingerprints = candidate._fingerprints
        self._token_count = candidate._token_count
        return results

    def sample(self, count, *, seed=0):
        _require_torch()
        _positive_int(count, "count")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        groups = defaultdict(list)
        for item in self._items:
            groups[item["provenance"]["task_family"]].append(item)
        rng = random.Random(seed)
        for values in groups.values():
            rng.shuffle(values)
        # Randomize the family round-robin start/order as well as examples.
        # A fixed lexical order starves later families whenever count < family_count.
        names = sorted(groups)
        rng.shuffle(names)
        result = []
        while len(result) < min(count, len(self._items)):
            progressed = False
            for name in names:
                if groups[name] and len(result) < count:
                    item = groups[name].pop()
                    result.append({
                        "example": {
                            k: v.clone() if isinstance(v, torch.Tensor) else v
                            for k, v in item["example"].items()
                        },
                        "provenance": dict(item["provenance"]),
                    })
                    progressed = True
            if not progressed:
                break
        return result

    def state_dict(self):
        return {"schema": _SCHEMA, "max_examples": self.max_examples, "max_tokens": self.max_tokens,
                "items": [{
                    "example": {
                        k: v.clone() if isinstance(v, torch.Tensor) else v
                        for k, v in item["example"].items()
                    },
                    "provenance": dict(item["provenance"]),
                } for item in self._items]}

    def load_state_dict(self, state):
        _require_torch()
        expected_keys = {"schema", "max_examples", "max_tokens", "items"}
        if not isinstance(state, Mapping) or set(state) != expected_keys or state.get("schema") != _SCHEMA:
            raise ValueError("unsupported replay buffer state schema")
        if (
            isinstance(state.get("max_examples"), bool)
            or not isinstance(state.get("max_examples"), int)
            or isinstance(state.get("max_tokens"), bool)
            or not isinstance(state.get("max_tokens"), int)
            or state.get("max_examples") != self.max_examples
            or state.get("max_tokens") != self.max_tokens
        ):
            raise ValueError("replay buffer capacity does not match saved state")
        items = state.get("items")
        if not isinstance(items, list):
            raise ValueError("replay buffer items must be a list")
        if len(items) > self.max_examples:
            raise ValueError("saved replay state exceeds example capacity")
        prepared = []
        fingerprints = set()
        total_tokens = 0
        for item in items:
            if not isinstance(item, Mapping) or set(item) != {"example", "provenance"}:
                raise ValueError("invalid replay buffer record")
            clean = _clone_example(item["example"])
            approved = _provenance(item["provenance"])
            token_count = _example_token_count(clean)
            if token_count <= 0 or token_count > self.max_tokens:
                raise ValueError("saved replay record exceeds token budget")
            fingerprint = _fingerprint(clean, approved)
            if fingerprint in fingerprints:
                raise ValueError("saved replay state contains duplicate records")
            fingerprints.add(fingerprint)
            total_tokens += token_count
            prepared.append({
                "example": clean,
                "provenance": approved,
                "fingerprint": fingerprint,
                "token_count": token_count,
            })
        if total_tokens > self.max_tokens:
            raise ValueError("saved replay state exceeds total token capacity")
        # Commit only after every record and aggregate capacity has passed.
        self._items = deque(prepared)
        self._fingerprints = fingerprints
        self._token_count = total_tokens