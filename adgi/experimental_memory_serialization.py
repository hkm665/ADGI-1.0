"""Exact-byte int8 serialization for experimental ADGI context memory.

Research-only utility. It quantizes each memory slot independently with one
float32 scale and serializes a versioned header, scales, and int8 payload.
Reported size is the exact byte length of the returned blob.
"""
from __future__ import annotations

import math
import struct

try:
    import torch
except ImportError as exc:  # pragma: no cover
    torch = None
    _TORCH_IMPORT_ERROR = exc

_MAGIC = b"ADGM"
_VERSION = 1
_HEADER = struct.Struct("<4sBIII")


def _require_torch():
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for memory quantization") from _TORCH_IMPORT_ERROR


def quantize_memory_states(memory_states):
    """Return per-slot symmetric int8 values and float32 scales."""
    _require_torch()
    if not isinstance(memory_states, torch.Tensor) or memory_states.ndim != 3:
        raise TypeError("memory_states must be a [batch, slots, d_model] tensor")
    if any(size <= 0 for size in memory_states.shape):
        raise ValueError("memory_states dimensions must be non-empty")
    if not memory_states.is_floating_point():
        raise TypeError("memory_states must use a floating-point dtype")
    if not bool(torch.isfinite(memory_states).all().item()):
        raise ValueError("memory_states must contain only finite values")
    values = memory_states.detach().to(dtype=torch.float32)
    max_abs = values.abs().amax(dim=-1, keepdim=True)
    scales = torch.where(max_abs > 0, max_abs / 127.0, torch.ones_like(max_abs))
    quantized = torch.round(values / scales).clamp(-127, 127).to(torch.int8)
    return quantized, scales


def dequantize_memory_states(quantized, scales, *, dtype=None):
    """Reconstruct approximate memory states from int8 values and scales."""
    _require_torch()
    if not isinstance(quantized, torch.Tensor) or quantized.ndim != 3 or quantized.dtype != torch.int8:
        raise TypeError("quantized must be an int8 [batch, slots, d_model] tensor")
    if not isinstance(scales, torch.Tensor) or scales.shape != (*quantized.shape[:2], 1):
        raise ValueError("scales must have shape [batch, slots, 1]")
    if not scales.is_floating_point() or scales.device != quantized.device:
        raise TypeError("scales must be floating point and share the quantized tensor device")
    if not bool(torch.isfinite(scales).all().item()) or not bool((scales > 0).all().item()):
        raise ValueError("scales must be finite and positive")
    result = quantized.to(torch.float32) * scales.to(torch.float32)
    return result.to(dtype=dtype) if dtype is not None else result


def serialize_quantized_memory(quantized, scales):
    """Serialize quantized memory; len(blob) is the exact physical payload size."""
    _require_torch()
    if not isinstance(quantized, torch.Tensor) or quantized.ndim != 3 or quantized.dtype != torch.int8:
        raise TypeError("quantized must be an int8 [batch, slots, d_model] tensor")
    batch, slots, width = map(int, quantized.shape)
    if min(batch, slots, width) <= 0:
        raise ValueError("quantized dimensions must be non-empty")
    if not isinstance(scales, torch.Tensor) or tuple(scales.shape) != (batch, slots, 1):
        raise ValueError("scales must have shape [batch, slots, 1]")
    if not scales.is_floating_point() or scales.device != quantized.device:
        raise TypeError("scales must be floating point and share the quantized tensor device")
    scale_values = scales.detach().to(device="cpu", dtype=torch.float32).contiguous().view(-1).tolist()
    if not all(math.isfinite(x) and x > 0 for x in scale_values):
        raise ValueError("scales must be finite and positive")
    header = _HEADER.pack(_MAGIC, _VERSION, batch, slots, width)
    scale_blob = struct.pack(f"<{len(scale_values)}f", *scale_values)
    payload = bytes(quantized.detach().to(device="cpu").contiguous().view(torch.uint8).reshape(-1).tolist())
    return header + scale_blob + payload


def deserialize_quantized_memory(blob, *, device=None, dtype=None):
    """Decode a versioned memory blob and return (dequantized, quantized, scales)."""
    _require_torch()
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError("blob must be bytes-like")
    blob = bytes(blob)
    if len(blob) < _HEADER.size:
        raise ValueError("memory blob is shorter than its header")
    magic, version, batch, slots, width = _HEADER.unpack_from(blob)
    if magic != _MAGIC or version != _VERSION:
        raise ValueError("unsupported memory blob magic or version")
    if min(batch, slots, width) <= 0:
        raise ValueError("memory blob dimensions must be non-empty")
    scale_count = batch * slots
    expected = _HEADER.size + scale_count * 4 + batch * slots * width
    if len(blob) != expected:
        raise ValueError(f"memory blob length mismatch: expected {expected}, got {len(blob)}")
    scale_values = struct.unpack_from(f"<{scale_count}f", blob, _HEADER.size)
    target_device = torch.device(device) if device is not None else torch.device("cpu")
    scales = torch.tensor(scale_values, dtype=torch.float32, device=target_device).reshape(batch, slots, 1)
    payload_start = _HEADER.size + scale_count * 4
    raw = torch.tensor(list(blob[payload_start:]), dtype=torch.uint8, device=target_device)
    quantized = raw.view(torch.int8).reshape(batch, slots, width)
    if not bool(torch.isfinite(scales).all().item()) or not bool((scales > 0).all().item()):
        raise ValueError("serialized scales must be finite and positive")
    reconstructed = dequantize_memory_states(quantized, scales, dtype=dtype)
    return reconstructed, quantized, scales


def fake_quantize_memory_states(memory_states):
    """Use dequantized int8 values in forward while passing gradients straight through.

    This simulates recurrent int8 storage during training. It is not a
    substitute for serializing and decoding the final deployment payload.
    """
    quantized, scales = quantize_memory_states(memory_states)
    reconstructed = dequantize_memory_states(
        quantized, scales, dtype=memory_states.dtype
    )
    straight_through = memory_states + (reconstructed - memory_states).detach()
    return straight_through, quantized, scales
