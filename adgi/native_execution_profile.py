"""Stable execution-profile provenance for ADGI native training checkpoints."""
from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path
from typing import Any, Mapping

try:
    import torch
except ImportError:
    torch = None


_PROFILE_SCHEMA = "adgi-execution-profile-v1"
_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "MKL_CBWR",
    "OPENBLAS_NUM_THREADS",
    "OPENBLAS_CORETYPE",
    "CUDA_VISIBLE_DEVICES",
    "CUBLAS_WORKSPACE_CONFIG",
)


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_execution_profile(device: Any = None) -> dict[str, Any]:
    """Capture stable numerical-runtime identity; deliberately excludes hostnames and timestamps."""
    if torch is None:
        raise RuntimeError("PyTorch is required to capture an ADGI execution profile")
    device_obj = torch.device(device) if device is not None else torch.device("cpu")
    cuda_name = None
    if device_obj.type == "cuda" and torch.cuda.is_available():
        try:
            cuda_name = torch.cuda.get_device_name(device_obj)
        except Exception:
            cuda_name = "unavailable"
    mkl_available = bool(torch.backends.mkl.is_available()) if hasattr(torch.backends, "mkl") else False
    mkl_enabled = None
    if hasattr(torch.backends, "mkl") and hasattr(torch.backends.mkl, "is_enabled"):
        try:
            mkl_enabled = bool(torch.backends.mkl.is_enabled())
        except Exception:
            mkl_enabled = None
    profile = {
        "schema": _PROFILE_SCHEMA,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_build_config_sha256": hashlib.sha256(torch.__config__.show().encode("utf-8")).hexdigest(),
        "platform_system": platform.system(),
        "platform_release": platform.release(),
        "platform_machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "cpu_capability": (
            torch.backends.cpu.get_cpu_capability()
            if hasattr(torch.backends, "cpu") and hasattr(torch.backends.cpu, "get_cpu_capability")
            else "unavailable"
        ),
        "device_type": device_obj.type,
        "cuda_version": torch.version.cuda,
        "cuda_device_name": cuda_name,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
        "mkl_backend_available": mkl_available,
        "mkl_backend_enabled": mkl_enabled,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic) if hasattr(torch.backends, "cudnn") else None,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark) if hasattr(torch.backends, "cudnn") else None,
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32) if hasattr(torch.backends, "cuda") else None,
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32) if hasattr(torch.backends, "cudnn") else None,
        "float32_matmul_precision": torch.get_float32_matmul_precision() if hasattr(torch, "get_float32_matmul_precision") else "unavailable",
        "runtime_environment": {key: os.environ.get(key) for key in _ENV_KEYS},
    }
    profile["profile_sha256"] = _canonical_sha256(profile)
    return profile


def compare_execution_profiles(saved: Any, current: Mapping[str, Any]) -> dict[str, Any]:
    """Compare profile identity and report exact differing fields; never silently equate legacy."""
    if saved is None:
        return {
            "status": "unknown_legacy_checkpoint",
            "saved_profile_sha256": None,
            "current_profile_sha256": current.get("profile_sha256"),
            "differing_fields": [],
        }
    if not isinstance(saved, Mapping) or saved.get("schema") != _PROFILE_SCHEMA:
        raise ValueError("checkpoint execution_profile schema is invalid")
    saved_body = {key: value for key, value in saved.items() if key != "profile_sha256"}
    declared = saved.get("profile_sha256")
    if not isinstance(declared, str) or declared != _canonical_sha256(saved_body):
        raise ValueError("checkpoint execution_profile fingerprint is invalid")
    current_body = {key: value for key, value in current.items() if key != "profile_sha256"}
    keys = sorted(set(saved_body) | set(current_body))
    differing = [key for key in keys if saved_body.get(key) != current_body.get(key)]
    return {
        "status": "match" if not differing else "mismatch",
        "saved_profile_sha256": declared,
        "current_profile_sha256": current.get("profile_sha256"),
        "differing_fields": differing,
    }
