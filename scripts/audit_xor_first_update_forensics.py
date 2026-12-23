"""Forensic trace of the first parent-training update across CI CPU hosts."""
from __future__ import annotations
import argparse, hashlib, json, os, platform
from pathlib import Path
import torch
from scripts import native_transformer_parent_update_ablation_multiseed as base

def tensor_numeric_summary(tensor):
    """Small deterministic numeric summary; hashes remain the exact-equality signal."""
    value = tensor.detach().cpu().contiguous().to(dtype=torch.float64)
    flat = value.reshape(-1)
    finite = flat[torch.isfinite(flat)]
    count = int(flat.numel())
    finite_count = int(finite.numel())
    if finite_count:
        minimum = float(finite.min().item())
        maximum = float(finite.max().item())
        mean = float(finite.mean().item())
        rms = float(torch.sqrt(torch.mean(finite * finite)).item())
        l2 = float(torch.linalg.vector_norm(finite).item())
    else:
        minimum = maximum = mean = rms = l2 = None
    return {
        "shape": list(value.shape),
        "dtype": str(tensor.dtype),
        "numel": count,
        "finite_count": finite_count,
        "nonfinite_count": count - finite_count,
        "min": minimum,
        "max": maximum,
        "mean": mean,
        "rms": rms,
        "l2": l2,
    }


def tensor_sample(tensor, sample_count=32):
    """Fixed evenly spaced exact-value samples for diagnosing gradient drift."""
    value = tensor.detach().cpu().contiguous().reshape(-1).to(dtype=torch.float64)
    count = int(value.numel())
    if count == 0:
        return {"numel": 0, "indices": [], "values_hex": []}
    if count <= sample_count:
        indices = list(range(count))
    else:
        indices = sorted({(i * (count - 1)) // (sample_count - 1) for i in range(sample_count)})
    return {"numel": count, "indices": indices,
            "values_hex": [float(value[index].item()).hex() for index in indices]}


def sha_tensor_tree(named_tensors):
    h = hashlib.sha256()
    for name, tensor in named_tensors:
        h.update(name.encode("utf-8") + b"\\0")
        value = tensor.detach().cpu().contiguous()
        h.update(str(value.dtype).encode() + b"\\0")
        h.update(json.dumps(list(value.shape), separators=(",", ":")).encode() + b"\\0")
        h.update(bytes(value.untyped_storage()))
    return h.hexdigest()

def optimizer_state_trace(optimizer, named_parameters):
    """Fingerprint per-parameter Adam moments after the update."""
    output = {}
    for name, parameter in named_parameters:
        state = optimizer.state.get(parameter, {})
        item = {}
        for key in ("step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = state.get(key)
            if isinstance(value, torch.Tensor):
                item[key] = {
                    "sha256": sha_tensor_tree([(f"{name}.{key}", value)]),
                    "numeric": tensor_numeric_summary(value),
                }
            elif value is not None:
                item[key] = {"value": str(value)}
        output[name] = item
    return output


def run_first_update(seed: int) -> dict:
    torch.manual_seed(seed)
    model, optimizer = base.make_model_and_optimizer()
    batch = base.make_batch(seed * 10_000 + 1, base.BATCH_SIZE)
    initial = {
        "model_sha256": base.state_tree_sha256(model.state_dict()),
        "optimizer_sha256": base.state_tree_sha256(optimizer.state_dict()),
        "rng_sha256": hashlib.sha256(bytes(torch.get_rng_state().tolist())).hexdigest(),
    }
    forward_tensors = {}
    forward_numeric_summaries = {}
    backward_tensors = {}
    backward_numeric_summaries = {}
    handles = []

    def capture_tensor(name):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(tensor, torch.Tensor):
                forward_tensors[name] = sha_tensor_tree([(name, tensor)])
                forward_numeric_summaries[name] = tensor_numeric_summary(tensor)
                if tensor.requires_grad:
                    def capture_backward(gradient):
                        backward_tensors[name] = sha_tensor_tree([(name, gradient)])
                        backward_numeric_summaries[name] = tensor_numeric_summary(gradient)
                        return gradient
                    tensor.register_hook(capture_backward)
        return hook

    handles.append(model.token_embedding.register_forward_hook(capture_tensor("embedding")))
    for index, layer in enumerate(model.layers):
        handles.append(layer.register_forward_hook(capture_tensor(f"layer_{index:03d}")))
    handles.append(model.final_norm.register_forward_hook(capture_tensor("final_norm")))
    handles.append(model.lm_head.register_forward_hook(capture_tensor("lm_head_logits")))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    try:
        result = model(**batch)
        loss = result["loss"]
        loss_value_hex = float(loss.detach().item()).hex()
        loss.backward()
    finally:
        for handle in handles:
            handle.remove()

    gradients = [(name, parameter.grad) for name, parameter in model.named_parameters()
                 if parameter.grad is not None]
    gradient_preclip_sha256 = sha_tensor_tree(gradients)
    gradient_parameter_sha256 = {
        name: sha_tensor_tree([(name, parameter.grad)])
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    gradient_parameter_numeric_summaries = {
        name: tensor_numeric_summary(parameter.grad)
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    gradient_parameter_samples = {
        name: tensor_sample(parameter.grad)
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    gradient_norm_hex = float(gradient_norm.item()).hex()
    gradient_postclip_sha256 = sha_tensor_tree(
        [(name, parameter.grad) for name, parameter in model.named_parameters()
         if parameter.grad is not None]
    )
    named_parameters = list(model.named_parameters())
    before = {name: parameter.detach().clone() for name, parameter in named_parameters}
    optimizer.step()
    parameter_update_by_name = {}
    squared = torch.zeros((), dtype=torch.float64)
    for name, parameter in named_parameters:
        previous = before[name]
        delta = parameter.detach() - previous
        squared += delta.detach().cpu().double().pow(2).sum()
        parameter_update_by_name[name] = {
            "before_sha256": sha_tensor_tree([(name, previous)]),
            "after_sha256": sha_tensor_tree([(name, parameter)]),
            "delta_sha256": sha_tensor_tree([(f"{name}.delta", delta)]),
            "delta_numeric": tensor_numeric_summary(delta),
            "delta_sample": tensor_sample(delta),
        }
    update_l2_hex = float(torch.sqrt(squared).item()).hex()
    optimizer_parameter_state = optimizer_state_trace(optimizer, named_parameters)
    return {
        "seed": seed,
        "batch_sha256": base.batch_summary(batch, 1)["batch_sha256"],
        "initial": initial,
        "first_update": {
            "loss_hex": loss_value_hex,
            "forward_tensor_sha256": forward_tensors,
            "forward_tensor_numeric_summaries": forward_numeric_summaries,
            "backward_tensor_sha256": backward_tensors,
            "backward_tensor_numeric_summaries": backward_numeric_summaries,
            "gradient_preclip_sha256": gradient_preclip_sha256,
            "gradient_parameter_sha256": gradient_parameter_sha256,
            "gradient_parameter_numeric_summaries": gradient_parameter_numeric_summaries,
            "gradient_parameter_samples": gradient_parameter_samples,
            "gradient_norm_preclip_hex": gradient_norm_hex,
            "gradient_postclip_sha256": gradient_postclip_sha256,
            "parameter_update_l2_hex": update_l2_hex,
            "parameter_update_by_parameter": parameter_update_by_name,
            "optimizer_state_by_parameter": optimizer_parameter_state,
            "model_after_sha256": base.state_tree_sha256(model.state_dict()),
            "optimizer_after_sha256": base.state_tree_sha256(optimizer.state_dict()),
        },
    }

def cpu_model_name():
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"

def environment():
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cpu_model": cpu_model_name(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled,
        "mkl_backend_available": bool(torch.backends.mkl.is_available()) if hasattr(torch.backends, "mkl") else False,
        "mkl_backend_enabled": bool(torch.backends.mkl.is_enabled()) if hasattr(torch.backends, "mkl") and hasattr(torch.backends.mkl, "is_enabled") else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "torch_build_config_sha256": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        "torch_build_config": torch.__config__.show(),
        "cpu_flags": next((line.split(":", 1)[1].strip().split() for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines() if line.lower().startswith("flags")), []),
        "cpu_capability": torch.backends.cpu.get_cpu_capability() if hasattr(torch.backends, "cpu") and hasattr(torch.backends.cpu, "get_cpu_capability") else "unavailable",
        "runtime_env": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "MKL_CBWR", "MKL_DEBUG_CPU_TYPE", "OPENBLAS_NUM_THREADS", "OPENBLAS_CORETYPE", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
    }

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    rows = []
    for seed in args.seeds:
        first, second = run_first_update(seed), run_first_update(seed)
        rows.append({
            "seed": seed,
            "repeat_1": first,
            "repeat_2": second,
            "within_runner_exact": first == second,
        })
    payload = {
        "experiment": "first-update CPU numerical divergence for XOR parent training",
        "seed_ids": args.seeds,
        "environment": environment(),
        "summary": {
            "seed_count": len(rows),
            "within_runner_exact_all": all(row["within_runner_exact"] for row in rows),
        },
        "per_seed": rows,
        "claim_boundary": "One-update diagnostic only. Hashes test exact equality; numeric summaries describe scale but are not elementwise error bounds and do not attribute causality to CPU hardware or a particular kernel.",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
