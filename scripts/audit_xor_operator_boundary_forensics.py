"""Capture named Transformer module-boundary fingerprints for XOR first-update forensics."""
from __future__ import annotations
import argparse, hashlib, json, os, platform
from pathlib import Path
import torch
from scripts import native_transformer_parent_update_ablation_multiseed as base

CAPTURE_TYPES = {"Embedding", "Linear", "RMSNorm", "GroupedQueryAttention", "SwiGLU", "TransformerBlock"}

def tensor_leaves(value, prefix=""):
    if isinstance(value, torch.Tensor):
        return [(prefix or "tensor", value)]
    if isinstance(value, (tuple, list)):
        return [entry for i, item in enumerate(value) for entry in tensor_leaves(item, f"{prefix}[{i}]")]
    if isinstance(value, dict):
        return [entry for key in sorted(value) for entry in tensor_leaves(value[key], f"{prefix}.{key}")]
    return []

def tree_sha256(value):
    leaves = tensor_leaves(value)
    h = hashlib.sha256()
    for name, tensor in leaves:
        item = tensor.detach().cpu().contiguous()
        h.update(name.encode() + b"\\0")
        h.update(str(item.dtype).encode() + b"\\0")
        h.update(json.dumps(list(item.shape), separators=(",", ":")).encode() + b"\\0")
        h.update(bytes(item.untyped_storage()))
    return h.hexdigest(), len(leaves)

def numeric_summary(value):
    leaves = tensor_leaves(value)
    summaries = []
    for _, tensor in leaves:
        x = tensor.detach().cpu().contiguous().float().reshape(-1)
        finite = x[torch.isfinite(x)]
        summaries.append({"numel": int(x.numel()), "finite": int(finite.numel()),
            "min": float(finite.min()) if finite.numel() else None,
            "max": float(finite.max()) if finite.numel() else None,
            "mean": float(finite.mean()) if finite.numel() else None,
            "rms": float(torch.sqrt(torch.mean(finite * finite))) if finite.numel() else None})
    return {"tensor_count": len(summaries), "tensors": summaries}

def capture_seed(seed):
    torch.manual_seed(seed)
    model, optimizer = base.make_model_and_optimizer()
    batch = base.make_batch(seed * 10_000 + 1, base.BATCH_SIZE)
    initial = {"model_sha256": base.state_tree_sha256(model.state_dict()),
        "optimizer_sha256": base.state_tree_sha256(optimizer.state_dict()),
        "rng_sha256": hashlib.sha256(bytes(torch.get_rng_state().tolist())).hexdigest(),
        "batch_sha256": base.batch_summary(batch, 1)["batch_sha256"]}
    trace, handles = [], []
    for name, module in model.named_modules():
        if not name or type(module).__name__ not in CAPTURE_TYPES:
            continue
        def factory(module_name, module_type):
            def hook(_module, inputs, output):
                ih, ic = tree_sha256(inputs)
                oh, oc = tree_sha256(output)
                trace.append({"sequence": len(trace), "module": module_name, "module_type": module_type,
                    "input_sha256": ih, "input_tensor_count": ic, "output_sha256": oh,
                    "output_tensor_count": oc, "output_numeric": numeric_summary(output)})
            return hook
        handles.append(module.register_forward_hook(factory(name, type(module).__name__)))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    try:
        loss = model(**batch)["loss"]
        loss_hex = float(loss.detach().item()).hex()
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        optimizer.step()
        squared_update = sum(
            (parameter.detach() - previous).float().pow(2).sum()
            for parameter, previous in zip(model.parameters(), before)
        )
        update_l2 = float(torch.sqrt(squared_update).item())
    finally:
        for handle in handles:
            handle.remove()
    return {"seed": seed, "initial": initial, "loss_hex": loss_hex,
        "gradient_norm_pre_clip": float(gradient_norm.item()),
        "parameter_update_l2": update_l2, "module_trace": trace,
        "model_after_sha256": base.state_tree_sha256(model.state_dict()),
        "optimizer_after_sha256": base.state_tree_sha256(optimizer.state_dict())}

def environment():
    cpu = Path("/proc/cpuinfo").read_text(errors="replace").splitlines()
    return {"python": platform.python_version(), "torch": torch.__version__,
        "platform": platform.platform(),
        "cpu_model": next((x.split(":",1)[1].strip() for x in cpu if x.lower().startswith("model name")), "unknown"),
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "mkldnn_enabled": bool(torch.backends.mkldnn.enabled),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability() if hasattr(torch.backends, "cpu") else "unavailable",
        "runtime_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","MKL_CBWR","OPENBLAS_NUM_THREADS")},
        "torch_build_config_sha256": hashlib.sha256(torch.__config__.show().encode()).hexdigest()}

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    rows = []
    for seed in args.seeds:
        first, second = capture_seed(seed), capture_seed(seed)
        rows.append({"seed": seed, "repeat_1": first, "repeat_2": second, "within_runner_exact": first == second})
    payload = {"experiment": "XOR named Transformer module-boundary first-update forensics",
        "seed_ids": args.seeds, "environment": environment(),
        "summary": {"seed_count": len(rows), "within_runner_exact_all": all(x["within_runner_exact"] for x in rows)},
        "per_seed": rows,
        "claim_boundary": "Module hooks localize the first unequal captured module boundary only. They do not identify an exact internal tensor operation or prove CPU vendor/library causality."}
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0 if payload["summary"]["within_runner_exact_all"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
