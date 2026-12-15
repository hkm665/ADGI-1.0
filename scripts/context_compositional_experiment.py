"""Compositional generalization test: content and channel carry independent bits."""
from __future__ import annotations
import json
import os
import platform
import random
import statistics
import sys
from pathlib import Path
import torch
from adgi.native_transformer import NativeTransformerConfig, build_model
from scripts.experiment_trace import TRACE_STEPS, training_snapshot

SEEDS = (1729, 2718, 31415, 42424, 65537)
MODES = ("baseline", "content_only", "channel_only", "combined")
STEPS, BATCH_SIZE, EVAL_BATCHES = 1200, 32, 32
LEARNING_RATE = 0.012
TOKEN_A, TOKEN_B = 40, 41
CHANNEL_A, CHANNEL_B = 0, 3


def _cpu_runtime_details():
    """Capture CPU/runtime differences that can affect tiny-model optimization."""
    cpu_model = None
    cpu_flags = []
    try:
        for block in Path("/proc/cpuinfo").read_text(encoding="utf-8").split("\n\n"):
            fields = {}
            for line in block.splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    fields[key.strip()] = value.strip()
            if fields:
                cpu_model = cpu_model or fields.get("model name") or fields.get("Hardware")
                flags = fields.get("flags") or fields.get("Features")
                if flags:
                    cpu_flags = sorted(set(flags.split()))
                break
    except OSError:
        pass
    try:
        cpu_capability = torch.backends.cpu.get_cpu_capability()
    except (AttributeError, RuntimeError):
        cpu_capability = None
    return {
        "platform_release": platform.release(),
        "platform_version": platform.version(),
        "cpu_model": cpu_model,
        "cpu_flags": cpu_flags,
        "torch_cpu_capability": cpu_capability,
        "aten_cpu_capability_override": os.environ.get("ATEN_CPU_CAPABILITY"),
        "torch_config": torch.__config__.show(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "thread_environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"
            )
        },
    }


def runtime_metadata():
    return {
        "cpu_runtime_details": _cpu_runtime_details(),
        "python_version": sys.version,
        "torch_version": str(torch.__version__),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "mkldnn_enabled": torch.backends.mkldnn.enabled if hasattr(torch.backends, "mkldnn") else None,
        "github_sha": os.environ.get("GITHUB_SHA"),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "github_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "github_event_name": os.environ.get("GITHUB_EVENT_NAME"),
        "github_ref": os.environ.get("GITHUB_REF"),
    }

def uncertainty_summary(values):
    """Across-seed descriptive statistics with a small-sample Student-t interval."""
    values = [float(value) for value in values]
    n = len(values)
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    # Two-sided 95% Student-t critical values; normal approximation beyond n=30.
    critical = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
                7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262,
                11: 2.228, 12: 2.201, 13: 2.179, 14: 2.160,
                15: 2.145, 16: 2.131, 17: 2.120, 18: 2.110,
                19: 2.101, 20: 2.093, 21: 2.086, 22: 2.080,
                23: 2.074, 24: 2.069, 25: 2.064, 26: 2.060,
                27: 2.056, 28: 2.052, 29: 2.048, 30: 2.045}
    margin = critical.get(n, 1.96) * sd / (n ** 0.5) if n > 1 else None
    return {
        "n_seeds": n, "mean": mean, "sample_stddev": sd,
        "min": min(values), "max": max(values),
        "ci95_mean": ([mean - margin, mean + margin] if margin is not None else None),
        "ci_method": "two-sided Student-t; normal approximation for n>30",
    }


def make_batch(size, generator):
    if size % 4:
        raise ValueError("factorial batches must be divisible by four")
    factors = torch.arange(4).repeat(size // 4)
    factors = factors[torch.randperm(size, generator=generator)]
    content_bit = factors // 2
    channel_bit = factors % 2
    x = torch.tensor([[1, 10, 2]]).repeat(size, 1)
    y = x.clone()
    y[:, 2] = 20 + 2 * content_bit + channel_bit
    tokens = torch.where(content_bit == 0, TOKEN_A, TOKEN_B).unsqueeze(1)
    types = torch.where(channel_bit == 0, CHANNEL_A, CHANNEL_B).unsqueeze(1)
    return x, y, tokens, types, content_bit, channel_bit

def encode(mode, tokens, types):
    if mode == "baseline":
        return None, None
    if mode == "content_only":
        return tokens, torch.zeros_like(types)
    if mode == "channel_only":
        return torch.full_like(tokens, 42), types
    return tokens, types

def train(mode, seed, *, learning_rate=LEARNING_RATE, steps=STEPS, trace=None):
    torch.manual_seed(seed)
    random.seed(seed)
    config = NativeTransformerConfig(vocab_size=64, d_model=32, n_layers=1,
        n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0)
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        x, y, tokens, types, _, _ = make_batch(BATCH_SIZE, generator)
        tokens, types = encode(mode, tokens, types)
        labels = y.clone()
        kwargs = {}
        if tokens is not None:
            # Keep the scored next-token positions identical to the no-context baseline.
            labels[:, 0] = -100
            kwargs = {"context_input_ids": tokens, "context_type_ids": types}
        model.train()
        output = model(x, labels=labels, **kwargs)
        optimizer.zero_grad(set_to_none=True)
        output["loss"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if trace is not None and step + 1 in TRACE_STEPS:
            trace.append(training_snapshot(model, step + 1, output["loss"], grad_norm))
    return model

def evaluate(model, mode, seed, intervention="clean"):
    generator = torch.Generator().manual_seed(seed)
    losses, correct, total = [], 0, 0
    model.eval()
    with torch.no_grad():
        for _ in range(EVAL_BATCHES):
            x, y, tokens, types, content_bit, channel_bit = make_batch(BATCH_SIZE, generator)
            tokens, types = encode(mode, tokens, types)
            expected = y[:, 2].clone()
            if mode == "combined" and intervention in ("content_swap", "channel_swap", "both_swap"):
                if intervention in ("content_swap", "both_swap"):
                    tokens = torch.where(tokens == TOKEN_A, TOKEN_B, TOKEN_A)
                    content_bit = 1 - content_bit
                if intervention in ("channel_swap", "both_swap"):
                    types = torch.where(types == CHANNEL_A, CHANNEL_B, CHANNEL_A)
                    channel_bit = 1 - channel_bit
                expected = 20 + 2 * content_bit + channel_bit
            labels = y.clone()
            labels[:, 2] = expected
            kwargs = {}
            if tokens is not None:
                labels[:, 0] = -100
                kwargs = {"context_input_ids": tokens, "context_type_ids": types}
            output = model(x, labels=labels, **kwargs)
            offset = 1 if tokens is not None else 0
            prediction = output["logits"][:, offset + 1, :].argmax(-1)
            losses.append(float(output["loss"].item()))
            correct += int((prediction == expected).sum().item())
            total += expected.numel()
    return {"loss": sum(losses) / len(losses), "accuracy": correct / total}

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.deterministic = True
        torch.backends.mkldnn.enabled = False
    rows = []
    for seed in SEEDS:
        row = {
            "seed": seed,
            "training_data_order_seed": seed,
            "training_generator_seed": seed + 1,
            "evaluation_seed": seed + 101,
            "results": {},
        }
        if seed == 1729:
            row["training_trace"] = {}
        for mode in MODES:
            mode_trace = [] if seed == 1729 else None
            model = train(mode, seed, trace=mode_trace)
            if mode_trace is not None:
                row["training_trace"][mode] = mode_trace
            checks = ("clean", "content_swap", "channel_swap", "both_swap") if mode == "combined" else ("clean",)
            row["results"][mode] = {
                name: evaluate(model, mode, seed + 101, name) for name in checks
            }
        rows.append(row)
    aggregate = {}
    for mode in MODES:
        names = ("clean", "content_swap", "channel_swap", "both_swap") if mode == "combined" else ("clean",)
        aggregate[mode] = {
            name: {
                metric: statistics.mean(row["results"][mode][name][metric] for row in rows)
                for metric in ("loss", "accuracy")
            } for name in names
        }
    gates = {
        "no_context_four_way_ambiguity": aggregate["baseline"]["clean"]["accuracy"] <= 0.30,
        "single_factor_controls_are_information_limited": (
            0.35 <= aggregate["content_only"]["clean"]["accuracy"] <= 0.65
            and 0.35 <= aggregate["channel_only"]["clean"]["accuracy"] <= 0.65
        ),
        "combined_composition_succeeds": aggregate["combined"]["clean"]["accuracy"] >= 0.95,
        "content_counterfactual_recomposition": aggregate["combined"]["content_swap"]["accuracy"] >= 0.95,
        "channel_counterfactual_recomposition": aggregate["combined"]["channel_swap"]["accuracy"] >= 0.95,
        "joint_counterfactual_recomposition": aggregate["combined"]["both_swap"]["accuracy"] >= 0.95,
    }
    per_seed = {
        "combined_clean_passes": sum(row["results"]["combined"]["clean"]["accuracy"] >= 0.95 for row in rows),
        "content_swap_passes": sum(row["results"]["combined"]["content_swap"]["accuracy"] >= 0.95 for row in rows),
        "channel_swap_passes": sum(row["results"]["combined"]["channel_swap"]["accuracy"] >= 0.95 for row in rows),
        "both_swap_passes": sum(row["results"]["combined"]["both_swap"]["accuracy"] >= 0.95 for row in rows),
    }
    uncertainty = {
        mode: {
            intervention: {
                metric: uncertainty_summary([
                    row["results"][mode][intervention][metric] for row in rows
                ])
                for metric in ("loss", "accuracy")
            }
            for intervention in (("clean", "content_swap", "channel_swap", "both_swap")
                                 if mode == "combined" else ("clean",))
        }
        for mode in MODES
    }
    gates["all_seed_counterfactual_passes"] = all(
        value == len(SEEDS) for value in per_seed.values()
    )
    failed_gates = [name for name, passed in gates.items() if not passed]
    failed_seed_ids = {
        "combined_clean": [row["seed"] for row in rows if row["results"]["combined"]["clean"]["accuracy"] < 0.95],
        "content_swap": [row["seed"] for row in rows if row["results"]["combined"]["content_swap"]["accuracy"] < 0.95],
        "channel_swap": [row["seed"] for row in rows if row["results"]["combined"]["channel_swap"]["accuracy"] < 0.95],
        "both_swap": [row["seed"] for row in rows if row["results"]["combined"]["both_swap"]["accuracy"] < 0.95],
    }
    accepted = all(gates.values()) and all(value == len(SEEDS) for value in per_seed.values())
    result = {
        "environment": runtime_metadata(),
        "schema_version": "adgi-context-compositional-experiment-v2",
        "experiment": "five_seed_two_factor_compositional_context",
        "seeds": list(SEEDS), "modes": list(MODES),
        "training_data_order_policy": "generator_seed = initialization_seed + 1",
        "evaluation_seed_policy": "evaluation_seed = initialization_seed + 101",
        "training_steps_per_model": STEPS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "factor_mapping": "target_token = 20 + 2*content_bit + channel_bit",
        "per_seed": rows, "aggregate": aggregate,
        "per_seed_pass_counts": per_seed, "failed_seed_ids": failed_seed_ids,
        "failed_acceptance_gates": failed_gates, "uncertainty_across_seeds": uncertainty,
        "acceptance_gates": gates, "mechanism_acceptance": accepted,
        "interpretation": (
            "Synthetic compositional mechanism test only. It tests whether the "
            "model can combine two independently informative context factors "
            "and recompute outputs after counterfactual changes. It is not an NLP benchmark."
        )
    }
    path = Path("artifacts/context_compositional_experiment.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("SCIENTIFIC_ACCEPTANCE=" + ("ACCEPTED" if accepted else "NOT_ACCEPTED"))
    if not accepted:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
