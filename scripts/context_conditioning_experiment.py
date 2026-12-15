"""Factorial, multi-seed causal tests for ADGI cognitive context.

Synthetic mechanism research only. This does not measure natural-language ability.
"""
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
MODES = ("baseline", "content_only", "channel_only", "combined", "robust_combined")
CHANNEL_A, CHANNEL_B, NEUTRAL_CHANNEL = 0, 3, 5
TOKEN_A, TOKEN_B, NEUTRAL_TOKEN = 40, 41, 43
STEPS, BATCH_SIZE, EVAL_BATCHES = 1200, 32, 32
LEARNING_RATE = 0.012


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


def make_batch(size: int, generator: torch.Generator):
    if size % 2:
        raise ValueError("balanced batches require an even size")
    task = torch.cat((torch.zeros(size // 2, dtype=torch.long),
                      torch.ones(size // 2, dtype=torch.long)))
    task = task[torch.randperm(size, generator=generator)]
    x = torch.tensor([[1, 10, 2]]).repeat(size, 1)
    y = x.clone()
    y[:, 2] = torch.where(task == 0, 20, 30)
    tokens = torch.where(task == 0, TOKEN_A, TOKEN_B).unsqueeze(1)
    types = torch.where(task == 0, CHANNEL_A, CHANNEL_B).unsqueeze(1)
    return x, y, tokens, types

def encode_mode(mode: str, tokens: torch.Tensor, types: torch.Tensor):
    if mode in ("baseline",):
        return None, None
    if mode == "content_only":
        return tokens, torch.zeros_like(types)
    if mode == "channel_only":
        return torch.full_like(tokens, 42), types
    return tokens, types

def intervene(tokens, types, intervention):
    if tokens is None:
        return None, None
    tokens, types = tokens.clone(), types.clone()
    if intervention in ("content_swap", "both_swap"):
        tokens = torch.where(tokens == TOKEN_A, TOKEN_B,
                 torch.where(tokens == TOKEN_B, TOKEN_A, tokens))
    if intervention in ("channel_swap", "both_swap"):
        types = torch.where(types == CHANNEL_A, CHANNEL_B,
                torch.where(types == CHANNEL_B, CHANNEL_A, types))
    if intervention == "neutral_content":
        tokens.fill_(NEUTRAL_TOKEN)
    if intervention == "neutral_channel":
        types.fill_(NEUTRAL_CHANNEL)
    return tokens, types

def evaluate(model, mode, seed, intervention="clean"):
    generator = torch.Generator().manual_seed(seed)
    losses, correct, total = [], 0, 0
    model.eval()
    with torch.no_grad():
        for _ in range(EVAL_BATCHES):
            x, y, raw_tokens, raw_types = make_batch(BATCH_SIZE, generator)
            tokens, types = encode_mode(mode, raw_tokens, raw_types)
            if intervention != "clean":
                tokens, types = intervene(tokens, types, intervention)
            labels = y.clone()
            kwargs = {}
            if tokens is not None:
                # Match baseline loss targets: do not score the prefix predicting BOS.
                labels[:, 0] = -100
                kwargs = {"context_input_ids": tokens, "context_type_ids": types}
            output = model(x, labels=labels, **kwargs)
            offset = 1 if tokens is not None else 0
            prediction = output["logits"][:, offset + 1, :].argmax(-1)
            losses.append(float(output["loss"].item()))
            correct += int((prediction == y[:, 2]).sum().item())
            total += y.shape[0]
    return {"loss": sum(losses) / len(losses), "accuracy": correct / total}

def train(mode, seed, *, learning_rate=LEARNING_RATE, steps=STEPS, trace=None):
    torch.manual_seed(seed)
    random.seed(seed)
    config = NativeTransformerConfig(vocab_size=64, d_model=32, n_layers=1,
        n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0)
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        x, y, raw_tokens, raw_types = make_batch(BATCH_SIZE, generator)
        tokens, types = encode_mode(mode, raw_tokens, raw_types)
        if mode == "robust_combined":
            corrupt_content = torch.rand((BATCH_SIZE, 1), generator=generator) < 0.10
            corrupt_channel = torch.rand((BATCH_SIZE, 1), generator=generator) < 0.10
            tokens = torch.where(corrupt_content, torch.full_like(tokens, NEUTRAL_TOKEN), tokens)
            types = torch.where(corrupt_channel,
                torch.where(types == CHANNEL_A, CHANNEL_B, CHANNEL_A), types)
        labels = y.clone()
        labels[:, 0] = -100
        model.train()
        output = model(x, labels=labels,
            context_input_ids=tokens, context_type_ids=types)
        optimizer.zero_grad(set_to_none=True)
        output["loss"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if trace is not None and step + 1 in TRACE_STEPS:
            trace.append(training_snapshot(model, step + 1, output["loss"], grad_norm))
    interventions = ("clean", "content_swap", "channel_swap", "both_swap",
                     "neutral_content", "neutral_channel")
    return {name: evaluate(model, mode, seed + 99, name) for name in interventions}

def mean(rows, mode, intervention, metric):
    return statistics.mean(row["results"][mode][intervention][metric] for row in rows)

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
            "evaluation_seed": seed + 99,
            "results": {},
        }
        # Trace the original comparison seed and the repeatedly failing seed.
        # This separates a seed-specific optimization stall from runner drift.
        if seed in (1729, 65537):
            row["training_trace"] = {}
        for mode in MODES:
            if mode == "baseline":
                # Baseline is deliberately trained without any context prefix.
                torch.manual_seed(seed)
                random.seed(seed)
                config = NativeTransformerConfig(vocab_size=64, d_model=32, n_layers=1,
                    n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=8, dropout=0.0)
                model = build_model(config)
                optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
                generator = torch.Generator().manual_seed(seed + 1)
                baseline_trace = [] if seed in (1729, 65537) else None
                for step in range(STEPS):
                    x, y, _, _ = make_batch(BATCH_SIZE, generator)
                    model.train()
                    output = model(x, labels=y)
                    optimizer.zero_grad(set_to_none=True)
                    output["loss"].backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    if baseline_trace is not None and step + 1 in TRACE_STEPS:
                        baseline_trace.append(training_snapshot(model, step + 1, output["loss"], grad_norm))
                row["results"][mode] = {"clean": evaluate(model, mode, seed + 99)}
                if baseline_trace is not None:
                    row["training_trace"][mode] = baseline_trace
            else:
                mode_trace = [] if seed in (1729, 65537) else None
                row["results"][mode] = train(mode, seed, trace=mode_trace)
                if mode_trace is not None:
                    row["training_trace"][mode] = mode_trace
        rows.append(row)

    summary = {}
    for mode in MODES:
        names = ("clean",) if mode == "baseline" else (
            "clean", "content_swap", "channel_swap", "both_swap",
            "neutral_content", "neutral_channel")
        summary[mode] = {
            name: {
                metric: mean(rows, mode, name, metric)
                for metric in ("loss", "accuracy")
            } for name in names
        }

    baseline_loss = summary["baseline"]["clean"]["loss"]
    context_losses = [summary[m]["clean"]["loss"] for m in MODES if m != "baseline"]
    context_loss_ratio = statistics.mean(context_losses) / max(baseline_loss, 1e-9)
    gates = {
        "baseline_is_ambiguous": 0.40 <= summary["baseline"]["clean"]["accuracy"] <= 0.60,
        "content_channel_learned": (
            summary["content_only"]["clean"]["accuracy"] >= 0.95
            and summary["content_only"]["content_swap"]["accuracy"] <= 0.10
        ),
        "channel_embedding_is_causal": (
            summary["channel_only"]["clean"]["accuracy"] >= 0.95
            and summary["channel_only"]["channel_swap"]["accuracy"] <= 0.10
        ),
        "combined_context_is_causal": (
            summary["combined"]["clean"]["accuracy"] >= 0.95
            and summary["combined"]["both_swap"]["accuracy"] <= 0.10
        ),
        "noisy_context_training_is_robust": (
            summary["robust_combined"]["clean"]["accuracy"] >= 0.90
            and summary["robust_combined"]["both_swap"]["accuracy"] <= 0.15
        ),
        "context_reduces_loss": context_loss_ratio < 0.65,
    }
    per_seed_passes = {
        mode: sum(
            row["results"][mode]["clean"]["accuracy"] >= (0.90 if mode == "robust_combined" else 0.95)
            for row in rows
        ) for mode in MODES if mode != "baseline"
    }
    gates["all_seed_clean_accuracy_passes"] = all(
        value == len(SEEDS) for value in per_seed_passes.values()
    )
    uncertainty = {
        mode: {
            intervention: {
                metric: uncertainty_summary([
                    row["results"][mode][intervention][metric] for row in rows
                ])
                for metric in ("loss", "accuracy")
            }
            for intervention in (("clean",) if mode == "baseline" else (
                "clean", "content_swap", "channel_swap", "both_swap",
                "neutral_content", "neutral_channel"))
        }
        for mode in MODES
    }
    failed_gates = [name for name, passed in gates.items() if not passed]
    accepted = all(gates.values())
    result = {
        "environment": runtime_metadata(),
        "schema_version": "adgi-context-factorial-experiment-v4",
        "experiment": "five_seed_factorial_context_content_channel_noise",
        "seeds": list(SEEDS), "trace_seeds": [1729, 65537], "modes": list(MODES),
        "training_data_order_policy": "generator_seed = initialization_seed + 1",
        "evaluation_seed_policy": "evaluation_seed = initialization_seed + 99",
        "training_steps_per_model": STEPS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "per_seed": rows, "aggregate": summary,
        "aggregate_context_to_baseline_loss_ratio": context_loss_ratio,
        "per_seed_clean_accuracy_pass_count": per_seed_passes,
        "acceptance_gates": gates, "failed_acceptance_gates": failed_gates,
        "uncertainty_across_seeds": uncertainty, "mechanism_acceptance": accepted,
        "interpretation": (
            "Synthetic causal-mechanism experiment only. It separately probes "
            "context token content, channel-type embeddings, their combination, "
            "and robustness to 10% context corruption. It does not establish "
            "natural-language understanding, factuality, memory, or production quality."
        )
    }
    path = Path("artifacts/context_conditioning_experiment.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("SCIENTIFIC_ACCEPTANCE=" + ("ACCEPTED" if accepted else "NOT_ACCEPTED"))
    if not accepted:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
