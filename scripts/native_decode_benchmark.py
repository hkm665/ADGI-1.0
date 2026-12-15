"""Reproducible cached-vs-full-context autoregressive decode benchmark.

This is an engineering benchmark, not a model-quality or NLP-capability test.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch

from adgi.native_transformer import NativeTransformerConfig, build_model


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("percentile requires at least one observation")
    index = (len(ordered) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def tensor_bytes(value) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(item) for item in value)
    return 0


@torch.no_grad()
def decode_full_context(model, prompt, steps, context_ids=None, context_types=None):
    sequence = prompt.clone()
    latencies = []
    for _ in range(steps):
        synchronize(prompt.device)
        started = time.perf_counter()
        output = model(
            sequence,
            context_input_ids=context_ids,
            context_type_ids=context_types,
        )
        next_token = output["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
        synchronize(prompt.device)
        latencies.append((time.perf_counter() - started) * 1000.0)
        sequence = torch.cat((sequence, next_token), dim=1)
    return sequence, latencies


@torch.no_grad()
def decode_with_cache(model, prompt, steps, context_ids=None, context_types=None):
    output = model(
        prompt,
        context_input_ids=context_ids,
        context_type_ids=context_types,
        use_cache=True,
    )
    cache = output["past_key_values"]
    logits = output["logits"][:, -1, :]
    if context_ids is not None:
        context_mask = torch.ones(
            (prompt.shape[0], context_ids.shape[1]),
            device=prompt.device,
            dtype=torch.long,
        )
        cache_mask = torch.cat((
            context_mask,
            torch.ones(prompt.shape, device=prompt.device, dtype=torch.long),
        ), dim=1)
    else:
        cache_mask = torch.ones(prompt.shape, device=prompt.device, dtype=torch.long)
    sequence = prompt.clone()
    latencies = []
    for step in range(steps):
        next_token = logits.argmax(dim=-1, keepdim=True)
        sequence = torch.cat((sequence, next_token), dim=1)
        if step + 1 == steps:
            break
        new_token = sequence[:, -1:]
        cache_mask = torch.cat((
            cache_mask,
            torch.ones((prompt.shape[0], 1), device=prompt.device, dtype=torch.long),
        ), dim=1)
        synchronize(prompt.device)
        started = time.perf_counter()
        output = model(
            new_token,
            past_key_values=cache,
            attention_mask=cache_mask,
            use_cache=True,
        )
        synchronize(prompt.device)
        latencies.append((time.perf_counter() - started) * 1000.0)
        cache = output["past_key_values"]
        logits = output["logits"][:, -1, :]
    return sequence, latencies, cache


def run_case(model, device, prompt_len, generation_steps, warmups, repetitions, with_context):
    prompt = torch.randint(4, model.config.vocab_size, (1, prompt_len), device=device)
    context_ids = torch.tensor([[40, 41, 42, 43]], device=device) if with_context else None
    context_types = torch.tensor([[0, 1, 2, 3]], device=device) if with_context else None

    # Warm up both paths before collecting measurements.
    for _ in range(warmups):
        full, _ = decode_full_context(model, prompt, generation_steps, context_ids, context_types)
        cached, _, _ = decode_with_cache(model, prompt, generation_steps, context_ids, context_types)
        if not torch.equal(full, cached):
            raise AssertionError("cached greedy decoding diverges from full-context decoding")

    full_latencies = []
    cached_latencies = []
    prefill_latencies = []
    cache_bytes = 0
    full_elapsed = []
    cached_elapsed = []

    for _ in range(repetitions):
        synchronize(device)
        started = time.perf_counter()
        full, per_token = decode_full_context(
            model, prompt, generation_steps, context_ids, context_types
        )
        synchronize(device)
        full_elapsed.append(time.perf_counter() - started)
        full_latencies.extend(per_token)

        synchronize(device)
        started = time.perf_counter()
        cached_started = time.perf_counter()
        prefill = model(
            prompt,
            context_input_ids=context_ids,
            context_type_ids=context_types,
            use_cache=True,
        )
        synchronize(device)
        prefill_latencies.append((time.perf_counter() - started) * 1000.0)
        cache = prefill["past_key_values"]
        logits = prefill["logits"][:, -1, :]
        if context_ids is not None:
            mask = torch.cat((
                torch.ones((1, context_ids.shape[1]), device=device, dtype=torch.long),
                torch.ones(prompt.shape, device=device, dtype=torch.long),
            ), dim=1)
        else:
            mask = torch.ones(prompt.shape, device=device, dtype=torch.long)
        sequence = prompt.clone()
        cached_step_times = []
        synchronize(device)
        for step in range(generation_steps):
            next_token = logits.argmax(dim=-1, keepdim=True)
            sequence = torch.cat((sequence, next_token), dim=1)
            if step + 1 == generation_steps:
                break
            mask = torch.cat((mask, torch.ones((1, 1), device=device, dtype=torch.long)), dim=1)
            synchronize(device)
            step_started = time.perf_counter()
            result = model(
                sequence[:, -1:],
                past_key_values=cache,
                attention_mask=mask,
                use_cache=True,
            )
            synchronize(device)
            cached_step_times.append((time.perf_counter() - step_started) * 1000.0)
            cache = result["past_key_values"]
            logits = result["logits"][:, -1, :]
        synchronize(device)
        cached_elapsed.append(time.perf_counter() - cached_started)
        if not torch.equal(full, sequence):
            raise AssertionError("cached greedy decoding diverges from full-context decoding")
        cached_latencies.extend(cached_step_times)
        cache_bytes = tensor_bytes(cache)

    full_mean = statistics.mean(full_elapsed)
    cached_mean = statistics.mean(cached_elapsed)
    decode_count = max(generation_steps - 1, 1)
    return {
        "context_enabled": with_context,
        "prompt_tokens": prompt_len,
        "generated_tokens": generation_steps,
        "full_context": {
            "total_seconds_mean": full_mean,
            "tokens_per_second": generation_steps / full_mean,
            "per_step_latency_ms_p50": percentile(full_latencies, 0.50),
            "per_step_latency_ms_p95": percentile(full_latencies, 0.95),
        },
        "kv_cache": {
            "prefill_latency_ms_mean": statistics.mean(prefill_latencies),
            "total_decode_seconds_mean": cached_mean,
            "tokens_per_second": generation_steps / cached_mean,
            "incremental_step_latency_ms_p50": percentile(cached_latencies, 0.50) if cached_latencies else 0.0,
            "incremental_step_latency_ms_p95": percentile(cached_latencies, 0.95) if cached_latencies else 0.0,
            "cache_tensor_bytes": cache_bytes,
            "incremental_steps_measured": len(cached_latencies) // repetitions,
        },
        "speedup_full_over_cache": full_mean / max(cached_mean, 1e-12),
        "greedy_outputs_identical": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--quick", action="store_true", help="small CI correctness/performance smoke run")
    parser.add_argument("--output", default="", help="optional JSON output path")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=8)
    args = parser.parse_args()

    if args.warmups < 0 or args.repetitions < 1:
        parser.error("warmups must be >= 0 and repetitions must be >= 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    if args.quick:
        d_model, layers, heads, ff, prompt_len, generation_steps = 32, 1, 4, 64, 8, 5
        warmups, repetitions = 1, 2
    else:
        d_model, layers, heads, ff, prompt_len, generation_steps = 128, 4, 4, 256, 64, 64
        warmups, repetitions = args.warmups, args.repetitions

    torch.manual_seed(20261214)
    if device.type == "cpu":
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
    config = NativeTransformerConfig(
        vocab_size=260, d_model=d_model, n_layers=layers, n_heads=heads,
        n_kv_heads=max(1, heads // 2), d_ff=ff,
        max_seq_len=prompt_len + generation_steps + 8, dropout=0.0,
    )
    model = build_model(config).to(device).eval()

    cases = [
        run_case(model, device, prompt_len, generation_steps, warmups, repetitions, False),
        run_case(model, device, prompt_len, generation_steps, warmups, repetitions, True),
    ]
    result = {
        "schema_version": "adgi-native-decode-benchmark-v1",
        "benchmark": "greedy_full_context_vs_kv_cache",
        "device": str(device),
        "torch_version": str(torch.__version__),
        "python_platform": platform.platform(),
        "model": {
            "vocab_size": config.vocab_size, "d_model": d_model,
            "layers": layers, "heads": heads, "kv_heads": config.n_kv_heads,
            "feed_forward": ff, "max_seq_len": config.max_seq_len,
            "parameter_count": sum(p.numel() for p in model.parameters()),
        },
        "warmups": warmups,
        "repetitions": repetitions,
        "cases": cases,
        "limitations": [
            "Synthetic random prompts; no language-quality claim.",
            "Single batch, fixed prompt length, no padding or mixed-length batching.",
            "No context-window rollover; this benchmark isolates incremental decode.",
            "Performance is hardware/runtime dependent and is not a CI pass/fail threshold.",
            "Cache bytes report tensor payload only, excluding allocator and Python overhead.",
        ],
    }
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    print(encoded, end="")
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded, encoding="utf-8")


if __name__ == "__main__":
    main()
