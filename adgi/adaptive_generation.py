"""Autoregressive reference generation using adaptive staged forward passes.

This intentionally recomputes the full prefix per generated token. It is a
correctness-first research path; KV-cache integration is a later optimization.
"""
from __future__ import annotations

import math

import torch

from .adaptive_compute import AdaptiveComputePolicy
from .adaptive_executor import TrustedRuntimeEvidence, adaptive_forward


@torch.no_grad()
def adaptive_generate(
    model,
    input_ids,
    *,
    max_new_tokens: int,
    eos_token_id: int | None = None,
    temperature: float = 0.0,
    top_k: int | None = None,
    attention_mask=None,
    context_input_ids=None,
    context_type_ids=None,
    context_attention_mask=None,
    cognitive_state_vectors=None,
    cognitive_state_mask=None,
    cognitive_state_mode: str = "pooled",
    policy: AdaptiveComputePolicy | None = None,
    task_complexity: float = 1.0,
    trusted_evidence: TrustedRuntimeEvidence | None = None,
    halting_controller=None,
    halt_probability_threshold: float = 0.90,
    allow_early_exit: bool = False,
    max_total_layer_executions: int | None = None,
):
    if input_ids.ndim != 2 or input_ids.shape[1] == 0:
        raise ValueError("input_ids must be non-empty [batch, sequence]")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if not math.isfinite(float(temperature)) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0):
        raise ValueError("top_k must be a positive integer when set")
    if max_total_layer_executions is not None and (
        isinstance(max_total_layer_executions, bool)
        or not isinstance(max_total_layer_executions, int)
        or max_total_layer_executions < 0
    ):
        raise ValueError("max_total_layer_executions must be a non-negative integer")

    sequences = input_ids
    mask = attention_mask
    traces = []
    total_layer_executions = 0
    stop_reason = "max_new_tokens"
    incomplete = False
    stage_size = policy.stage_size if policy is not None else (
        8 if model.config.n_layers % 8 == 0 else 1
    )

    fixed_context_length = 0 if context_input_ids is None else context_input_ids.shape[1]
    for _ in range(max_new_tokens):
        if fixed_context_length + sequences.shape[1] >= model.config.max_seq_len:
            stop_reason = "active_context_window_reached"
            incomplete = True
            break
        remaining = None
        if max_total_layer_executions is not None:
            remaining = max_total_layer_executions - total_layer_executions
            if remaining < stage_size:
                stop_reason = "total_layer_budget_exhausted"
                incomplete = True
                break
        result = adaptive_forward(
            model,
            sequences,
            attention_mask=mask,
            context_input_ids=context_input_ids,
            context_type_ids=context_type_ids,
            context_attention_mask=context_attention_mask,
            cognitive_state_vectors=cognitive_state_vectors,
            cognitive_state_mask=cognitive_state_mask,
            cognitive_state_mode=cognitive_state_mode,
            policy=policy,
            task_complexity=task_complexity,
            trusted_evidence=trusted_evidence,
            halting_controller=halting_controller,
            halt_probability_threshold=halt_probability_threshold,
            allow_early_exit=allow_early_exit,
            max_executed_layers=remaining,
            max_refinement_passes=0,
        )
        total_layer_executions += result["executed_layers"]
        traces.append(result)
        # A hard budget may leave the Transformer between validated exit points.
        # The executor deliberately withholds partial-depth logits in that case;
        # never sample a token from an incomplete forward pass.
        if result.get("logits") is None or result.get("incomplete", False):
            stop_reason = "adaptive_forward_incomplete"
            incomplete = True
            break
        logits = result["logits"][:, -1, :].float()
        if top_k is not None and top_k < logits.shape[-1]:
            threshold = torch.topk(logits, top_k, dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < threshold, float("-inf"))
        if temperature == 0:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            probabilities = torch.softmax(logits / temperature, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
        sequences = torch.cat((sequences, next_token.to(input_ids.device)), dim=1)
        if mask is not None:
            mask = torch.cat((
                mask,
                torch.ones((mask.shape[0], 1), device=mask.device, dtype=mask.dtype),
            ), dim=1)
        if eos_token_id is not None and torch.all(next_token == eos_token_id).item():
            stop_reason = "eos_token"
            break

    return {
        "sequences": sequences,
        "generated_tokens": sequences.shape[1] - input_ids.shape[1],
        "total_layer_executions": total_layer_executions,
        "stop_reason": stop_reason,
        "incomplete": incomplete,
        "stage_traces": tuple(traces),
    }
