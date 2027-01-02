"""One-step native ADGI training path for causal context compression.

This is an opt-in research helper, not a production trainer. It builds memory
only from teacher states strictly before the continuation split, then trains a
student on continuation codes with native factorized next-code loss and KL.
"""
from __future__ import annotations

import math

try:
    import torch
except ImportError as exc:  # pragma: no cover
    torch = None
    _TORCH_IMPORT_ERROR = exc

from .natural_language_codec import PAD_CODE
from .native_code_transformer import ADGINativeCodeLanguageModel
from .experimental_native_code_distillation import native_code_chain_rule_distillation_kl


def _require_torch():
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for native compression training") from _TORCH_IMPORT_ERROR


def compression_aware_native_code_training_step(
    student,
    teacher,
    compressor,
    input_codes,
    target_codes,
    *,
    split_index,
    distill_weight=1.0,
    temperature=1.0,
    prefix_samples=4,
):
    """Compute one teacher/full-context vs student/compressed-context step.

    input_codes and target_codes are equally shaped shifted sequences:
    input position i predicts target position i. split_index partitions those
    aligned positions. The teacher sees the complete input sequence; the
    compressor receives only teacher hidden states before the split; the
    student sees only continuation input plus the compressed memory.

    The teacher is evaluated without gradients and its original train/eval mode
    is restored. Gradients flow through the student and compressor only.
    """
    _require_torch()
    if not isinstance(student, ADGINativeCodeLanguageModel) or not isinstance(
        teacher, ADGINativeCodeLanguageModel
    ):
        raise TypeError("student and teacher must be ADGINativeCodeLanguageModel instances")
    if student is teacher:
        raise ValueError("student and teacher must be separate model instances")
    if not isinstance(input_codes, torch.Tensor) or not isinstance(target_codes, torch.Tensor):
        raise TypeError("input_codes and target_codes must be tensors")
    if input_codes.ndim != 2 or input_codes.shape[0] == 0 or input_codes.shape[1] < 2:
        raise ValueError("input_codes must have non-empty [batch, sequence] shape with sequence >= 2")
    if target_codes.shape != input_codes.shape:
        raise ValueError("target_codes must have the same shape as input_codes")
    if input_codes.dtype not in (torch.int32, torch.int64) or target_codes.dtype not in (
        torch.int32, torch.int64
    ):
        raise TypeError("input_codes and target_codes must use int32 or int64")
    if input_codes.device != target_codes.device:
        raise ValueError("input_codes and target_codes must share a device")
    if isinstance(split_index, bool) or not isinstance(split_index, int):
        raise TypeError("split_index must be an integer")
    if not 1 <= split_index < input_codes.shape[1]:
        raise ValueError("split_index must leave non-empty context and continuation spans")
    if isinstance(distill_weight, bool) or not isinstance(distill_weight, (int, float)):
        raise TypeError("distill_weight must be a non-negative number")
    if not math.isfinite(float(distill_weight)) or distill_weight < 0:
        raise ValueError("distill_weight must be a finite non-negative number")

    context_inputs = input_codes[:, :split_index]
    continuation_inputs = input_codes[:, split_index:]
    continuation_targets = target_codes[:, split_index:]
    context_valid = context_inputs.ne(PAD_CODE)
    continuation_valid = continuation_inputs.ne(PAD_CODE)
    if not bool(context_valid.any(dim=1).all().item()):
        raise ValueError("each row must contain at least one valid context code")
    if not bool(continuation_valid.any(dim=1).all().item()):
        raise ValueError("each row must contain at least one valid continuation input")
    if not bool(continuation_targets.ne(PAD_CODE).any().item()):
        raise ValueError("at least one continuation target must be valid")

    module_training_states = [(module, module.training) for module in teacher.modules()]
    teacher.eval()
    try:
        with torch.no_grad():
            teacher_result = teacher(
                input_codes,
                valid_mask=input_codes.ne(PAD_CODE),
            )
            teacher_hidden = teacher_result["hidden_states"]
            context_hidden = teacher_hidden[:, :split_index, :].detach()
            teacher_continuation_hidden = teacher_hidden[:, split_index:, :].detach()
    finally:
        # Restore mixed per-module train/eval settings exactly; calling
        # teacher.train(flag) would overwrite intentionally mixed child modes.
        for module, was_training in module_training_states:
            module.training = was_training

    # Keep compressor execution outside no_grad: teacher states are detached,
    # but the bottleneck itself must receive gradients from the student loss.
    memory_states = compressor(context_hidden, valid_mask=context_valid)

    if not isinstance(memory_states, torch.Tensor) or memory_states.ndim != 3:
        raise TypeError("compressor must return [batch, slots, d_model] memory states")
    if memory_states.shape[0] != input_codes.shape[0]:
        raise ValueError("compressor memory batch must match input batch")
    if memory_states.device != continuation_inputs.device:
        raise ValueError("compressor memory and continuation must share device")
    if memory_states.dtype != next(student.parameters()).dtype:
        raise ValueError("compressor memory dtype must match student parameter dtype")

    student_result = student(
        continuation_inputs,
        continuation_targets,
        valid_mask=continuation_valid,
        memory_states=memory_states,
    )
    valid_targets = continuation_targets.ne(PAD_CODE)
    distillation = native_code_chain_rule_distillation_kl(
        student.objective,
        teacher.objective,
        student_result["hidden_states"],
        teacher_continuation_hidden,
        valid_mask=valid_targets,
        temperature=temperature,
        prefix_samples=prefix_samples,
    )
    next_token_loss = student_result["loss"]
    total = next_token_loss + float(distill_weight) * distillation["total"]
    return {
        "total": total,
        "next_token": next_token_loss,
        "distillation": distillation["total"],
        "kind_kl": distillation["kind"],
        "special_kl": distillation["special"],
        "dictionary_kl": distillation["dictionary"],
        "unicode_high_kl": distillation["unicode_high"],
        "unicode_middle_kl": distillation["unicode_middle_mc"],
        "unicode_low_kl": distillation["unicode_low_mc"],
        "valid_positions": distillation["valid_positions"],
        "memory_states": memory_states,
    }
