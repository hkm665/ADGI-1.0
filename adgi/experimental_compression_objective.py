"""Experimental compression-aware distillation objective.

Loss plumbing only: this module does not implement teacher/student models,
choose context spans, or measure physical compression. Callers must ensure
both logits predict the same future targets from causally valid contexts.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    torch = F = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


def compression_aware_language_model_loss(
    student_logits, teacher_logits, targets, *, valid_mask=None,
    distill_weight=1.0, temperature=1.0,
):
    """Combine student next-token CE with detached teacher-logit distillation.

    Logits have shape [batch, time, vocab], targets [batch, time].
    Target ID -100 and false valid_mask positions are excluded. Returns scalar
    total, next_token, and distillation losses. Teacher logits are detached.

    No nominal slot-count budget penalty is included: slot count is not physical
    storage cost. Add a budget term only when serialized bytes are measured.
    """
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for compression-aware loss") from _TORCH_IMPORT_ERROR
    if not isinstance(student_logits, torch.Tensor) or not isinstance(teacher_logits, torch.Tensor):
        raise TypeError("student_logits and teacher_logits must be tensors")
    if student_logits.ndim != 3 or tuple(teacher_logits.shape) != tuple(student_logits.shape):
        raise ValueError("student_logits and teacher_logits must share [batch, time, vocab] shape")
    if not student_logits.is_floating_point() or not teacher_logits.is_floating_point():
        raise TypeError("logits must be floating-point tensors")
    if student_logits.device != teacher_logits.device or student_logits.dtype != teacher_logits.dtype:
        raise ValueError("student and teacher logits must share device and dtype")
    if not isinstance(targets, torch.Tensor) or targets.dtype != torch.long:
        raise TypeError("targets must be a torch.long tensor")
    if tuple(targets.shape) != tuple(student_logits.shape[:2]) or targets.device != student_logits.device:
        raise ValueError("targets must match [batch, time] and share the logits device")
    if isinstance(distill_weight, bool) or not isinstance(distill_weight, (int, float)) or distill_weight < 0:
        raise ValueError("distill_weight must be a non-negative number")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature <= 0:
        raise ValueError("temperature must be a positive number")

    scored = targets.ne(-100)
    if valid_mask is not None:
        if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
            raise TypeError("valid_mask must be a boolean tensor")
        if tuple(valid_mask.shape) != tuple(targets.shape) or valid_mask.device != targets.device:
            raise ValueError("valid_mask must match targets and share their device")
        scored = scored & valid_mask
    if not bool(scored.any().item()):
        raise ValueError("at least one target position must be scored")

    batch, time, vocab = student_logits.shape
    token_losses = F.cross_entropy(
        student_logits.reshape(batch * time, vocab),
        targets.reshape(batch * time), ignore_index=-100, reduction="none",
    ).reshape(batch, time)
    next_token = token_losses[scored].mean()

    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits.detach() / temperature, dim=-1)
    kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
    distillation = kl[scored].mean() * (temperature ** 2)
    total = next_token + float(distill_weight) * distillation
    return {"total": total, "next_token": next_token, "distillation": distillation}
