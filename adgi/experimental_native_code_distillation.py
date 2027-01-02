"""Monte-Carlo chain-rule distillation for native ADGI code probabilities.

Unlike vocabulary-logit KL, this operates directly on ADGIJointCodeObjective's
factorized joint distribution. It estimates the exact chain-rule KL by
sampling Unicode prefixes from the detached teacher distribution. The teacher
and student must use identical dictionary-code ordering and active-code masks.
"""
from __future__ import annotations

try:
    import torch
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover
    torch = F = None
    _TORCH_IMPORT_ERROR = exc

from .natural_language_codec import PAD_CODE


def _require_torch():
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for native ADGI distillation") from _TORCH_IMPORT_ERROR


def _categorical_kl(teacher_logits, student_logits, temperature):
    teacher_logp = F.log_softmax(teacher_logits / temperature, dim=-1)
    student_logp = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_p = teacher_logp.exp()
    # Both distributions may assign -inf to structurally impossible classes
    # (PAD, inactive dictionary rows). Avoid the undefined 0 * (-inf - -inf).
    support = teacher_p > 0
    safe_delta = torch.where(support, teacher_logp - student_logp, torch.zeros_like(teacher_logp))
    return (teacher_p * safe_delta).sum(dim=-1) * (temperature ** 2)


def _masked_dictionary_logits(objective, hidden):
    logits = objective.dictionary(hidden)[:, :objective.dictionary_size]
    if objective.dictionary_size:
        logits = logits.masked_fill(~objective.active_dictionary_mask.unsqueeze(0), float("-inf"))
    return logits


def native_code_chain_rule_distillation_kl(
    student_objective,
    teacher_objective,
    student_hidden,
    teacher_hidden,
    *,
    valid_mask=None,
    temperature=1.0,
    prefix_samples=4,
):
    """Estimate KL(P_teacher(code|context) || P_student(code|context)).

    Hidden states have shape [batch,time,d_model]. Teacher probabilities and
    sampled prefixes are detached. The expectation over kind and Unicode high
    is exact; middle/low conditional expectations use teacher-prefix Monte
    Carlo. This is an unbiased estimator of the factorized chain-rule KL
    (apart from floating-point effects), not a dense 17*256*256 softmax.

    The result is averaged over valid positions and includes per-factor metrics.
    """
    _require_torch()
    if student_hidden.ndim != 3 or teacher_hidden.shape != student_hidden.shape:
        raise ValueError("student_hidden and teacher_hidden must share [batch,time,width] shape")
    if student_hidden.device != teacher_hidden.device or student_hidden.dtype != teacher_hidden.dtype:
        raise ValueError("student and teacher hidden states must share device and dtype")
    if student_hidden.shape[-1] != student_objective.kind.in_features:
        raise ValueError("hidden width does not match student objective")
    if teacher_hidden.shape[-1] != teacher_objective.kind.in_features:
        raise ValueError("hidden width does not match teacher objective")
    if student_objective.dictionary_size != teacher_objective.dictionary_size:
        raise ValueError("teacher and student dictionary sizes must match")
    if not torch.equal(student_objective.dictionary_codes, teacher_objective.dictionary_codes):
        raise ValueError("teacher and student dictionary-code ordering must match")
    if not torch.equal(student_objective.active_dictionary_mask, teacher_objective.active_dictionary_mask):
        raise ValueError("teacher and student active dictionary masks must match")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature <= 0:
        raise ValueError("temperature must be a positive number")
    if isinstance(prefix_samples, bool) or not isinstance(prefix_samples, int) or prefix_samples <= 0:
        raise ValueError("prefix_samples must be a positive integer")

    batch, time, width = student_hidden.shape
    if valid_mask is None:
        valid = torch.ones((batch, time), dtype=torch.bool, device=student_hidden.device)
    else:
        if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
            raise TypeError("valid_mask must be a boolean tensor")
        if tuple(valid_mask.shape) != (batch, time) or valid_mask.device != student_hidden.device:
            raise ValueError("valid_mask must match [batch,time] and share device")
        valid = valid_mask
    if not bool(valid.any().item()):
        raise ValueError("at least one position must be valid")

    hs = student_hidden.reshape(-1, width)
    ht = teacher_hidden.detach().reshape(-1, width)
    selected = valid.reshape(-1)
    hs = hs[selected]
    ht = ht[selected]
    t = float(temperature)

    sk = student_objective.kind(hs)
    with torch.no_grad():
        tk = teacher_objective.kind(ht)
        if not bool(teacher_objective.active_dictionary_mask.any().item()):
            tk = tk.clone()
            tk[:, teacher_objective.DICTIONARY] = float("-inf")
    if not bool(student_objective.active_dictionary_mask.any().item()):
        sk = sk.clone()
        sk[:, student_objective.DICTIONARY] = float("-inf")

    kind_kl = _categorical_kl(tk.detach(), sk, t)
    with torch.no_grad():
        teacher_kind_p = F.softmax(tk / t, dim=-1)

    # Conditional distributions for special and dictionary code families.
    ss = student_objective.special(hs).clone()
    ts = teacher_objective.special(ht).detach().clone()
    ss[:, PAD_CODE] = float("-inf")
    ts[:, PAD_CODE] = float("-inf")
    special_kl = _categorical_kl(ts, ss, t)

    if student_objective.dictionary_size and bool(student_objective.active_dictionary_mask.any().item()):
        sd = _masked_dictionary_logits(student_objective, hs)
        with torch.no_grad():
            td = _masked_dictionary_logits(teacher_objective, ht).detach()
        dictionary_kl = _categorical_kl(td, sd, t)
    else:
        # The dictionary branch has zero mass in kind when no row is active;
        # its conditional distribution is undefined and must not be evaluated.
        dictionary_kl = hs.new_zeros(hs.shape[0])

    # Unicode conditional chain: high is exact; middle and low are sampled
    # from teacher prefixes, with the same sampled prefix fed to both models.
    shigh = student_objective.high(hs)
    with torch.no_grad():
        thigh = teacher_objective.high(ht).detach()
        p_high = F.softmax(thigh / t, dim=-1)
        high_samples = torch.multinomial(p_high, prefix_samples, replacement=True)
    high_kl = _categorical_kl(thigh, shigh, t)

    n = hs.shape[0]
    hs_rep = hs[:, None, :].expand(n, prefix_samples, width).reshape(-1, width)
    ht_rep = ht[:, None, :].expand(n, prefix_samples, width).reshape(-1, width)
    sampled_high = high_samples.reshape(-1)

    if student_objective.conditional_unicode:
        shc = student_objective.high_context(sampled_high)
        with torch.no_grad():
            thc = teacher_objective.high_context(sampled_high).detach()
    else:
        shc = hs_rep.new_zeros(hs_rep.shape)
        thc = ht_rep.new_zeros(ht_rep.shape)

    smid = student_objective.middle(hs_rep + shc).clone()
    with torch.no_grad():
        tmid = teacher_objective.middle(ht_rep + thc).detach().clone()
    # Match ADGIJointCodeObjective's validity constraint: UTF-16 surrogate
    # blocks are impossible only when the sampled high field is plane zero.
    invalid_mid = torch.zeros_like(smid, dtype=torch.bool)
    invalid_mid[:, 0xD8:0xE0] = True
    invalid_mid &= sampled_high.eq(0).unsqueeze(-1)
    smid = smid.masked_fill(invalid_mid, float("-inf"))
    tmid = tmid.masked_fill(invalid_mid, float("-inf"))
    with torch.no_grad():
        p_mid = F.softmax(tmid / t, dim=-1)
        mid_samples = torch.multinomial(p_mid, 1, replacement=True).squeeze(-1)
    mid_kl = _categorical_kl(tmid, smid, t).reshape(n, prefix_samples).mean(dim=1)

    if student_objective.conditional_unicode:
        slc = student_objective.middle_context(mid_samples)
        with torch.no_grad():
            tlc = teacher_objective.middle_context(mid_samples).detach()
    else:
        slc = hs_rep.new_zeros(hs_rep.shape)
        tlc = ht_rep.new_zeros(ht_rep.shape)
    slow = student_objective.low(hs_rep + shc + slc)
    with torch.no_grad():
        tlow = teacher_objective.low(ht_rep + thc + tlc).detach()
    low_kl = _categorical_kl(tlow, slow, t).reshape(n, prefix_samples).mean(dim=1)

    weighted = (
        kind_kl
        + teacher_kind_p[:, teacher_objective.SPECIAL] * special_kl
        + teacher_kind_p[:, teacher_objective.DICTIONARY] * dictionary_kl
        + teacher_kind_p[:, teacher_objective.UNICODE] * (high_kl + mid_kl + low_kl)
    )
    return {
        "total": weighted.mean(),
        "kind": kind_kl.mean(),
        "special": special_kl.mean(),
        "dictionary": dictionary_kl.mean(),
        "unicode_high": high_kl.mean(),
        "unicode_middle_mc": mid_kl.mean(),
        "unicode_low_mc": low_kl.mean(),
        "valid_positions": selected.sum(),
    }
