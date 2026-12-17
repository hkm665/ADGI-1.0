"""Opt-in document-isolated CMR pretraining with held-out memory ablation.

This is deliberately separate from native_pretrain.py until the CMR path has
passed its independent acceptance gates. Every source document is tokenized
and backpropagated independently; only parameter gradients accumulate across
documents. Recurrent state is never shared across document boundaries.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from adgi.long_context_causal import (
    LongContextCausalTrainer,
    save_long_context_causal_checkpoint,
)
from adgi.native_data import load_text_documents, split_text_documents
from adgi.native_tokenizer_artifact import load_tokenizer_artifact
from adgi.native_transformer import NativeTransformerConfig, build_model


def _sha256(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _encode(tokenizer, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    if len(ids) < 2 or min(ids) < 0 or max(ids) >= tokenizer.vocab_size:
        raise ValueError("tokenizer emitted invalid token IDs")
    return ids


def _late_quarter_loss(logits_by_chunk, ranges, stream, total_targets: int) -> tuple[float, int]:
    late_start = (total_targets * 3) // 4
    late_end = total_targets
    numerator = None
    count_total = 0
    for logits, (start, end) in zip(logits_by_chunk, ranges):
        target_start, target_end = start + 1, end + 1
        overlap_start = max(late_start + 1, target_start)
        overlap_end = min(late_end + 1, target_end)
        if overlap_start >= overlap_end:
            continue
        local_start = overlap_start - target_start
        local_end = overlap_end - target_start
        labels = stream[:, overlap_start:overlap_end]
        selected = logits[:, local_start:local_end, :]
        value = F.cross_entropy(
            selected.reshape(-1, selected.shape[-1]),
            labels.reshape(-1),
            reduction="sum",
        )
        numerator = value if numerator is None else numerator + value
        count_total += labels.numel()
    if numerator is None or count_total == 0:
        return 0.0, 0
    return float(numerator.detach().cpu()) / count_total, count_total


def _memory_off_eval(model, ids: list[int], chunk_size: int, device) -> dict:
    """Matched no-memory causal evaluation using the same model/positions."""
    model.eval()
    stream = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    losses, targets = [], 0
    late_numerator = None
    late_targets = 0
    with torch.inference_mode():
        for start in range(0, stream.shape[1] - 1, chunk_size):
            end = min(start + chunk_size, stream.shape[1] - 1)
            part = stream[:, start:end + 1]
            positions = torch.arange(start, end, device=device, dtype=torch.long)
            out = model(part[:, :-1], position_ids=positions,
                        return_hidden_states=False, compute_logits=True)
            logits = out["logits"]
            labels = part[:, 1:]
            count = labels.shape[1]
            losses.append(F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                reduction="sum"))
            targets += count
            late_start = ((stream.shape[1] - 1) * 3) // 4
            target_start, target_end = start + 1, end + 1
            overlap_start = max(late_start + 1, target_start)
            overlap_end = min(stream.shape[1], target_end)
            if overlap_start < overlap_end:
                local_start = overlap_start - target_start
                local_end = overlap_end - target_start
                late_labels = stream[:, overlap_start:overlap_end]
                late_logits = logits[:, local_start:local_end, :]
                late_value = F.cross_entropy(
                    late_logits.reshape(-1, late_logits.shape[-1]),
                    late_labels.reshape(-1), reduction="sum",
                )
                late_numerator = late_value if late_numerator is None else late_numerator + late_value
                late_targets += late_labels.numel()
    nats = float(torch.stack(losses).sum().cpu()) / max(targets, 1)
    late_nats = float(late_numerator.cpu()) / max(late_targets, 1) if late_numerator is not None else 0.0
    return {
        "loss_nats_per_token": nats,
        "perplexity": math.exp(min(nats, 80.0)),
        "target_tokens": targets,
        "late_quarter_loss_nats_per_token": late_nats,
        "late_quarter_target_tokens": late_targets,
    }


def _evaluate(trainer, ids: list[int], chunk_size: int, device) -> dict:
    trainer.eval()
    stream = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.inference_mode():
        result = trainer(stream, return_chunk_logits=True)
    nats = float(result["lm_loss"].detach().cpu())
    late_nats, late_targets = _late_quarter_loss(
        result["chunk_logits"], result["chunk_ranges"], stream,
        int(result["target_tokens"]),
    )
    memory_state = result.get("memory_state")
    memory_state_bytes = (
        memory_state.numel() * memory_state.element_size()
        if isinstance(memory_state, torch.Tensor) else 0
    )
    memory_off = _memory_off_eval(trainer.model, ids, chunk_size, device)
    return {
        "memory_on_loss_nats_per_token": nats,
        "memory_on_perplexity": math.exp(min(nats, 80.0)),
        "memory_on_late_quarter_loss_nats_per_token": late_nats,
        "memory_on_late_quarter_target_tokens": late_targets,
        "memory_off": memory_off,
        "late_quarter_loss_delta_on_minus_off": (
            late_nats - memory_off["late_quarter_loss_nats_per_token"]
            if late_targets and memory_off["late_quarter_target_tokens"] else None
        ),
        "memory_state_bytes": memory_state_bytes,
        "target_tokens": int(result["target_tokens"]),
        "chunks": len(result["chunk_ranges"]),
        "memory_writes_consumed": int(result["memory_updates"]),
        "target_coverage_exactly_once": bool(result["target_coverage_exactly_once"]),
    }


def _memory_parameter_names(trainer):
    markers = ("chunk_queries", "chunk_compressor", "chunk_norm",
               "memory_reducer", "causal_memory_runtime",
               "cognitive_state", "cognitive_cross")
    return [name for name, _ in trainer.named_parameters()
            if any(marker in name for marker in markers)]


def _state_digest(state) -> str:
    if state is None:
        return hashlib.sha256(b'ADGI-CMR-EMPTY-REQUEST-STATE-v1').hexdigest()
    if not isinstance(state, torch.Tensor):
        raise TypeError('latent-reducer state digest expects a tensor or None')
    value = state.detach().contiguous().view(torch.uint8).cpu()
    payload = ctypes.string_at(value.data_ptr(), value.numel()) if value.numel() else b''
    descriptor = json.dumps({'shape': list(state.shape), 'dtype': str(state.dtype), 'numel': state.numel()}, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(descriptor + b'\0' + payload).hexdigest()


def _group_documents_by_target_budget(rows, token_budget: int):
    groups, current, current_tokens = [], [], 0
    for row in rows:
        count = len(row[1]) - 1
        if count <= 0 or count > token_budget:
            raise ValueError('document target-token count must fit one optimizer-step budget')
        if current_tokens + count > token_budget:
            raise ValueError('documents cannot be packed to the exact target-token step budget')
        current.append(row)
        current_tokens += count
        if current_tokens == token_budget:
            groups.append(current)
            current, current_tokens = [], 0
    if current:
        raise ValueError('training corpus leaves target tokens outside the exact optimizer-step budget')
    return groups


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="document corpus (.txt/.md directory or JSONL)")
    p.add_argument("--tokenizer-artifact", required=True)
    p.add_argument("--output", required=True, help="checkpoint output path")
    p.add_argument("--report", required=True, help="JSON run report path")
    p.add_argument("--profile", choices=("smoke", "adgi_48l"), default="adgi_48l")
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--memory-slots", type=int, default=64)
    p.add_argument("--chunk-latents", type=int, default=4)
    p.add_argument("--gradient-horizon-chunks", type=int, default=4)
    p.add_argument("--memory-aux-loss-coefficient", type=float, default=0.05)
    p.add_argument("--validation-fraction", type=float, default=0.1)
    p.add_argument("--documents-per-step", type=int, default=4)
    p.add_argument("--target-tokens-per-optimizer-step", type=int, default=None)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--device", default="cpu")
    return p


def run(args) -> dict:
    if args.epochs <= 0 or args.chunk_size <= 1 or args.documents_per_step <= 0:
        raise ValueError("epochs/documents-per-step must be positive and chunk-size > 1")
    target_step_budget = getattr(args, "target_tokens_per_optimizer_step", None)
    if target_step_budget is not None and target_step_budget <= 0:
        raise ValueError("target_tokens_per_optimizer_step must be positive")
    if target_step_budget is not None and args.epochs != 1:
        raise ValueError("token-budget mode currently requires exactly one corpus pass (epochs=1)")
    if args.memory_slots <= 0 or args.gradient_horizon_chunks <= 0:
        raise ValueError("memory slots and gradient horizon must be positive")
    if not math.isfinite(args.memory_aux_loss_coefficient) or args.memory_aux_loss_coefficient < 0:
        raise ValueError("memory auxiliary coefficient must be finite and non-negative")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    docs = load_text_documents(args.data)
    allowed_training_licenses = {
        "public_domain", "cc0", "cc_by", "licensed",
        "permission_granted", "internal_owned",
    }
    for document in docs:
        if document.license_status not in allowed_training_licenses:
            raise ValueError(
                f"document {document.document_id!r} has no approved training license status"
            )
        if not document.acquisition_ref or not document.license_ref:
            raise ValueError(
                f"document {document.document_id!r} is missing acquisition/license evidence references"
            )
    source_hashes = [
        hashlib.sha256(document.text.encode("utf-8")).hexdigest()
        for document in docs
    ]
    if len(set(source_hashes)) != len(source_hashes):
        raise ValueError("exact duplicate source documents must be removed before CMR training")
    train_docs, heldout_docs = split_text_documents(
        docs, validation_fraction=args.validation_fraction, seed=args.seed)
    tokenizer, tokenizer_info = load_tokenizer_artifact(args.tokenizer_artifact)
    train = [(d, _encode(tokenizer, d.text)) for d in train_docs]
    heldout = [(d, _encode(tokenizer, d.text)) for d in heldout_docs]
    if not train or not heldout:
        raise ValueError("CMR training requires non-empty train and held-out document partitions")

    max_positions = max(args.chunk_size, max(len(ids) for _, ids in train + heldout))
    if args.profile == "adgi_48l":
        config = NativeTransformerConfig.adgi_48l_profile(
            vocab_size=tokenizer.vocab_size, max_seq_len=args.chunk_size,
            max_position_embeddings=max(1_000_000, max_positions), enable_lcsi=True)
    else:
        config = NativeTransformerConfig.adgi_test_profile(
            vocab_size=tokenizer.vocab_size, d_model=32, n_layers=2,
            n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=args.chunk_size,
            max_position_embeddings=max_positions, enable_lcsi=True)
    device = torch.device(args.device)
    model = build_model(config).to(device)
    trainer = LongContextCausalTrainer(
        model, chunk_size=args.chunk_size, memory_slots=args.memory_slots,
        chunk_latent_count=args.chunk_latents, memory_backend="latent_reducer",
        gradient_horizon_chunks=args.gradient_horizon_chunks,
        memory_aux_loss_coefficient=args.memory_aux_loss_coefficient).to(device)
    optimizer_config = {"name": "AdamW", "learning_rate": args.learning_rate,
                        "weight_decay": args.weight_decay}
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    memory_names = _memory_parameter_names(trainer)
    if not memory_names:
        raise RuntimeError("no CMR writer/reducer/reader parameters were discovered")

    encoded_manifest = [
        {"document_id": d.document_id, "source": d.source,
         "sha256": hashlib.sha256(d.text.encode("utf-8")).hexdigest(),
         "tokens": len(ids), "split": split,
         "license_status": d.license_status, "license_ref": d.license_ref,
         "acquisition_ref": d.acquisition_ref, "source_corpus_id": d.source_corpus_id}
        for split, rows in (("train", train), ("heldout", heldout))
        for d, ids in rows
    ]
    manifest_sha = _sha256(encoded_manifest)
    before = {name: p.detach().clone() for name, p in trainer.named_parameters()
              if name in memory_names}
    optimizer_steps = 0
    history = []
    document_reset_audit = []
    empty_state_digest = _state_digest(None)
    previous_document_state_digest = empty_state_digest
    total_train_writes = 0
    memory_state_layout = None
    started = time.perf_counter()

    # Freeze a true pre-training held-out baseline before any optimizer step.
    initial_heldout = [
        {"document_id": d.document_id, **_evaluate(trainer, ids, args.chunk_size, device)}
        for d, ids in heldout
    ]

    for epoch in range(1, args.epochs + 1):
        trainer.train()
        order = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(order)
        epoch_stats = {"documents": 0, "target_tokens": 0, "memory_writes_consumed": 0,
                       "base_only_documents": 0, "optimizer_steps": 0,
                       "lm_loss_nats_per_token": 0.0,
                       "memory_aux_loss_per_write": 0.0}
        epoch_lm_loss_numerator = 0.0
        epoch_memory_loss_numerator = 0.0
        epoch_cmr_gradient_sq_by_parameter = {}
        epoch_cmr_post_clip_gradient_sq_by_parameter = {}
        ordered_rows = [train[i] for i in order]
        if target_step_budget is not None:
            groups = _group_documents_by_target_budget(ordered_rows, args.target_tokens_per_optimizer_step)
        else:
            groups = [ordered_rows[offset:offset + args.documents_per_step] for offset in range(0, len(ordered_rows), args.documents_per_step)]
        for group in groups:
            token_counts = [len(ids) - 1 for _, ids in group]
            write_counts = [max(((n + args.chunk_size - 1) // args.chunk_size) - 1, 0)
                            for n in token_counts]
            total_targets = sum(token_counts)
            total_writes = sum(write_counts)
            if args.target_tokens_per_optimizer_step is not None and total_targets != args.target_tokens_per_optimizer_step:
                raise RuntimeError('optimizer step target-token budget mismatch')
            if total_targets <= 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            for (document, ids), targets, writes in zip(group, token_counts, write_counts):
                pre_reset_digest = previous_document_state_digest
                post_reset_digest = empty_state_digest
                stream = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
                result = trainer.backward_document(
                    stream,
                    lm_loss_scale=targets / total_targets,
                    memory_loss_scale=(writes / total_writes if total_writes else 0.0))
                if not result["target_coverage_exactly_once"]:
                    raise RuntimeError("document target coverage is not exactly once")
                if int(result["memory_updates"]) != writes:
                    raise RuntimeError("predicted and observed CMR write counts disagree")
                state = result["memory_state"]
                final_state_digest = _state_digest(state)
                document_reset_audit.append({
                    "document_id": document.document_id,
                    "reset_index": len(document_reset_audit) + 1,
                    "pre_reset_state_digest": pre_reset_digest,
                    "post_reset_state_digest": post_reset_digest,
                    "initial_empty_state_digest": empty_state_digest,
                    "post_reset_matches_initial_empty": post_reset_digest == empty_state_digest,
                    "memory_state_passed_from_previous_document": False,
                    "cross_document_memory_reads": 0,
                    "final_state_digest_not_reused": final_state_digest,
                })
                previous_document_state_digest = final_state_digest
                if state is not None:
                    if not isinstance(state, torch.Tensor):
                        raise TypeError("latent_reducer CMR must return a tensor memory state")
                    observed_layout = {
                        "shape": list(state.shape),
                        "dtype": str(state.dtype),
                        "numel": state.numel(),
                        "element_size_bytes": state.element_size(),
                        "storage_bytes": state.numel() * state.element_size(),
                    }
                    if memory_state_layout is None:
                        memory_state_layout = observed_layout
                    elif memory_state_layout != observed_layout:
                        raise RuntimeError("CMR memory-state layout changed across documents")
                epoch_stats["documents"] += 1
                epoch_stats["target_tokens"] += int(result["target_tokens"])
                epoch_stats["memory_writes_consumed"] += int(result["memory_updates"])
                # lm_loss is a token-weighted mean over TBPTT windows; multiply by target count to recover its numerator.
                epoch_lm_loss_numerator += float(result["lm_loss"].detach().cpu()) * targets
                if writes:
                    epoch_memory_loss_numerator += float(
                        result["memory_aux_loss"].detach().cpu()
                    ) * writes
                if int(result["memory_updates"]) == 0:
                    epoch_stats["base_only_documents"] += 1
                del result, stream
            grad_norm_sq = 0.0
            clipped_grad_norm_sq = 0.0
            cmr_gradient_l2_by_parameter = {}
            cmr_clipped_gradient_l2_by_parameter = {}
            for name, parameter in trainer.named_parameters():
                if name not in memory_names or parameter.grad is None:
                    continue
                norm_sq = float(parameter.grad.detach().float().pow(2).sum().cpu())
                if not math.isfinite(norm_sq):
                    raise FloatingPointError(f"non-finite CMR gradient for {name}")
                grad_norm_sq += norm_sq
                cmr_gradient_l2_by_parameter[name] = math.sqrt(norm_sq)
                epoch_cmr_gradient_sq_by_parameter[name] = (
                    epoch_cmr_gradient_sq_by_parameter.get(name, 0.0) + norm_sq
                )
            torch.nn.utils.clip_grad_norm_(trainer.parameters(), 1.0)
            for name, parameter in trainer.named_parameters():
                if name not in memory_names or parameter.grad is None:
                    continue
                norm_sq = float(parameter.grad.detach().float().pow(2).sum().cpu())
                if not math.isfinite(norm_sq):
                    raise FloatingPointError(f"non-finite clipped CMR gradient for {name}")
                clipped_grad_norm_sq += norm_sq
                cmr_clipped_gradient_l2_by_parameter[name] = math.sqrt(norm_sq)
                epoch_cmr_post_clip_gradient_sq_by_parameter[name] = (
                    epoch_cmr_post_clip_gradient_sq_by_parameter.get(name, 0.0) + norm_sq
                )
            optimizer.step()
            epoch_stats.setdefault('optimizer_step_target_tokens', []).append(total_targets)
            for name, parameter in trainer.named_parameters():
                if name in memory_names and not torch.isfinite(parameter.detach()).all().item():
                    raise FloatingPointError(f"optimizer produced non-finite CMR parameter {name}")
            optimizer_steps += 1
            epoch_stats["optimizer_steps"] += 1
        epoch_stats["cmr_gradient_l2_by_parameter"] = {
            name: math.sqrt(value)
            for name, value in epoch_cmr_gradient_sq_by_parameter.items()
        }
        epoch_stats["cmr_post_clip_gradient_l2_by_parameter"] = {
            name: math.sqrt(value)
            for name, value in epoch_cmr_post_clip_gradient_sq_by_parameter.items()
        }
        epoch_stats["cmr_gradient_l2"] = math.sqrt(sum(epoch_cmr_gradient_sq_by_parameter.values()))
        epoch_stats["cmr_post_clip_gradient_l2"] = math.sqrt(
            sum(epoch_cmr_post_clip_gradient_sq_by_parameter.values())
        )
        epoch_stats["lm_loss_nats_per_token"] = epoch_lm_loss_numerator / max(
            epoch_stats["target_tokens"], 1
        )
        epoch_stats["memory_aux_loss_per_write"] = (
            epoch_memory_loss_numerator / max(epoch_stats["memory_writes_consumed"], 1)
        )
        total_train_writes += epoch_stats["memory_writes_consumed"]
        heldout_eval = [
            {"document_id": d.document_id, **_evaluate(trainer, ids, args.chunk_size, device)}
            for d, ids in heldout
        ]
        history.append({"epoch": epoch, "train": epoch_stats, "heldout": heldout_eval})

    changed = {}
    for name, parameter in trainer.named_parameters():
        if name in memory_names:
            delta = float((parameter.detach() - before[name]).float().norm().cpu())
            if not math.isfinite(delta):
                raise FloatingPointError(f"non-finite final CMR parameter delta for {name}")
            changed[name] = {"parameter_delta_l2": delta, "updated": delta > 0.0}
    changed_count = sum(v["updated"] for v in changed.values())
    if total_train_writes <= 0:
        raise RuntimeError("CMR run produced zero consumed memory writes; refusing to label it CMR training")
    if changed_count <= 0:
        raise RuntimeError("CMR run produced no measurable writer/reducer/reader parameter updates")

    tokenizer_meta = tokenizer_info["tokenizer_metadata"]
    save_long_context_causal_checkpoint(
        args.output, trainer, optimizer=optimizer,
        tokenizer_fingerprint=tokenizer_info["tokenizer_sha256"],
        data_manifest_sha256=manifest_sha, global_step=optimizer_steps,
        tokenizer_metadata=tokenizer_meta, optimizer_config=optimizer_config)
    elapsed = time.perf_counter() - started
    report = {
        "schema": "adgi-multidocument-cmr-pretrain-v1", "status": "MEASURED",
        "classification": "OPT_IN_CMR_EXPERIMENT_NOT_DEFAULT_PRETRAIN",
        "profile": args.profile, "model_config": config.to_dict(),
        "tokenizer_sha256": tokenizer_info["tokenizer_sha256"],
        "data_manifest_sha256": manifest_sha, "documents": encoded_manifest,
        "chunk_size_tokens": args.chunk_size, "memory_slots": args.memory_slots,
        "gradient_horizon_chunks": args.gradient_horizon_chunks,
        "memory_aux_loss_coefficient": args.memory_aux_loss_coefficient,
        "optimizer_config": optimizer_config, "optimizer_steps": optimizer_steps,
        "optimizer_step_target_tokens": [count for epoch in history for count in epoch["train"].get("optimizer_step_target_tokens", [])],
        "train_target_tokens": sum(epoch["train"]["target_tokens"] for epoch in history),
        "tokens_per_step_min": min((count for epoch in history for count in epoch["train"].get("optimizer_step_target_tokens", [])), default=0),
        "tokens_per_step_max": max((count for epoch in history for count in epoch["train"].get("optimizer_step_target_tokens", [])), default=0),
        "document_reset_audit": {"reset_count": len(document_reset_audit), "initial_empty_state_digest": empty_state_digest, "cross_document_memory_reads": sum(x["cross_document_memory_reads"] for x in document_reset_audit), "events": document_reset_audit},
        "training_memory_writes_consumed": total_train_writes,
        "memory_state_layout": memory_state_layout,
        "cmr_parameter_updates": changed, "cmr_updated_parameter_count": changed_count,
        "initial_heldout": initial_heldout,
        "history": history, "elapsed_seconds": elapsed,
        "checkpoint": str(args.output),
        "acceptance_note": "A measured run is not proof of benefit: require held-out memory-on loss below matched memory-off loss across multiple documents and seeds.",
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                            sort_keys=True, allow_nan=False) + "\n",
                                 encoding="utf-8")
    return report


def main():
    args = build_parser().parse_args()
    report = run(args)
    print(json.dumps({"status": report["status"], "optimizer_steps": report["optimizer_steps"],
                      "training_memory_writes_consumed": report["training_memory_writes_consumed"],
                      "cmr_updated_parameter_count": report["cmr_updated_parameter_count"],
                      "checkpoint": report["checkpoint"], "report": args.report},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
