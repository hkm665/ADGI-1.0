"""Opt-in document-isolated CMR pretraining with held-out memory ablation.

This is deliberately separate from native_pretrain.py until the CMR path has
passed its independent acceptance gates. Every source document is tokenized
and backpropagated independently; only parameter gradients accumulate across
documents. Recurrent state is never shared across document boundaries.
"""
from __future__ import annotations

import argparse
import copy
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
from adgi.causal_memory_runtime import CausalMemoryState
from adgi.native_data import load_text_documents, split_text_documents
from adgi.native_pretrain import _load_approved_corpus_manifest
from adgi.native_tokenizer_artifact import load_tokenizer_artifact
from adgi.native_transformer import NativeTransformerConfig, build_model


def _sha256(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _tensor_payload_bytes(value: torch.Tensor) -> bytes:
    """Canonical tensor bytes without a NumPy dependency or shared storage tail."""
    raw = (
        value.detach().to(device="cpu").contiguous().reshape(-1)
        .view(torch.uint8).clone()
    )
    payload = bytes(raw.untyped_storage())
    if len(payload) != raw.numel():
        raise RuntimeError("canonical tensor payload length does not match logical uint8 element count")
    return payload


def _tensor_layout(value: torch.Tensor) -> dict:
    tensor = value.detach()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "numel": tensor.numel(),
        "element_size_bytes": tensor.element_size(),
        "storage_bytes": tensor.numel() * tensor.element_size(),
    }


def _memory_state_layout(state) -> dict:
    if isinstance(state, torch.Tensor):
        return {"kind": "tensor", **_tensor_layout(state),
                "signature": {"kind": "tensor", "shape": list(state.shape),
                              "dtype": str(state.dtype)}}
    if isinstance(state, CausalMemoryState):
        names = ("keys", "values", "importance", "timestamps",
                 "memory_ids", "parent_memory_ids", "next_memory_id")
        fields = {name: _tensor_layout(getattr(state, name)) for name in names}
        signature_fields = {}
        for name in names:
            tensor = getattr(state, name)
            shape = list(tensor.shape)
            if name in {"keys", "values", "importance", "timestamps",
                        "memory_ids", "parent_memory_ids"} and len(shape) >= 2:
                shape[1] = "MEMORY_COUNT"
            signature_fields[name] = {"shape": shape, "dtype": str(tensor.dtype)}
        count = int(state.keys.shape[1])
        return {
            "kind": "CausalMemoryState",
            "memory_count": count,
            "fields": fields,
            "signature": {"kind": "CausalMemoryState", "fields": signature_fields},
        }
    if state is None:
        return {"kind": "empty", "signature": {"kind": "empty"}}
    raise TypeError(f"unsupported CMR memory state type: {type(state).__name__}")


def _memory_state_digest(state) -> str:
    """Hash tensors or structured causal memory with deterministic field identity."""
    if state is None:
        return _sha256({"schema": "adgi-cmr-memory-state-v2", "state": "EMPTY"})
    digest = hashlib.sha256()
    if isinstance(state, torch.Tensor):
        layout = _memory_state_layout(state)
        digest.update(json.dumps(
            {"schema": "adgi-cmr-memory-state-v2", "layout": layout["signature"]},
            sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8"))
        digest.update(b"\\0")
        digest.update(_tensor_payload_bytes(state))
        return digest.hexdigest()
    if isinstance(state, CausalMemoryState):
        layout = _memory_state_layout(state)
        digest.update(json.dumps(
            {"schema": "adgi-cmr-memory-state-v2", "layout": layout["signature"]},
            sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8"))
        for name in ("keys", "values", "importance", "timestamps",
                     "memory_ids", "parent_memory_ids", "next_memory_id"):
            tensor = getattr(state, name)
            digest.update(name.encode("utf-8"))
            digest.update(json.dumps(
                {"shape": list(tensor.shape), "dtype": str(tensor.dtype)},
                sort_keys=True, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8"))
            digest.update(b"\\0")
            digest.update(_tensor_payload_bytes(tensor))
        return digest.hexdigest()
    raise TypeError(f"unsupported CMR memory state type: {type(state).__name__}")


def _fresh_memory_state(trainer, batch_size: int, device):
    if trainer.memory_backend == "causal_retrieval":
        return trainer.causal_memory_runtime.empty_state(
            batch_size,
            device=device,
            dtype=trainer.model.token_embedding.weight.dtype,
        )
    return None


def _encode(tokenizer, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    if len(ids) < 2 or min(ids) < 0 or max(ids) >= tokenizer.vocab_size:
        raise ValueError("tokenizer emitted invalid token IDs")
    return ids


def _memory_off_eval(model, ids: list[int], chunk_size: int, device) -> dict:
    """Matched no-memory causal evaluation using the same model/positions."""
    model.eval()
    stream = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    losses, targets = [], 0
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
    nats = float(torch.stack(losses).sum().cpu()) / max(targets, 1)
    return {"loss_nats_per_token": nats,
            "perplexity": math.exp(min(nats, 80.0)), "target_tokens": targets}


def _evaluate(trainer, ids: list[int], chunk_size: int, device) -> dict:
    trainer.eval()
    stream = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.inference_mode():
        result = trainer(stream)
    nats = float(result["lm_loss"].detach().cpu())
    return {
        "memory_on_loss_nats_per_token": nats,
        "memory_on_perplexity": math.exp(min(nats, 80.0)),
        "memory_off": _memory_off_eval(trainer.model, ids, chunk_size, device),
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


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="document corpus (.txt/.md directory or JSONL)")
    p.add_argument("--tokenizer-artifact", required=True)
    p.add_argument("--approved-corpus-manifest", required=True,\n                   help="reviewed, corpus-fingerprint-bound per-document model-training rights approval JSON")
    p.add_argument("--output", required=True, help="checkpoint output path")
    p.add_argument("--report", required=True, help="JSON run report path")
    p.add_argument("--profile", choices=("smoke", "adgi_48l"), default="adgi_48l")
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--memory-slots", type=int, default=64)
    p.add_argument("--memory-backend", choices=("latent_reducer", "causal_retrieval"),
                   default="latent_reducer")
    p.add_argument("--causal-retrieval-slots", type=int, default=8)
    p.add_argument("--causal-temporal-decay", type=float, default=1e-4)
    p.add_argument("--chunk-latents", type=int, default=4)
    p.add_argument("--gradient-horizon-chunks", type=int, default=4)
    p.add_argument("--memory-aux-loss-coefficient", type=float, default=0.05)
    p.add_argument("--validation-fraction", type=float, default=0.1)
    p.add_argument("--documents-per-step", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--device", default="cpu")
    return p


def run(args) -> dict:
    if args.epochs <= 0 or args.chunk_size <= 1 or args.documents_per_step <= 0:
        raise ValueError("epochs/documents-per-step must be positive and chunk-size > 1")
    if args.memory_slots <= 0 or args.gradient_horizon_chunks <= 0:
        raise ValueError("memory slots and gradient horizon must be positive")
    if args.causal_retrieval_slots <= 0:
        raise ValueError("causal retrieval slots must be positive")
    if not math.isfinite(args.causal_temporal_decay) or args.causal_temporal_decay < 0:
        raise ValueError("causal temporal decay must be finite and non-negative")
    if not math.isfinite(args.memory_aux_loss_coefficient) or args.memory_aux_loss_coefficient < 0:
        raise ValueError("memory auxiliary coefficient must be finite and non-negative")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    docs = load_text_documents(args.data)
    # Fail closed: license labels and source URLs alone never establish model-training permission.
    rights_approval = _load_approved_corpus_manifest(args.approved_corpus_manifest, docs)
    rights_identity = {key: value for key, value in rights_approval.items()\n                       if key != "approval_manifest"}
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
        chunk_latent_count=args.chunk_latents, memory_backend=args.memory_backend,
        causal_retrieval_slots=args.causal_retrieval_slots,
        causal_temporal_decay=args.causal_temporal_decay,
        gradient_horizon_chunks=args.gradient_horizon_chunks,
        memory_aux_loss_coefficient=args.memory_aux_loss_coefficient).to(device)
    optimizer_config = {"name": "AdamW", "learning_rate": args.learning_rate,
                        "weight_decay": args.weight_decay}
    precision_config = {
        "schema": "adgi-precision-config-v1",
        "parameter_storage_dtype": "float32",
        "forward_autocast_enabled": False,
        "forward_compute_dtype": "float32",
        "gradient_dtype": "float32",
        "gradient_scaling": {"enabled": False, "scaler": None},
        "optimizer_state_dtype": "float32",
        "optimizer_state_quantization": None,
        "offload": {"enabled": False, "target": None, "policy": "none"},
    }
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
    total_train_writes = 0
    memory_state_layout = None
    memory_state_layout_observations = []
    initial_empty_state = _fresh_memory_state(trainer, 1, device)
    empty_memory_state_digest = _memory_state_digest(initial_empty_state)
    del initial_empty_state
    previous_document_state_digest = empty_memory_state_digest
    memory_reset_audit = []
    memory_reset_count = 0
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
        for offset in range(0, len(order), args.documents_per_step):
            group = [train[i] for i in order[offset:offset + args.documents_per_step]]
            token_counts = [len(ids) - 1 for _, ids in group]
            write_counts = [max(((n + args.chunk_size - 1) // args.chunk_size) - 1, 0)
                            for n in token_counts]
            total_targets = sum(token_counts)
            total_writes = sum(write_counts)
            if total_targets <= 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            for (document, ids), targets, writes in zip(group, token_counts, write_counts):
                stream = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
                document_id = document.document_id
                # Every source document receives an explicit fresh initial state.
                # The previous document's final state is retained only as an audit digest.
                state_digest_before = previous_document_state_digest
                fresh_initial_state = _fresh_memory_state(trainer, 1, device)
                state_digest_after = _memory_state_digest(fresh_initial_state)
                if state_digest_after != empty_memory_state_digest:
                    raise RuntimeError("CMR document reset did not produce the canonical empty state")
                result = trainer.backward_document(
                    stream,
                    initial_memory_state=fresh_initial_state,
                    lm_loss_scale=targets / total_targets,
                    memory_loss_scale=(writes / total_writes if total_writes else 0.0))
                if not result["target_coverage_exactly_once"]:
                    raise RuntimeError("document target coverage is not exactly once")
                if int(result["memory_updates"]) != writes:
                    raise RuntimeError("predicted and observed CMR write counts disagree")
                state = result["memory_state"]
                final_state_digest = _memory_state_digest(state)
                memory_reset_count += 1
                memory_reset_audit.append({
                    "epoch": epoch,
                    "document_id": document_id,
                    "reset_count": memory_reset_count,
                    "state_digest_before": state_digest_before,
                    "state_digest_after": state_digest_after,
                    "initial_empty_digest": empty_memory_state_digest,
                    "document_final_state_digest": final_state_digest,
                    "cross_document_state_injected": False,
                    "reset_verified": state_digest_after == empty_memory_state_digest,
                })
                previous_document_state_digest = final_state_digest
                if state is not None:
                    observed_layout = _memory_state_layout(state)
                    memory_state_layout_observations.append({
                        "document_id": document_id,
                        "layout": observed_layout,
                    })
                    if memory_state_layout is None:
                        # Keep the aggregate summary independent from the per-document
                        # observation; aggregate min/max fields must not mutate history.
                        memory_state_layout = copy.deepcopy(observed_layout)
                        if observed_layout["kind"] == "CausalMemoryState":
                            memory_state_layout["memory_count_min"] = observed_layout["memory_count"]
                            memory_state_layout["memory_count_max"] = observed_layout["memory_count"]
                    else:
                        if memory_state_layout["signature"] != observed_layout["signature"]:
                            raise RuntimeError("CMR memory-state structural layout changed across documents")
                        if observed_layout["kind"] == "CausalMemoryState":
                            memory_state_layout["memory_count_min"] = min(
                                memory_state_layout["memory_count_min"], observed_layout["memory_count"])
                            memory_state_layout["memory_count_max"] = max(
                                memory_state_layout["memory_count_max"], observed_layout["memory_count"])
                        elif memory_state_layout != observed_layout:
                            raise RuntimeError("CMR memory-state layout changed across documents")
                epoch_stats["documents"] += 1
                epoch_stats["target_tokens"] += int(result["target_tokens"])
                epoch_stats["memory_writes_consumed"] += int(result["memory_updates"])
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

    expected_reset_count = len(train) * args.epochs
    if memory_reset_count != expected_reset_count or len(memory_reset_audit) != expected_reset_count:
        raise RuntimeError("CMR per-document memory reset audit count is incomplete")
    if any(
        not event["reset_verified"]
        or event["state_digest_after"] != empty_memory_state_digest
        or event["initial_empty_digest"] != empty_memory_state_digest
        or event["cross_document_state_injected"]
        for event in memory_reset_audit
    ):
        raise RuntimeError("CMR per-document memory reset audit failed closed")

    tokenizer_meta = tokenizer_info["tokenizer_metadata"]
    save_long_context_causal_checkpoint(
        args.output, trainer, optimizer=optimizer,
        tokenizer_fingerprint=tokenizer_info["tokenizer_sha256"],
        data_manifest_sha256=manifest_sha, global_step=optimizer_steps,
        tokenizer_metadata={**tokenizer_meta, "corpus_rights_approval": rights_identity}, optimizer_config=optimizer_config,
        precision_config=precision_config)
    elapsed = time.perf_counter() - started
    report = {
        "schema": "adgi-multidocument-cmr-pretrain-v1", "status": "MEASURED",
        "classification": "OPT_IN_CMR_EXPERIMENT_NOT_DEFAULT_PRETRAIN",
        "profile": args.profile, "model_config": config.to_dict(),
        "tokenizer_sha256": tokenizer_info["tokenizer_sha256"],
        "corpus_rights_approval": rights_identity,
        "data_manifest_sha256": manifest_sha, "documents": encoded_manifest,
        "chunk_size_tokens": args.chunk_size, "memory_slots": args.memory_slots,
        "memory_backend": args.memory_backend,
        "causal_retrieval_slots": args.causal_retrieval_slots,
        "causal_temporal_decay": args.causal_temporal_decay,
        "gradient_horizon_chunks": args.gradient_horizon_chunks,
        "memory_aux_loss_coefficient": args.memory_aux_loss_coefficient,
        "optimizer_config": optimizer_config, "precision_config": precision_config,
        "optimizer_steps": optimizer_steps,
        "training_memory_writes_consumed": total_train_writes,
        "memory_state_layout": memory_state_layout,
        "memory_state_layout_observations": memory_state_layout_observations,
        "memory_reset_count": memory_reset_count,
        "memory_reset_audit": memory_reset_audit,
        "memory_reset_audit_verified": (
            memory_reset_count == len(train) * args.epochs
            and all(event["reset_verified"] and not event["cross_document_state_injected"]
                    for event in memory_reset_audit)
        ),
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
