"""Dedicated CLI for typed-record LCSI pretraining (not generic context-prefix training)."""
from __future__ import annotations
import argparse, hashlib, json, random
from pathlib import Path
import torch
from .native_lcsi_data import build_lcsi_dataloaders, load_lcsi_documents, split_lcsi_documents
from .native_tokenizer import ByteBPETokenizer
from .native_training import NativeTrainingConfig, train_native_transformer
from .native_transformer import NativeTransformerConfig, build_model


def _build_tokenizer_samples(
    training_documents, *, max_bytes=200000, seed=17
):
    """Build bounded deterministic BPE samples from training docs only.

    Each document contributes one combined target/state pool. Sampling uses
    contiguous UTF-8 code-point windows, avoiding both record-count imbalance
    and synthetic wraparound n-gram boundaries.
    """
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("tokenizer-sample-bytes must be a positive integer")
    document_pools = []
    for document in training_documents:
        segments = [document.get("text", "")]
        segments.extend(record.get("text", "") for record in document.get("records", []))
        pool = "\n".join(value for value in segments if isinstance(value, str) and value)
        if pool:
            document_pools.append((document["id"], pool))
    if not document_pools:
        raise ValueError("training partition contains no tokenizer training text")

    rng = random.Random(seed)
    rng.shuffle(document_pools)
    selected_count = min(len(document_pools), max(1, max_bytes // 4))
    selected = document_pools[:selected_count]
    base_quota, remainder = divmod(max_bytes, selected_count)
    samples = []
    sampled_document_ids = set()
    for index, (document_id, pool) in enumerate(selected):
        quota = base_quota + (1 if index < remainder else 0)
        characters = list(pool)
        widths = [len(character.encode("utf-8")) for character in characters]
        total_bytes = sum(widths)
        if not total_bytes:
            continue
        if total_bytes <= quota:
            samples.append(pool)
            sampled_document_ids.add(document_id)
            continue
        required = quota
        suffix_bytes = [0] * len(widths)
        remaining = 0
        for position in range(len(widths) - 1, -1, -1):
            remaining += widths[position]
            suffix_bytes[position] = remaining
        starts = [
            position for position, width in enumerate(widths)
            if width <= quota and suffix_bytes[position] >= required
        ]
        if not starts:
            continue
        start = rng.choice(starts)
        window = []
        used = 0
        for character, width in zip(characters[start:], widths[start:]):
            if used + width > quota:
                break
            window.append(character)
            used += width
        if window:
            samples.append("".join(window))
            sampled_document_ids.add(document_id)
    if not samples:
        raise ValueError("tokenizer byte budget is too small for available UTF-8 training text")
    if sum(len(item.encode("utf-8")) for item in samples) > max_bytes:
        raise RuntimeError("tokenizer sampler exceeded its UTF-8 byte budget")
    return samples, sorted(sampled_document_ids)


def build_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,help="JSONL with text and typed cognitive_state records")
    p.add_argument("--output",required=True)
    p.add_argument("--epochs",type=int,default=1); p.add_argument("--max-steps",type=int)
    p.add_argument("--batch-size",type=int,default=4); p.add_argument("--max-seq-len",type=int,default=256)
    p.add_argument("--max-state-records",type=int,default=8); p.add_argument("--max-state-tokens",type=int,default=128)
    p.add_argument("--context-types",type=int,default=8)
    p.add_argument("--validation-fraction",type=float,default=0.1); p.add_argument("--seed",type=int,default=17)
    p.add_argument("--learning-rate",type=float,default=3e-4)
    p.add_argument("--cognitive-state-mode",choices=("pooled","cross_attention"),default="cross_attention")
    p.add_argument("--tokenizer-vocab-size",type=int,default=512)
    p.add_argument("--tokenizer-sample-bytes",type=int,default=200000)
    p.add_argument("--d-model",type=int,default=128); p.add_argument("--layers",type=int,default=4)
    p.add_argument("--heads",type=int,default=4); p.add_argument("--kv-heads",type=int,default=2)
    p.add_argument("--d-ff",type=int,default=352)
    p.add_argument("--ffn-type",choices=("swiglu","moe"),default="swiglu")
    p.add_argument("--moe-num-experts",type=int,default=None)
    p.add_argument("--moe-top-k",type=int,default=None)
    p.add_argument("--moe-aux-loss-coefficient",type=float,default=None)
    p.add_argument("--moe-max-routed-tokens",type=int,default=None)
    p.add_argument("--device",default="cpu")
    return p


def _resolve_moe_options(args):
    explicit = (
        args.moe_num_experts, args.moe_top_k,
        args.moe_aux_loss_coefficient, args.moe_max_routed_tokens,
    )
    if any(value is not None for value in explicit) and args.ffn_type != "moe":
        raise ValueError("MoE-specific settings require --ffn-type moe")
    return {
        "moe_num_experts": 4 if args.moe_num_experts is None else args.moe_num_experts,
        "moe_top_k": 2 if args.moe_top_k is None else args.moe_top_k,
        "moe_aux_loss_coefficient": (
            0.01 if args.moe_aux_loss_coefficient is None
            else args.moe_aux_loss_coefficient
        ),
        "moe_max_routed_tokens": (
            16384 if args.moe_max_routed_tokens is None
            else args.moe_max_routed_tokens
        ),
    }


def _validate_corpus_snapshot(fingerprint, training_documents, manifest):
    """Fail closed if the source corpus changes between tokenizer and loader setup."""
    if not isinstance(manifest, dict) or manifest.get("corpus_fingerprint") != fingerprint:
        raise ValueError("LCSI corpus changed while preparing tokenizer and dataloaders")
    expected_ids = sorted(document["id"] for document in training_documents)
    if manifest.get("train_document_ids") != expected_ids:
        raise ValueError("LCSI training split changed between tokenizer and dataloader setup")


def main(argv=None):
    args=build_parser().parse_args(argv)
    if args.max_seq_len<2 or args.max_state_records<=0 or args.max_state_tokens<=0:
        raise ValueError("sequence and typed-state limits must be positive")
    moe_options = _resolve_moe_options(args)
    random.seed(args.seed); torch.manual_seed(args.seed)
    docs,fingerprint=load_lcsi_documents(args.data,context_types=args.context_types)
    train_docs,val_docs=split_lcsi_documents(
        docs,validation_fraction=args.validation_fraction,seed=args.seed
    )
    samples,tokenizer_training_document_ids=_build_tokenizer_samples(
        train_docs,max_bytes=args.tokenizer_sample_bytes,seed=args.seed
    )
    tokenizer_sample_sha256=hashlib.sha256(
        "\n".join(samples).encode("utf-8")
    ).hexdigest()
    tokenizer=ByteBPETokenizer.train(samples,vocab_size=args.tokenizer_vocab_size)
    train_loader,val_loader,manifest=build_lcsi_dataloaders(
        args.data,tokenizer=tokenizer,batch_size=args.batch_size,max_seq_len=args.max_seq_len,
        max_state_records=args.max_state_records,max_state_tokens=args.max_state_tokens,
        context_types=args.context_types,validation_fraction=args.validation_fraction,
        seed=args.seed,cognitive_state_mode=args.cognitive_state_mode)
    _validate_corpus_snapshot(fingerprint,train_docs,manifest)
    config=NativeTransformerConfig(vocab_size=tokenizer.vocab_size,d_model=args.d_model,
        n_layers=args.layers,n_heads=args.heads,n_kv_heads=args.kv_heads,d_ff=args.d_ff,
        max_seq_len=args.max_seq_len,context_types=args.context_types,enable_lcsi=True,
        ffn_type=args.ffn_type,**moe_options)
    config.validate(); model=build_model(config)
    result=train_native_transformer(model,train_loader,config=NativeTrainingConfig(
        epochs=args.epochs,learning_rate=args.learning_rate,max_steps=args.max_steps,
        seed=args.seed,cognitive_state_mode=args.cognitive_state_mode),
        validation_batches=val_loader,checkpoint_path=args.output,
        tokenizer_metadata={
            **tokenizer.to_metadata(),
            "corpus":manifest,
            "tokenizer_training_split":"train_only",
            "tokenizer_training_document_ids":tokenizer_training_document_ids,
            "tokenizer_sample_bytes":args.tokenizer_sample_bytes,
            "tokenizer_sampling_seed":args.seed,
            "tokenizer_sample_sha256":tokenizer_sample_sha256,
        },device=args.device)
    report={"status":"training_completed","checkpoint":args.output,
        "global_step":result["global_step"],"history":result["history"],
        "corpus":manifest,"model_config":config.to_dict(),
        "tokenizer":tokenizer.to_metadata(),
        "tokenizer_training_split":"train_only",
        "tokenizer_training_document_ids":tokenizer_training_document_ids,
        "tokenizer_sample_bytes":args.tokenizer_sample_bytes,
        "tokenizer_sampling_seed":args.seed,
        "tokenizer_sample_sha256":tokenizer_sample_sha256,
        "warning":"Training completion and loss do not establish LCSI task utility; use controlled ablations and held-out tasks."}
    print(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
