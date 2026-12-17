"""Run paired CMR memory-on/off capacity sweeps over fixed token-length corpora.

Expected layout: DATA_ROOT/{1024,4096,16384,65536}/corpus.jsonl
Each corpus must contain provenance-qualified independent documents.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from adgi.native_data import load_text_documents, split_text_documents
from adgi.native_tokenizer_artifact import load_tokenizer_artifact
from scripts.run_multidocument_cmr_pretrain import run as run_cmr


def _parse_ints(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("expected unique positive comma-separated integers")
    return values


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _corpus_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    files = [path] if path.is_file() else sorted(
        item for item in path.rglob("*") if item.is_file()
    )
    for item in files:
        relative = item.name if path.is_file() else str(item.relative_to(path))
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with item.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _validate_corpus(path: Path, tokenizer, target_tokens: int, tolerance: float,
                     validation_fraction: float, seed: int) -> dict:
    docs = load_text_documents(path)
    if len(docs) < 4:
        raise ValueError(f"{path}: each length corpus needs at least four independent documents")
    token_counts = []
    for doc in docs:
        ids = tokenizer.encode(doc.text, add_bos=True, add_eos=True)
        if len(ids) < 2:
            raise ValueError(f"{doc.document_id}: tokenizer emitted fewer than two tokens")
        token_counts.append(len(ids))
    lower = max(2, int(target_tokens * (1.0 - tolerance)))
    upper = int(target_tokens * (1.0 + tolerance))
    outliers = [
        {"document_id": doc.document_id, "tokens": count}
        for doc, count in zip(docs, token_counts)
        if count < lower or count > upper
    ]
    if outliers:
        raise ValueError(
            f"{path}: {len(outliers)} documents fall outside token band [{lower}, {upper}]"
        )
    train, heldout = split_text_documents(
        docs, validation_fraction=validation_fraction, seed=seed,
    )
    train_families = {doc.split_family_id for doc in train if doc.split_family_id}
    heldout_families = {doc.split_family_id for doc in heldout if doc.split_family_id}
    overlap = train_families & heldout_families
    if overlap:
        raise ValueError(f"{path}: split_family_id leakage detected: {sorted(overlap)[:5]}")
    normalize = lambda value: " ".join(value.split())
    train_content = {hashlib.sha256(normalize(doc.text).encode("utf-8")).hexdigest() for doc in train}
    heldout_content = {hashlib.sha256(normalize(doc.text).encode("utf-8")).hexdigest() for doc in heldout}
    if train_content & heldout_content:
        raise ValueError(f"{path}: normalized exact-content leakage detected")
    if not train or not heldout:
        raise ValueError(f"{path}: train and held-out partitions must both be non-empty")
    train_target_tokens = sum(len(tokenizer.encode(doc.text, add_bos=True, add_eos=True)) - 1 for doc in train)
    heldout_target_tokens = sum(len(tokenizer.encode(doc.text, add_bos=True, add_eos=True)) - 1 for doc in heldout)
    return {
        "document_count": len(docs),
        "train_document_count": len(train),
        "heldout_document_count": len(heldout),
        "train_target_tokens": train_target_tokens,
        "heldout_target_tokens": heldout_target_tokens,
        "token_count_min": min(token_counts),
        "token_count_max": max(token_counts),
        "token_count_mean": sum(token_counts) / len(token_counts),
        "target_token_band": [lower, upper],
        "split_family_overlap_count": len(overlap),
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--tokenizer-artifact", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lengths", type=_parse_ints, default=[1024, 4096, 16384, 65536])
    parser.add_argument("--seeds", type=_parse_ints, default=[17, 29, 43])
    parser.add_argument("--length-tolerance", type=float, default=0.05)
    parser.add_argument("--profile", choices=("smoke", "adgi_48l"), default="adgi_48l")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--memory-slots", type=int, default=32)
    parser.add_argument("--chunk-latents", type=int, default=4)
    parser.add_argument("--gradient-horizon-chunks", type=int, default=4)
    parser.add_argument("--memory-aux-loss-coefficient", type=float, default=0.05)
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    parser.add_argument("--documents-per-step", type=int, default=4)
    parser.add_argument("--target-tokens-per-optimizer-step", type=int, default=65536)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--device", default="cpu")
    return parser


def _atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run_sweep(args) -> dict:
    if not 0.0 < args.length_tolerance < 1.0:
        raise ValueError("length_tolerance must be in (0, 1)")
    if args.memory_slots <= 0 or args.chunk_size <= 1:
        raise ValueError("memory_slots must be positive and chunk_size > 1")
    if args.target_tokens_per_optimizer_step <= 0:
        raise ValueError("target_tokens_per_optimizer_step must be positive")
    root = Path(args.data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"data-root does not exist: {root}")
    tokenizer, tokenizer_info = load_tokenizer_artifact(args.tokenizer_artifact)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    device_name = (
        torch.cuda.get_device_name(device) if device.type == "cuda" and torch.cuda.is_available()
        else platform.processor() or platform.machine()
    )
    sweep = {
        "schema": "adgi-cmr-capacity-sweep-v1",
        "status": "RUNNING",
        "classification": "RESEARCH_ONLY_PAIRED_MEMORY_ON_OFF",
        "length_unit": "tokens_including_bos_eos",
        "lengths": args.lengths,
        "seeds": args.seeds,
        "tokenizer_sha256": tokenizer_info["tokenizer_sha256"],
        "tokenizer_artifact": str(args.tokenizer_artifact),
        "profile": args.profile,
        "chunk_size_tokens": args.chunk_size,
        "memory_slots": args.memory_slots,
        "training_budget_policy": "equal_train_target_tokens_and_equal_target_tokens_per_optimizer_step",
        "target_tokens_per_optimizer_step": args.target_tokens_per_optimizer_step,
        "memory_state_budget_formula": "memory_slots * d_model * dtype_element_size",
        "device": str(device),
        "device_name": device_name,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "runs": [],
    }
    started = time.perf_counter()
    report_path = output_dir / "capacity-sweep.json"
    reference_train_target_tokens = None
    _atomic_write(report_path, sweep)
    for length in args.lengths:
        corpus_path = root / str(length) / "corpus.jsonl"
        if not corpus_path.is_file():
            raise FileNotFoundError(f"missing length corpus: {corpus_path}")
        corpus_validation = _validate_corpus(
            corpus_path, tokenizer, length, args.length_tolerance,
            args.validation_fraction, args.seeds[0],
        )
        current_train_budget = corpus_validation["train_target_tokens"]
        if current_train_budget % args.target_tokens_per_optimizer_step:
            raise ValueError(
                f"{length}-token corpus train budget {current_train_budget} is not divisible "
                f"by per-step budget {args.target_tokens_per_optimizer_step}"
            )
        if reference_train_target_tokens is None:
            reference_train_target_tokens = current_train_budget
        elif current_train_budget != reference_train_target_tokens:
            raise ValueError(
                "length arms have unequal train_target_tokens; rebuild corpora to the same "
                "total training-token budget before interpreting a capacity curve"
            )
        corpus_digest = _corpus_sha256(corpus_path)
        for seed in args.seeds:
            run_id = f"tokens-{length}-seed-{seed}"
            run_dir = output_dir / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = run_dir / "cmr-checkpoint.pt"
            run_report = run_dir / "run-report.json"
            run_args = SimpleNamespace(
                data=str(corpus_path),
                tokenizer_artifact=str(args.tokenizer_artifact),
                output=str(checkpoint),
                report=str(run_report),
                profile=args.profile,
                chunk_size=args.chunk_size,
                memory_slots=args.memory_slots,
                chunk_latents=args.chunk_latents,
                gradient_horizon_chunks=args.gradient_horizon_chunks,
                memory_aux_loss_coefficient=args.memory_aux_loss_coefficient,
                validation_fraction=args.validation_fraction,
                documents_per_step=args.documents_per_step,
                target_tokens_per_optimizer_step=args.target_tokens_per_optimizer_step,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                seed=seed,
                device=args.device,
            )
            result = run_cmr(run_args)
            if result.get("status") != "MEASURED":
                raise RuntimeError(f"{run_id}: CMR runner did not report MEASURED")
            if result.get("memory_state_layout") is None:
                raise RuntimeError(f"{run_id}: no recurrent memory state was materialized")
            expected_steps = current_train_budget // args.target_tokens_per_optimizer_step
            if result["train_target_tokens"] != current_train_budget:
                raise RuntimeError(f"{run_id}: observed train target-token budget mismatch")
            if result["optimizer_steps"] != expected_steps:
                raise RuntimeError(f"{run_id}: optimizer-step budget mismatch")
            if result["tokens_per_step_min"] != args.target_tokens_per_optimizer_step or result["tokens_per_step_max"] != args.target_tokens_per_optimizer_step:
                raise RuntimeError(f"{run_id}: per-step target-token budget mismatch")
            run_record = {
                "run_id": run_id,
                "target_length_tokens": length,
                "seed": seed,
                "corpus_sha256": corpus_digest,
                "corpus_validation": corpus_validation,
                "checkpoint_sha256": _file_sha256(checkpoint),
                "optimizer_steps": result["optimizer_steps"],
                "train_target_tokens": result["train_target_tokens"],
                "tokens_per_step_min": result["tokens_per_step_min"],
                "tokens_per_step_max": result["tokens_per_step_max"],
                "optimizer_step_target_tokens": result["optimizer_step_target_tokens"],
                "document_reset_audit": result["document_reset_audit"],
                "training_memory_writes_consumed": result["training_memory_writes_consumed"],
                "memory_state_layout": result["memory_state_layout"],
                "initial_heldout": result["initial_heldout"],
                "history": result["history"],
                "run_report": str(run_report),
                "checkpoint": str(checkpoint),
            }
            sweep["runs"].append(run_record)
            sweep["elapsed_seconds"] = time.perf_counter() - started
            _atomic_write(report_path, sweep)
    sweep["status"] = "MEASURED"
    sweep["elapsed_seconds"] = time.perf_counter() - started
    _atomic_write(report_path, sweep)
    return sweep


def main():
    args = build_parser().parse_args()
    result = run_sweep(args)
    print(json.dumps({
        "status": result["status"],
        "runs": len(result["runs"]),
        "report": str(Path(args.output_dir) / "capacity-sweep.json"),
        "elapsed_seconds": result["elapsed_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
