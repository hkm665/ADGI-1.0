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


def _training_plan(length_tokens: int, training_token_budget: int,
                   target_tokens_per_step: int, budget_tolerance: float) -> dict:
    """Derive equal-token/equal-update training plans for every length arm.

    Lengths include BOS/EOS; each document contributes length_tokens - 1
    next-token targets. Round the number of documents to a whole optimizer
    batch, then reject plans whose effective budget misses the requested
    target by more than the declared tolerance.
    """
    if length_tokens < 2 or training_token_budget <= 0 or target_tokens_per_step <= 0:
        raise ValueError("length and training budgets must be positive")
    if not 0.0 <= budget_tolerance < 1.0:
        raise ValueError("budget_tolerance must be in [0, 1)")
    targets_per_document = length_tokens - 1
    documents_per_step = max(1, round(target_tokens_per_step / targets_per_document))
    actual_tokens_per_step = documents_per_step * targets_per_document
    ideal_documents = training_token_budget / targets_per_document
    optimizer_steps = max(1, round(ideal_documents / documents_per_step))
    training_documents = optimizer_steps * documents_per_step
    actual_training_tokens = training_documents * targets_per_document
    if abs(actual_training_tokens - training_token_budget) / training_token_budget > budget_tolerance:
        raise ValueError(
            f"{length_tokens}-token arm cannot meet training-token budget within "
            f"{budget_tolerance:.1%}: planned {actual_training_tokens}, "
            f"requested {training_token_budget}"
        )
    if abs(actual_tokens_per_step - target_tokens_per_step) / target_tokens_per_step > budget_tolerance:
        raise ValueError(
            f"{length_tokens}-token arm cannot meet per-step token budget within "
            f"{budget_tolerance:.1%}: planned {actual_tokens_per_step}, "
            f"requested {target_tokens_per_step}"
        )
    return {
        "documents_per_step": documents_per_step,
        "training_documents": training_documents,
        "optimizer_steps_per_epoch": optimizer_steps,
        "target_tokens_per_step": actual_tokens_per_step,
        "training_target_tokens_per_epoch": actual_training_tokens,
        "requested_training_target_tokens": training_token_budget,
    }


def _validate_measured_training_budgets(
    measured_budgets: list[int], expected_budget: int, budget_tolerance: float,
) -> None:
    """Fail closed unless every arm and the pairwise spread meet budget tolerance."""
    if not measured_budgets or expected_budget <= 0:
        raise ValueError("measured budgets and expected budget must be positive")
    if not 0.0 <= budget_tolerance < 1.0:
        raise ValueError("budget_tolerance must be in [0, 1)")
    if any(
        abs(value - expected_budget) / expected_budget > budget_tolerance
        for value in measured_budgets
    ):
        raise RuntimeError("capacity sweep arm missed the requested training-token budget")
    if (max(measured_budgets) - min(measured_budgets)) / expected_budget > budget_tolerance:
        raise RuntimeError("capacity sweep arms differ from one another beyond the matched token-budget tolerance")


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
    if any(not doc.split_family_id for doc in docs):
        raise ValueError(f"{path}: every document must declare a split_family_id")
    normalized_all = [" ".join(doc.text.split()).casefold() for doc in docs]
    if len(set(normalized_all)) != len(normalized_all):
        raise ValueError(f"{path}: duplicate normalized document content is not allowed")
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
    return {
        "document_count": len(docs),
        "train_document_count": len(train),
        "heldout_document_count": len(heldout),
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
    parser.add_argument("--length-tolerance", type=float, default=0.01)
    parser.add_argument("--profile", choices=("smoke", "adgi_48l"), default="adgi_48l")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--memory-slots", type=int, default=32)
    parser.add_argument("--chunk-latents", type=int, default=4)
    parser.add_argument("--gradient-horizon-chunks", type=int, default=4)
    parser.add_argument("--memory-aux-loss-coefficient", type=float, default=0.05)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--training-token-budget", type=int, default=1_048_576)
    parser.add_argument("--target-tokens-per-step", type=int, default=65_536)
    parser.add_argument("--budget-tolerance", type=float, default=0.01)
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
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if not 0.0 <= args.budget_tolerance < 1.0:
        raise ValueError("budget_tolerance must be in [0, 1)")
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
        "training_budget_contract": {
            "primary": "equal_training_target_tokens_per_length_arm",
            "secondary": "equal_optimizer_steps_and_approximately_equal_tokens_per_step",
            "requested_training_target_tokens_per_epoch": args.training_token_budget,
            "requested_target_tokens_per_optimizer_step": args.target_tokens_per_step,
            "relative_tolerance": args.budget_tolerance,
            "epochs": args.epochs,
        },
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
    _atomic_write(report_path, sweep)
    for length in args.lengths:
        corpus_path = root / str(length) / "corpus.jsonl"
        if not corpus_path.is_file():
            raise FileNotFoundError(f"missing length corpus: {corpus_path}")
        plan = _training_plan(
            length, args.training_token_budget,
            args.target_tokens_per_step, args.budget_tolerance,
        )
        corpus_digest = _corpus_sha256(corpus_path)
        for seed in args.seeds:
            corpus_validation = _validate_corpus(
                corpus_path, tokenizer, length, args.length_tolerance,
                args.validation_fraction, seed,
            )
            if corpus_validation["train_document_count"] != plan["training_documents"]:
                raise ValueError(
                    f"{corpus_path} seed={seed}: expected exactly "
                    f"{plan['training_documents']} training documents for the matched "
                    f"token/update budget, got {corpus_validation['train_document_count']}"
                )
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
                documents_per_step=plan["documents_per_step"],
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
            actual_steps = int(result["optimizer_steps"])
            expected_steps = plan["optimizer_steps_per_epoch"] * args.epochs
            if actual_steps != expected_steps:
                raise RuntimeError(
                    f"{run_id}: optimizer-step budget mismatch: expected {expected_steps}, got {actual_steps}"
                )
            step_tokens = [
                count
                for epoch in result["history"]
                for count in epoch["train"]["optimizer_step_target_tokens"]
            ]
            if len(step_tokens) != actual_steps:
                raise RuntimeError(f"{run_id}: missing per-step target-token telemetry")
            if any(
                abs(count - plan["target_tokens_per_step"]) / plan["target_tokens_per_step"]
                > args.budget_tolerance
                for count in step_tokens
            ):
                raise RuntimeError(f"{run_id}: per-step target-token budget outside tolerance")
            actual_train_tokens = sum(
                int(epoch["train"]["target_tokens"]) for epoch in result["history"]
            )
            expected_train_tokens = plan["training_target_tokens_per_epoch"] * args.epochs
            if abs(actual_train_tokens - expected_train_tokens) / expected_train_tokens > args.budget_tolerance:
                raise RuntimeError(
                    f"{run_id}: actual training target tokens {actual_train_tokens} "
                    f"do not match planned {expected_train_tokens}"
                )
            run_record = {
                "run_id": run_id,
                "target_length_tokens": length,
                "seed": seed,
                "corpus_sha256": corpus_digest,
                "corpus_validation": corpus_validation,
                "checkpoint_sha256": _file_sha256(checkpoint),
                "optimizer_steps": result["optimizer_steps"],
                "training_target_tokens": actual_train_tokens,
                "tokens_per_optimizer_step": step_tokens,
                "training_plan": plan,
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
    # A sweep is comparable only if every length/seed run used the same
    # optimizer-step count and matched target-token budget within tolerance.
    expected_steps = {
        int(run["optimizer_steps"]) for run in sweep["runs"]
    }
    if len(expected_steps) != 1:
        raise RuntimeError("capacity sweep arms did not use an equal optimizer-step budget")
    expected_budget = args.training_token_budget * args.epochs
    measured_budgets = [int(run["training_target_tokens"]) for run in sweep["runs"]]
    _validate_measured_training_budgets(
        measured_budgets, expected_budget, args.budget_tolerance,
    )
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
