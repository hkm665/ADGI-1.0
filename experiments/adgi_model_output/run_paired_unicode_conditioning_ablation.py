"""Paired from-scratch A/B experiment for conditional Unicode byte prediction.

Both arms use the same corpus, deterministic document split, architecture,
seed, optimizer, schedule, and training budget. The only intended change is
whether middle/low Unicode fields consume the preceding predicted fields.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch

from adgi.native_code_transformer import ADGINativeCodeLanguageModel
from adgi.natural_language_codec import FixedWidthNaturalLanguageCodec
from experiments.adgi_model_output.replay_native_code_test_evaluation import replay_test_evaluation
from experiments.adgi_model_output.train_native_code_lm import load_corpus, train


METRICS = (
    "unicode_nll_per_byte",
    "unicode_byte_accuracy",
    "unicode_codepoint_accuracy",
    "unicode_greedy_valid_rate",
)


def _json_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _parameter_counts(model: torch.nn.Module) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def _state_fingerprint(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(bytes(tensor.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist()))
    return digest.hexdigest()


def _paired_initialization(dictionary_codes, model_config: dict, seed: int) -> dict:
    fingerprints = {}
    counts = {}
    for label, conditional in (("conditional", True), ("independent", False)):
        torch.manual_seed(seed)
        model = ADGINativeCodeLanguageModel(
            dictionary_codes=dictionary_codes,
            **{
                **model_config,
                "conditional_unicode": conditional,
                "share_unicode_context_embeddings": True,
            },
        )
        fingerprints[label] = _state_fingerprint(model)
        counts[label] = _parameter_counts(model)
    if fingerprints["conditional"] != fingerprints["independent"]:
        raise RuntimeError("A/B arms did not receive identical initial model weights")
    return {
        "initial_state_sha256": fingerprints["conditional"],
        "parameter_counts": counts,
    }


def run_paired_experiment(
    corpus_path: str | Path,
    codebook_path: str | Path,
    output_dir: str | Path,
    *,
    seeds: list[int],
    epochs: int = 20,
    batch_size: int = 16,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 12,
    max_sequence_length: int = 256,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    patience: int = 4,
    device: str = "cpu",
    release_manifest_path: str | Path | None = None,
) -> dict:
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be a non-empty list of unique integers")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise TypeError("seeds must be integers")
    corpus = load_corpus(corpus_path)
    codec = FixedWidthNaturalLanguageCodec.from_metadata(
        json.loads(Path(codebook_path).read_text(encoding="utf-8"))
    )
    release_manifest = (
        json.loads(Path(release_manifest_path).read_text(encoding="utf-8"))
        if release_manifest_path else None
    )
    output = Path(output_dir)
    model_config = {
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "max_sequence_length": max_sequence_length,
        "causal": True,
        "share_unicode_context_embeddings": True,
    }
    paired_runs = []
    for seed in seeds:
        initialization = _paired_initialization(
            [entry.code for entry in codec.entries], model_config, seed
        )
        arms = {}
        for label, conditional in (("conditional", True), ("independent", False)):
            run_dir = output / f"seed-{seed}" / label
            report = train(
                corpus,
                codec,
                run_dir,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                max_sequence_length=max_sequence_length,
                batch_size=batch_size,
                epochs=epochs,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                patience=patience,
                seed=seed,
                device=device,
                codebook_release_manifest=release_manifest,
                conditional_unicode=conditional,
                share_unicode_context_embeddings=True,
            )
            replay = replay_test_evaluation(
                run_dir / "training_report.json", device=device
            )
            arms[label] = {
                "report_path": str((run_dir / "training_report.json").relative_to(output)),
                "best_epoch": report["best_epoch"],
                "corpus_sha256": report["corpus_sha256"],
                "split_manifest_sha256": report["split_manifest_sha256"],
                "model_config": report["model_config"],
                "training_config": report["training_config"],
                "parameter_counts": initialization["parameter_counts"][label],
                "test": {key: report["test"][key] for key in METRICS},
                "history": [
                    {
                        "epoch": row["epoch"],
                        **{
                            key: row[f"validation_{key}"]
                            for key in METRICS
                        },
                    }
                    for row in report["history"]
                ],
                "independent_replay": replay,
            }
        left, right = arms["conditional"], arms["independent"]
        if left["corpus_sha256"] != right["corpus_sha256"]:
            raise RuntimeError("A/B corpus fingerprints differ")
        if left["split_manifest_sha256"] != right["split_manifest_sha256"]:
            raise RuntimeError("A/B document split manifests differ")
        if left["training_config"] != right["training_config"]:
            raise RuntimeError("A/B training configurations differ")
        for key in (
            "d_model", "n_heads", "n_layers", "max_sequence_length", "causal",
            "share_unicode_context_embeddings",
        ):
            if left["model_config"][key] != right["model_config"][key]:
                raise RuntimeError(f"A/B model configuration differs: {key}")
        deltas = {
            key: left["test"][key] - right["test"][key]
            for key in METRICS
        }
        paired_runs.append({
            "seed": seed,
            "initialization": initialization,
            "arms": arms,
            "conditional_minus_independent": deltas,
        })

    summary = {
        "seed_count": len(paired_runs),
        "arms": {},
        "conditional_minus_independent": {},
    }
    for label in ("conditional", "independent"):
        summary["arms"][label] = {}
        for metric in METRICS:
            values = [run["arms"][label]["test"][metric] for run in paired_runs]
            summary["arms"][label][metric] = {
                "mean": statistics.fmean(values),
                "population_stddev": statistics.pstdev(values),
            }
    for metric in METRICS:
        values = [run["conditional_minus_independent"][metric] for run in paired_runs]
        summary["conditional_minus_independent"][metric] = {
            "mean": statistics.fmean(values),
            "population_stddev": statistics.pstdev(values),
        }

    result = {
        "schema": "adgi-paired-unicode-conditioning-ablation-v1",
        "device": device,
        "corpus_path": str(Path(corpus_path)),
        "codebook_sha256": codec.codebook_sha256,
        "seeds": seeds,
        "shared_training_budget": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "patience": patience,
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "max_sequence_length": max_sequence_length,
        },
        "metric_interpretation": {
            "unicode_nll_per_byte": "mean NLL across the three fixed-width Unicode code fields; high has 17 classes, middle and low have 256 each",
            "unicode_byte_accuracy": "teacher-forced field accuracy conditioned on gold preceding fields",
            "unicode_codepoint_accuracy": "exact three-field accuracy along the greedy predicted-prefix path",
            "unicode_greedy_valid_rate": "decoder validity sanity check, not a model-quality metric",
        },
        "runs": paired_runs,
        "summary_across_seeds": summary,
        "limitations": [
            "This experiment measures next-code prediction on held-out documents; it is not a free-running text-generation or dialogue evaluation.",
            "The high field has 17 classes, so unicode_nll_per_byte is a historical metric name for mean NLL per encoded field, not literal eight-bit byte storage.",
            "Both arms share the encoder Unicode high/middle input embedding tables; only the conditional arm routes preceding Unicode fields through these shared tables. Parameter counts and trainable parameter counts are matched, while gradient paths intentionally differ.",
            "A/B comparisons are meaningful only when run on the same corpus, device/runtime, and declared seeds.",
        ],
    }
    _json_write(output / "paired_ablation_report.json", result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--codebook", required=True)
    parser.add_argument("--codebook-release-manifest")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1729, 2718, 31415, 42424, 65537])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    result = run_paired_experiment(
        args.corpus,
        args.codebook,
        args.output_dir,
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        max_sequence_length=args.max_sequence_length,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        device=args.device,
        release_manifest_path=args.codebook_release_manifest,
    )
    print(json.dumps({
        "schema": result["schema"],
        "seeds": result["seeds"],
        "report": str(Path(args.output_dir) / "paired_ablation_report.json"),
        "runs": len(result["runs"]),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
