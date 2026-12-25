"""CLI for explicit, opt-in native ADGI checkpoint codebook migration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

from adgi.codebook_registry import (
    CodebookRelease,
    validate_release_manifest,
    verify_release_chain,
)
from adgi.natural_language_codec import FixedWidthNaturalLanguageCodec
from adgi.native_code_transformer import ADGINativeCodeLanguageModel
from adgi.native_code_checkpoint_migration import migrate_native_checkpoint_file


def _read_json(path: str) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _release(manifest: dict, codec: FixedWidthNaturalLanguageCodec) -> CodebookRelease:
    validate_release_manifest(codec, manifest)
    return CodebookRelease(
        release_id=manifest["release_id"],
        parent_release_id=manifest["parent_release_id"],
        parent_digest=manifest["parent_digest"],
        codec=codec,
    )


def _build_source_optimizer(model, checkpoint: dict, optimizer_name: str):
    optimizer_state = checkpoint.get("optimizer_state")
    if not isinstance(optimizer_state, dict):
        raise ValueError("checkpoint optimizer_state is missing")
    groups = optimizer_state.get("param_groups")
    if not isinstance(groups, list) or len(groups) != 1:
        raise ValueError(
            "CLI currently supports only the native trainer's single optimizer parameter group"
        )
    parameters = list(model.parameters())
    saved_ids = groups[0].get("params")
    if not isinstance(saved_ids, list) or len(saved_ids) != len(parameters):
        raise ValueError("checkpoint optimizer parameter layout does not match model parameter order")
    if saved_ids != list(range(len(parameters))):
        raise ValueError("CLI requires checkpoint optimizer IDs in native model parameter order")
    options = {key: value for key, value in groups[0].items() if key != "params"}
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam([{"params": parameters, **options}])
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW([{"params": parameters, **options}])
    else:
        raise ValueError("optimizer must be adam or adamw")
    optimizer.load_state_dict(optimizer_state)
    return optimizer


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--source-best-checkpoint", help="External legacy best.pt paired with source last.pt")
    parser.add_argument("--parent-release-manifest", required=True)
    parser.add_argument("--child-release-manifest", required=True)
    parser.add_argument("--child-codebook-metadata", required=True)
    parser.add_argument("--destination-root", required=True)
    parser.add_argument("--optimizer", choices=("adam", "adamw"), required=True)
    parser.add_argument("--strategy", choices=("mean", "position_weighted"), default="mean")
    parser.add_argument("--position-decay", type=float, default=0.5)
    parser.add_argument("--expected-current")
    parser.add_argument("--generation-id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    checkpoint = torch.load(args.source_checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("source checkpoint must contain a mapping")
    parent_codec = FixedWidthNaturalLanguageCodec.from_metadata(checkpoint["codebook_metadata"])
    child_codec = FixedWidthNaturalLanguageCodec.from_metadata(
        _read_json(args.child_codebook_metadata)
    )
    parent = _release(_read_json(args.parent_release_manifest), parent_codec)
    child = _release(_read_json(args.child_release_manifest), child_codec)
    if not verify_release_chain(parent, child):
        raise ValueError("parent/child release manifests do not form an append-only chain")

    config = checkpoint.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("checkpoint model_config is missing")
    required_config = (
        "d_model", "n_heads", "n_layers", "ff_dim", "dropout",
        "max_sequence_length", "causal",
    )
    missing = [key for key in required_config if key not in config]
    if missing:
        raise ValueError(f"checkpoint model_config is missing: {', '.join(missing)}")
    model = ADGINativeCodeLanguageModel(
        [entry.code for entry in parent.codec.entries],
        **{key: config[key] for key in required_config},
    )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    optimizer = _build_source_optimizer(model, checkpoint, args.optimizer)

    result = migrate_native_checkpoint_file(
        args.source_checkpoint,
        parent,
        child,
        model,
        optimizer,
        args.destination_root,
        strategy=args.strategy,
        position_decay=args.position_decay,
        expected_current=args.expected_current,
        generation_id=args.generation_id,
        dry_run=args.dry_run,
        source_best_checkpoint_path=args.source_best_checkpoint,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
