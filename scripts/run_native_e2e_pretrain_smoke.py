"""End-to-end 48-layer pretraining/checkpoint/reload/inference plumbing smoke.

This intentionally uses a tiny width and a synthetic repeated fixture so it can
run on CPU CI. It verifies the complete training lifecycle, not model quality,
canonical-width capacity, or semantic generalization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from adgi.native_fingerprints import build_base_fingerprint_manifest
from adgi.native_training import (
    NativeTrainingConfig,
    evaluate_native_transformer,
    load_native_checkpoint,
    train_native_transformer,
)
from adgi.native_transformer import (
    ByteTokenizer,
    NativeTransformerConfig,
    build_model,
)


def _batch(tokenizer: ByteTokenizer, text: str) -> dict[str, torch.Tensor]:
    ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    values = torch.tensor([ids], dtype=torch.long)
    return {
        "input_ids": values,
        "labels": values.clone(),
        "attention_mask": torch.ones_like(values),
    }


def _model_state_sha256(model: torch.nn.Module) -> str:
    """Hash every persisted parameter and buffer in a stable state-dict order."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous().clone()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(repr(tuple(value.shape)).encode("ascii"))
        digest.update(bytes(value.reshape(-1).view(torch.uint8).untyped_storage()))
    return digest.hexdigest()


def run(*, steps: int, seed: int, output: Path) -> dict:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    tokenizer = ByteTokenizer()
    # Keep the canonical physical depth while shrinking width/sequence length.
    # This is explicitly a plumbing smoke, not the production 48L model scale.
    config = NativeTransformerConfig.adgi_48l_profile(
        vocab_size=tokenizer.vocab_size,
        d_model=16,
        n_heads=2,
        n_kv_heads=1,
        d_ff=32,
        max_seq_len=16,
        max_position_embeddings=32,
    )
    model = build_model(config)
    tokenizer_metadata = {
        "tokenizer": "adgi-utf8-byte-tokenizer-v1",
        "vocab_size": tokenizer.vocab_size,
        "special_tokens": {
            "pad": tokenizer.PAD,
            "bos": tokenizer.BOS,
            "eos": tokenizer.EOS,
            "unk": tokenizer.UNK,
        },
        "encoding": "utf-8 bytes mapped to token_id=byte+4",
    }
    fingerprint = build_base_fingerprint_manifest(
        config, model=model, tokenizer_metadata=tokenizer_metadata,
    )
    train_batch = _batch(tokenizer, "ADGI learns.")
    validation_batch = _batch(tokenizer, "ADGI reasons.")
    train_batches = [train_batch for _ in range(steps)]
    validation_batches = [validation_batch]
    initial_train_loss = evaluate_native_transformer(
        model, [train_batch], device="cpu",
    )["loss"]
    initial_validation_loss = evaluate_native_transformer(
        model, validation_batches, device="cpu",
    )["loss"]

    result = train_native_transformer(
        model,
        train_batches,
        config=NativeTrainingConfig(
            epochs=1,
            learning_rate=1e-3,
            weight_decay=0.0,
            grad_clip_norm=1.0,
            gradient_accumulation_steps=1,
            seed=seed,
        ),
        validation_batches=validation_batches,
        checkpoint_path=output,
        tokenizer_metadata=tokenizer_metadata,
        base_fingerprint_manifest=fingerprint,
        device="cpu",
    )
    final_train_loss = evaluate_native_transformer(
        model, [train_batch], device="cpu",
    )["loss"]
    final_validation_loss = evaluate_native_transformer(
        model, validation_batches, device="cpu",
    )["loss"]
    if result["global_step"] != steps:
        raise RuntimeError(
            f"expected {steps} optimizer steps, observed {result['global_step']}"
        )
    if not output.is_file() or output.stat().st_size <= 0:
        raise RuntimeError("training did not persist a non-empty checkpoint")
    if not (torch.isfinite(torch.tensor(final_train_loss)) and
            torch.isfinite(torch.tensor(final_validation_loss))):
        raise RuntimeError("training or validation loss is non-finite")
    if not final_train_loss < initial_train_loss:
        raise RuntimeError(
            "controlled repeated-sample training did not reduce its training loss"
        )

    trained_model_state_sha256 = _model_state_sha256(model)
    reloaded = build_model(config)
    reloaded_optimizer = torch.optim.AdamW(
        reloaded.parameters(), lr=1e-3, weight_decay=0.0,
    )
    restored = load_native_checkpoint(
        output,
        reloaded,
        optimizer=reloaded_optimizer,
        map_location="cpu",
        expected_base_fingerprint_manifest=fingerprint,
    )
    if restored["training_state"].get("global_step") != steps:
        raise RuntimeError("reloaded checkpoint lost the optimizer-step counter")
    if not restored.get("optimizer_state_restored") or not reloaded_optimizer.state:
        raise RuntimeError("reloaded checkpoint did not restore AdamW optimizer state")
    reloaded_model_state_sha256 = _model_state_sha256(reloaded)
    if reloaded_model_state_sha256 != trained_model_state_sha256:
        raise RuntimeError("reloaded model state differs from the complete trained state_dict")
    prompt = torch.tensor([tokenizer.encode("ADGI", add_bos=True)], dtype=torch.long)
    reloaded.eval()
    with torch.inference_mode():
        generated = reloaded.generate(prompt, max_new_tokens=2)
    if generated.ndim != 2 or generated.shape[0] != 1 or generated.shape[1] != prompt.shape[1] + 2:
        raise RuntimeError("reloaded checkpoint failed the inference generation contract")
    if generated.min().item() < 0 or generated.max().item() >= tokenizer.vocab_size:
        raise RuntimeError("generation emitted a token outside the tokenizer vocabulary")

    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    return {
        "schema": "adgi-native-e2e-pretrain-smoke-v1",
        "classification": "MECHANICAL_SMOKE_NOT_MODEL_QUALITY_OR_CANONICAL_SCALE",
        "physical_transformer_layers": config.n_layers,
        "d_model": config.d_model,
        "max_seq_len": config.max_seq_len,
        "optimizer_steps": result["global_step"],
        "initial_train_loss": initial_train_loss,
        "final_train_loss": final_train_loss,
        "initial_heldout_loss": initial_validation_loss,
        "final_heldout_loss": final_validation_loss,
        "checkpoint_bytes": output.stat().st_size,
        "checkpoint_sha256": digest,
        "trained_model_state_sha256": trained_model_state_sha256,
        "reloaded_model_state_sha256": reloaded_model_state_sha256,
        "model_state_round_trip": "passed",
        "checkpoint_reload": "passed",
        "optimizer_state_reload": "passed",
        "inference": "passed",
        "generated_token_ids": generated[0, prompt.shape[1]:].tolist(),
        "warning": (
            "Synthetic repeated-sample fixture verifies training/checkpoint/reload/inference "
            "plumbing only; it is not evidence of semantic learning or 128K/256K capability."
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--output", type=Path,
        default=Path("artifacts/native_e2e_pretrain_smoke.pt"),
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = run(steps=args.steps, seed=args.seed, output=args.output)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
