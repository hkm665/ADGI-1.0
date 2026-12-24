"""Cloud verification of a pinned Qwen2.5-Instruct checkpoint import into ADGI."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adgi.native_fingerprints import build_base_fingerprint_manifest
from adgi.native_qwen_import import convert_qwen25_instruct_to_adgi48
from adgi.native_training import load_native_checkpoint, save_native_checkpoint
from adgi.native_transformer import NativeTransformerConfig, build_model

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    torch.set_num_threads(2)
    model_dir = Path(args.model_dir)
    output = Path(args.output)
    report_path = Path(args.report)
    for required_file in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "LICENSE"):
        if not (model_dir / required_file).is_file():
            raise FileNotFoundError(f"pinned source model is missing {required_file}")

    source_files = {
        name: sha256_file(model_dir / name)
        for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "LICENSE")
    }
    source_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        trust_remote_code=False,
    ).cpu().eval()
    source_parameter_count = sum(parameter.numel() for parameter in source_model.parameters())
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, use_fast=True, trust_remote_code=False,
    )
    if len(tokenizer) != int(source_model.config.vocab_size):
        raise ValueError(
            f"tokenizer size {len(tokenizer)} does not match model vocab {source_model.config.vocab_size}"
        )
    if not isinstance(tokenizer.chat_template, str) or not tokenizer.chat_template:
        raise ValueError("pinned Qwen tokenizer has no chat template")

    tokenizer_metadata = {
        "tokenizer": "huggingface-tokenizers-json-v1",
        "vocab_size": len(tokenizer),
        "tokenizer_json": tokenizer.backend_tokenizer.to_str(),
        "chat_template": tokenizer.chat_template,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "source_model_id": MODEL_ID,
        "source_model_revision": MODEL_REVISION,
    }

    adgi_model, layer_mapping = convert_qwen25_instruct_to_adgi48(
        source_model, max_seq_len=4096,
    )
    prompts = [
        [{"role": "system", "content": "你是一个严谨、清晰的中文助手。"},
         {"role": "user", "content": "请用两句话解释什么是持续学习。"}],
        [{"role": "system", "content": "You are a concise, helpful assistant."},
         {"role": "user", "content": "Explain why a validation set must be separate from training data."}],
        [{"role": "user", "content": "我们刚才讨论了模型权重继承。下一步应该先验证什么？"}],
    ]
    parity_rows = []
    saved_reference = None
    saved_input_ids = None
    for index, messages in enumerate(prompts):
        input_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
        ).to("cpu")
        if input_ids.shape[1] > adgi_model.config.max_seq_len:
            raise ValueError("chat-template prompt exceeds ADGI active context window")
        with torch.inference_mode():
            reference = source_model(input_ids=input_ids).logits
            actual = adgi_model(input_ids=input_ids)["logits"]
        positions = sorted({0, input_ids.shape[1] // 2, input_ids.shape[1] - 1})
        ref_sample = reference[:, positions, :].float()
        actual_sample = actual[:, positions, :].float()
        max_abs = float((ref_sample - actual_sample).abs().max().item())
        mean_abs = float((ref_sample - actual_sample).abs().mean().item())
        top1_equal = bool(torch.equal(
            reference[:, positions, :].argmax(dim=-1),
            actual[:, positions, :].argmax(dim=-1),
        ))
        parity_rows.append({
            "prompt_index": index,
            "language": "zh" if index != 1 else "en",
            "prompt_tokens": int(input_ids.shape[1]),
            "sampled_logit_positions": positions,
            "max_abs_logit_error": max_abs,
            "mean_abs_logit_error": mean_abs,
            "top1_equal": top1_equal,
        })
        if index == 0:
            saved_reference = actual[:, positions, :].detach().float().cpu().clone()
            saved_input_ids = input_ids.detach().cpu().clone()
        del reference, actual, ref_sample, actual_sample

    if not all(row["top1_equal"] and row["max_abs_logit_error"] <= 0.08 for row in parity_rows):
        raise AssertionError(f"Qwen-to-ADGI logit parity failed: {parity_rows}")

    fingerprint = build_base_fingerprint_manifest(
        adgi_model.config, model=adgi_model, tokenizer_metadata=tokenizer_metadata,
    )
    training_state = {
        "completed_epochs": 0,
        "global_step": 0,
        "initialization": "external_pretrained_checkpoint_import",
        "training_eligibility": "NOT_APPROVED",
        "eligibility_note": (
            "Inference/import compatibility only. Upstream training-corpus per-document "
            "rights evidence and explicit reviewer approval are not present; the ADGI SFT "
            "rights gate must reject this checkpoint until separately approved."
        ),
    }
    save_native_checkpoint(
        output,
        adgi_model,
        training_state=training_state,
        tokenizer_metadata=tokenizer_metadata,
        base_fingerprint_manifest=fingerprint,
    )
    checkpoint_sha256 = sha256_file(output)
    config_data = adgi_model.config.to_dict()
    parameter_count = sum(parameter.numel() for parameter in adgi_model.parameters())
    del source_model, tokenizer, adgi_model
    gc.collect()

    # Verify a fresh model object can reconstruct the exact imported architecture,
    # tokenizer identity and weights from the saved ADGI checkpoint.
    restored_model = build_model(NativeTransformerConfig(**config_data)).to(dtype=torch.bfloat16)
    restored = load_native_checkpoint(
        output,
        restored_model,
        map_location="cpu",
        expected_base_fingerprint_manifest=fingerprint,
        expected_tokenizer_metadata=tokenizer_metadata,
    )
    restored_model.eval()
    with torch.inference_mode():
        restored_logits = restored_model(input_ids=saved_input_ids)["logits"]
    restore_positions = sorted({0, saved_input_ids.shape[1] // 2, saved_input_ids.shape[1] - 1})
    restored_sample = restored_logits[:, restore_positions, :].float().cpu()
    if not torch.isfinite(restored_logits).all().item():
        raise AssertionError("fresh-object checkpoint restore produced non-finite logits")
    restore_max_abs = float((restored_sample - saved_reference).abs().max().item())
    if restore_max_abs > 0.001:
        raise AssertionError(f"fresh-object checkpoint logits changed after restore: max_abs={restore_max_abs}")
    if restored.get("base_fingerprint_manifest") != fingerprint:
        raise AssertionError("fresh-object restore changed the base fingerprint")

    report = {
        "schema": "adgi-qwen25-instruct-import-validation-v1",
        "source_model_id": MODEL_ID,
        "source_model_revision": MODEL_REVISION,
        "source_license": "Apache-2.0",
        "source_files_sha256": source_files,
        "source_model_parameters": int(source_parameter_count),
        "target_model_config": config_data,
        "target_parameter_count": int(parameter_count),
        "layer_mapping": layer_mapping,
        "tokenizer": {
            "kind": tokenizer_metadata["tokenizer"],
            "vocab_size": tokenizer_metadata["vocab_size"],
            "chat_template_sha256": hashlib.sha256(
                tokenizer_metadata["chat_template"].encode("utf-8")
            ).hexdigest(),
            "tokenizer_json_sha256": hashlib.sha256(
                tokenizer_metadata["tokenizer_json"].encode("utf-8")
            ).hexdigest(),
        },
        "logit_parity": parity_rows,
        "checkpoint": {
            "path": str(output),
            "size_bytes": output.stat().st_size,
            "sha256": checkpoint_sha256,
            "fresh_object_restore": True,
            "restore_logit_max_abs_error": restore_max_abs,
        },
        "training_eligibility": "NOT_APPROVED",
        "limitations": [
            "This is an inference-equivalence and checkpoint-import proof, not a new ADGI language-training run.",
            "The 24 inserted identity blocks are physically executed but initially add no learned transformation.",
            "No SFT or continued pretraining is authorized by this artifact.",
            "The upstream model license is Apache-2.0, but its upstream training corpus lacks the per-document rights manifest required by the ADGI SFT gate.",
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
