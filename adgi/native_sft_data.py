"""Supervised semantic-frame instruction data for ADGI's native Transformer.

JSONL contract per line:
  {"id":"...","group_id":"...","text":"user utterance",
   "target":{"operation_hint":"...","arguments":{...}, ...},
   "context":{...}}

The group_id must identify a scenario/template family. Splitting by group_id
keeps paraphrases and compositional variants of one scenario out of both
training and validation partitions at the same time.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import torch
    from torch.utils.data import Dataset
except ImportError as exc:
    torch = None
    Dataset = object
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

from .language_provider import LanguageProviderContractError, validate_intent_draft
from .native_transformer import ByteTokenizer
from .native_semantic_prompt import (
    SEMANTIC_FRAME_PROMPT_V2,
    build_semantic_frame_prompt,
)


@dataclass(frozen=True)
class SemanticSFTExample:
    example_id: str
    group_id: str
    text: str
    target: Mapping[str, Any]
    context: Mapping[str, Any]


def _validate_example(record: Any, source: str, line_number: int) -> SemanticSFTExample:
    where = f"{source}:{line_number}"
    if not isinstance(record, dict):
        raise ValueError(f"{where}: record must be a JSON object")
    for field in ("id", "group_id", "text"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f"{where}: {field} must be a non-empty string")
    if not isinstance(record.get("target"), dict):
        raise ValueError(f"{where}: target must be an object")
    context = record.get("context", {})
    if not isinstance(context, dict):
        raise ValueError(f"{where}: context must be an object")
    forbidden = {"capability", "capability_id", "handler", "execute",
                 "execution_result", "confirmed_by_user", "side_effect"}
    present = sorted(forbidden.intersection(record["target"]))
    if present:
        raise ValueError(
            f"{where}: invalid semantic target: forbidden authority fields: "
            + ", ".join(present)
        )
    try:
        target = validate_intent_draft(record["target"])
    except (TypeError, ValueError, LanguageProviderContractError) as exc:
        raise ValueError(f"{where}: invalid semantic target: {exc}") from exc
    # V2 explicitly supervises discourse updates. Legacy source records
    # without this optional field mean "no explicit update annotated".
    target.setdefault("discourse_updates", [])
    # Training labels contain only the declared semantic-frame fields.
    for key in ("requires_adgi_resolution", "requires_policy_validation",
                "requires_user_confirmation_when_sensitive"):
        target.pop(key, None)
    return SemanticSFTExample(
        example_id=record["id"].strip(),
        group_id=record["group_id"].strip(),
        text=record["text"].strip(),
        target=target,
        context=context,
    )



def validate_semantic_sft_authorization(
    data_path: str | Path,
    *,
    data_sha256: str,
    manifest_path: str | Path | None,
    authorize_reviewed_data: bool = False,
    allow_synthetic_smoke: bool = False,
) -> dict[str, Any]:
    """Fail closed unless the dataset has explicit reviewed-data or smoke authorization.

    This validates a caller-supplied governance manifest and exact data digest.
    It does not cryptographically authenticate the people or external licenses
    named by that manifest; those references remain subject to independent audit.
    """
    if authorize_reviewed_data == allow_synthetic_smoke:
        raise ValueError(
            "choose exactly one authorization mode: reviewed data or synthetic smoke"
        )
    source = Path(data_path)
    if manifest_path is None:
        candidate = source.parent / "manifest.json"
        if not candidate.is_file():
            raise ValueError("semantic SFT requires an adjacent or explicit authorization manifest")
        manifest_file = candidate
    else:
        manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        raise ValueError("semantic SFT authorization manifest does not exist")
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("semantic SFT authorization manifest is unreadable or invalid JSON") from exc
    if not isinstance(manifest, dict):
        raise ValueError("semantic SFT authorization manifest must be an object")
    if manifest.get("schema_version") not in {
        "adgi-native-semantic-sft-corpus-v2",
        "adgi-semantic-sft-authorization-v1",
    }:
        raise ValueError("unsupported semantic SFT authorization manifest schema")
    files = manifest.get("files")
    file_entry = files.get(source.name) if isinstance(files, dict) else None
    if not isinstance(file_entry, dict) or file_entry.get("sha256") != data_sha256:
        raise ValueError("semantic SFT data digest does not match the authorization manifest")
    manifest_digest = hashlib.sha256(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if allow_synthetic_smoke:
        if manifest.get("label_provenance") != "synthetic_templates_not_human_annotated":
            raise ValueError("synthetic smoke mode requires explicitly synthetic, non-human labels")
        if manifest.get("purpose") != "pipeline and bounded semantic-frame task smoke data only":
            raise ValueError("synthetic corpus purpose is not approved for smoke-only training")
        return {
            "mode": "synthetic_smoke_only",
            "manifest_sha256": manifest_digest,
            "data_sha256": data_sha256,
            "training_authorized_for_capability_claim": False,
            "deployment_eligible": False,
            "limitations": list(manifest.get("limitations") or []),
        }

    if manifest.get("authorization_status") != "approved_for_training":
        raise ValueError("reviewed dataset manifest must declare approved_for_training")
    if manifest.get("label_provenance") != "human_adjudicated":
        raise ValueError("reviewed training requires human_adjudicated labels")
    if isinstance(manifest.get("annotator_count"), bool) or not isinstance(manifest.get("annotator_count"), int) or manifest["annotator_count"] < 2:
        raise ValueError("reviewed training requires at least two annotators")
    for key in ("dataset_version", "training_scope"):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise ValueError(f"reviewed manifest requires non-empty {key}")
    sources = manifest.get("source_records")
    if not isinstance(sources, list) or not sources:
        raise ValueError("reviewed training requires source_records with license provenance")
    for index, record in enumerate(sources):
        if not isinstance(record, dict):
            raise ValueError(f"source_records[{index}] must be an object")
        for key in ("source_ref", "license_ref"):
            if not isinstance(record.get(key), str) or not record[key].strip():
                raise ValueError(f"source_records[{index}].{key} is required")
        if record.get("license_status") != "approved":
            raise ValueError(f"source_records[{index}] license is not approved")
    for key in ("expert_review", "independent_verification"):
        gate = manifest.get(key)
        if not isinstance(gate, dict) or gate.get("status") != "passed":
            raise ValueError(f"reviewed training requires {key}.status=passed")
        if not isinstance(gate.get("review_ref"), str) or not gate["review_ref"].strip():
            raise ValueError(f"reviewed training requires {key}.review_ref")
    if not isinstance(manifest.get("authorization_ref"), str) or not manifest["authorization_ref"].strip():
        raise ValueError("reviewed training requires authorization_ref")
    return {
        "mode": "reviewed_training",
        "manifest_sha256": manifest_digest,
        "data_sha256": data_sha256,
        "training_authorized_for_capability_claim": True,
        "deployment_eligible": False,
        "training_scope": manifest["training_scope"],
        "dataset_version": manifest["dataset_version"],
        "annotator_count": manifest["annotator_count"],
        "source_record_count": len(sources),
        "authorization_ref": manifest["authorization_ref"],
        "limitations": [
            "Manifest assertions are caller-supplied and are not identity- or license-provider authenticated by this loader.",
            "A trained checkpoint still requires untouched, independently adjudicated capability evaluation before any capability claim or deployment.",
        ],
    }



def validate_semantic_sft_authorization(
    data_path: str | Path, *, data_sha256: str,
    manifest_path: str | Path | None,
    authorize_reviewed_data: bool = False,
    allow_synthetic_smoke: bool = False,
) -> dict[str, Any]:
    """Validate a caller-supplied, hash-bound SFT authorization manifest.

    This checks governance assertions but does not authenticate reviewer
    identities or external license providers; those references require audit.
    """
    if authorize_reviewed_data == allow_synthetic_smoke:
        raise ValueError("choose exactly one authorization mode: reviewed data or synthetic smoke")
    source = Path(data_path)
    manifest_file = Path(manifest_path) if manifest_path else source.parent / "manifest.json"
    if not manifest_file.is_file():
        raise ValueError("semantic SFT authorization manifest does not exist")
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("semantic SFT authorization manifest is unreadable or invalid JSON") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") not in {
        "adgi-native-semantic-sft-corpus-v2", "adgi-semantic-sft-authorization-v1"
    }:
        raise ValueError("unsupported semantic SFT authorization manifest schema")
    files = manifest.get("files")
    entry = files.get(source.name) if isinstance(files, dict) else None
    if not isinstance(entry, dict) or entry.get("sha256") != data_sha256:
        raise ValueError("semantic SFT data digest does not match the authorization manifest")
    manifest_digest = hashlib.sha256(json.dumps(
        manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    if allow_synthetic_smoke:
        if manifest.get("label_provenance") != "synthetic_templates_not_human_annotated":
            raise ValueError("synthetic smoke mode requires explicitly synthetic, non-human labels")
        if manifest.get("purpose") != "pipeline and bounded semantic-frame task smoke data only":
            raise ValueError("synthetic corpus purpose is not approved for smoke-only training")
        return {
            "mode": "synthetic_smoke_only", "manifest_sha256": manifest_digest,
            "data_sha256": data_sha256, "training_authorized_for_capability_claim": False,
            "deployment_eligible": False, "limitations": list(manifest.get("limitations") or []),
        }
    if manifest.get("authorization_status") != "approved_for_training":
        raise ValueError("reviewed dataset manifest must declare approved_for_training")
    if manifest.get("label_provenance") != "human_adjudicated":
        raise ValueError("reviewed training requires human_adjudicated labels")
    count = manifest.get("annotator_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 2:
        raise ValueError("reviewed training requires at least two annotators")
    for key in ("dataset_version", "training_scope"):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise ValueError(f"reviewed manifest requires non-empty {key}")
    sources = manifest.get("source_records")
    if not isinstance(sources, list) or not sources:
        raise ValueError("reviewed training requires source_records with license provenance")
    for i, record in enumerate(sources):
        if not isinstance(record, dict):
            raise ValueError(f"source_records[{i}] must be an object")
        for key in ("source_ref", "license_ref"):
            if not isinstance(record.get(key), str) or not record[key].strip():
                raise ValueError(f"source_records[{i}].{key} is required")
        if record.get("license_status") != "approved":
            raise ValueError(f"source_records[{i}] license is not approved")
    for key in ("expert_review", "independent_verification"):
        gate = manifest.get(key)
        if not isinstance(gate, dict) or gate.get("status") != "passed":
            raise ValueError(f"reviewed training requires {key}.status=passed")
        if not isinstance(gate.get("review_ref"), str) or not gate["review_ref"].strip():
            raise ValueError(f"reviewed training requires {key}.review_ref")
    if not isinstance(manifest.get("authorization_ref"), str) or not manifest["authorization_ref"].strip():
        raise ValueError("reviewed training requires authorization_ref")
    return {
        "mode": "reviewed_training", "manifest_sha256": manifest_digest,
        "data_sha256": data_sha256, "training_authorized_for_capability_claim": True,
        "deployment_eligible": False, "training_scope": manifest["training_scope"],
        "dataset_version": manifest["dataset_version"], "annotator_count": count,
        "source_record_count": len(sources), "authorization_ref": manifest["authorization_ref"],
        "limitations": ["Manifest assertions are caller-supplied, not identity/license-provider authenticated.",
                        "A trained checkpoint still requires untouched, independently adjudicated capability evaluation."],
    }


def load_semantic_sft_jsonl(path: str | Path) -> list[SemanticSFTExample]:
    source = Path(path)
    if not source.is_file() or source.suffix.lower() != ".jsonl":
        raise ValueError("semantic SFT source must be an existing .jsonl file")
    examples = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{line_number}: invalid JSON") from exc
        examples.append(_validate_example(record, str(source), line_number))
    if not examples:
        raise ValueError("semantic SFT dataset is empty")
    ids = [item.example_id for item in examples]
    if len(set(ids)) != len(ids):
        raise ValueError("semantic SFT example IDs must be unique")
    return examples


def split_semantic_sft_examples(
    examples: Sequence[SemanticSFTExample],
    *,
    validation_fraction: float = 0.2,
    seed: int = 17,
) -> tuple[list[SemanticSFTExample], list[SemanticSFTExample]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    groups: dict[str, list[SemanticSFTExample]] = {}
    for example in examples:
        groups.setdefault(example.group_id, []).append(example)
    if len(groups) < 2:
        raise ValueError("at least two independent scenario groups are required")
    ranked = sorted(
        groups,
        key=lambda group: hashlib.sha256(f"{seed}\0{group}".encode("utf-8")).digest(),
    )
    count = max(1, min(len(ranked) - 1, round(len(ranked) * validation_fraction)))
    validation_groups = set(ranked[:count])
    train = [item for item in examples if item.group_id not in validation_groups]
    validation = [item for item in examples if item.group_id in validation_groups]
    if {item.group_id for item in train} & {item.group_id for item in validation}:
        raise AssertionError("scenario group leakage across SFT split")
    return train, validation


def _prompt(example: SemanticSFTExample) -> str:
    return build_semantic_frame_prompt(
        example.text, example.context, version=SEMANTIC_FRAME_PROMPT_V2
    )


if torch is not None:
    class SemanticSFTDataset(Dataset):
        """Causal LM examples whose loss is applied only to target semantic-frame tokens."""

        def __init__(
            self,
            examples: Sequence[SemanticSFTExample],
            *,
            tokenizer: Any | None = None,
            max_seq_len: int = 1024,
        ) -> None:
            if max_seq_len < 16:
                raise ValueError("max_seq_len must be at least 16")
            self.tokenizer = tokenizer or ByteTokenizer()
            self.max_seq_len = max_seq_len
            self.rows = []
            for example in examples:
                prompt_ids = self.tokenizer.encode(_prompt(example), add_bos=True)
                target_text = json.dumps(
                    dict(example.target), ensure_ascii=False,
                    separators=(",", ":"), allow_nan=False,
                )
                target_ids = self.tokenizer.encode(target_text, add_bos=False, add_eos=True)
                if len(prompt_ids) + len(target_ids) > max_seq_len:
                    raise ValueError(
                        f"example {example.example_id} exceeds max_seq_len; "
                        "shorten utterance/context or increase model context"
                    )
                input_ids = prompt_ids + target_ids
                labels = [-100] * len(prompt_ids) + target_ids
                if not target_ids:
                    raise ValueError(f"example {example.example_id} has an empty target")
                self.rows.append({
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                    "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
                })
            if not self.rows:
                raise ValueError("semantic SFT training examples must not be empty")

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]


    def collate_semantic_sft(samples, *, pad_token_id: int = ByteTokenizer.PAD):
        if not samples:
            raise ValueError("cannot collate an empty SFT batch")
        width = max(int(row["input_ids"].numel()) for row in samples)
        batch_size = len(samples)
        input_ids = torch.full((batch_size, width), pad_token_id, dtype=torch.long)
        labels = torch.full((batch_size, width), -100, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, width), dtype=torch.long)
        for index, row in enumerate(samples):
            length = int(row["input_ids"].numel())
            input_ids[index, :length] = row["input_ids"]
            labels[index, :length] = row["labels"]
            attention_mask[index, :length] = 1
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }
else:
    class SemanticSFTDataset:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is required for semantic SFT") from _TORCH_IMPORT_ERROR

    def collate_semantic_sft(*args, **kwargs):
        raise RuntimeError("PyTorch is required for semantic SFT") from _TORCH_IMPORT_ERROR
