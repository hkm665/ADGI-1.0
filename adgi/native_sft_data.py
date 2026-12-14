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
    payload = {
        "utterance": example.text,
        "context": dict(example.context),
    }
    return (
        "Parse the user utterance into a semantic frame. Preserve entities, relations, "
        "negation scope, conditions, time, quantities, coreference and uncertainty. "
        "Do not invent facts or select/execute tools. Return JSON only.\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\nSemantic frame:"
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
