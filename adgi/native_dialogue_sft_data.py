"""Conversation-tree parsing and assistant-only multi-turn dialogue SFT data."""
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

from .dialogue_prompt import ASSISTANT_MARKER, iter_turn_ids
from .native_transformer import ByteTokenizer


@dataclass(frozen=True)
class DialogueExample:
    example_id: str
    tree_id: str
    language: str
    turns: tuple[tuple[str, str], ...]


def _usable(node: Mapping[str, Any]) -> bool:
    labels = node.get("labels") or {}
    if isinstance(labels, dict):
        pii = labels.get("pii", {})
    elif isinstance(labels, list):
        pii = next((item for item in labels if isinstance(item, dict) and item.get("name") == "pii"), {})
    else:
        pii = {}
    pii_value = pii.get("value", 0) if isinstance(pii, dict) else 0
    return (
        node.get("deleted") is not True
        and node.get("review_result") is not False
        and node.get("synthetic") is not True
        and not (isinstance(pii_value, (int, float)) and pii_value > 0)
        and isinstance(node.get("text"), str)
        and bool(node["text"].strip())
    )


def iter_assistant_examples(tree: Mapping[str, Any]):
    tree_id = tree.get("message_tree_id")
    root = tree.get("prompt")
    if not isinstance(tree_id, str) or not tree_id or not isinstance(root, Mapping):
        raise ValueError("OASST tree requires message_tree_id and prompt object")

    def walk(node, prefix, language, seen):
        mid = node.get("message_id")
        if not isinstance(mid, str) or not mid:
            return
        if mid in seen:
            raise ValueError("cycle detected in OASST message tree")
        if not _usable(node):
            return
        role = node.get("role")
        lang = node.get("lang")
        if role not in ("prompter", "assistant") or not isinstance(lang, str) or not lang:
            return
        if language is not None and lang != language:
            return
        mapped = "user" if role == "prompter" else "assistant"
        if prefix and prefix[-1][0] == mapped:
            return
        current = prefix + ((mapped, node["text"].strip()),)
        if mapped == "assistant" and len(current) >= 2:
            yield DialogueExample(mid, tree_id, lang, current)
        replies = node.get("replies") or []
        if not isinstance(replies, list):
            raise ValueError("OASST replies must be a list")
        for child in replies:
            if isinstance(child, Mapping):
                yield from walk(child, current, lang, seen | {mid})

    yield from walk(root, (), None, frozenset())


def split_tree_ids(tree_ids: Sequence[str], *, validation_fraction=0.1, seed=17):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    unique = sorted(set(tree_ids))
    if len(unique) < 2:
        raise ValueError("at least two conversation trees are required")
    ranked = sorted(unique, key=lambda x: hashlib.sha256(f"{seed}\\0{x}".encode()).digest())
    n = max(1, min(len(ranked) - 1, round(len(ranked) * validation_fraction)))
    val = set(ranked[:n])
    train = set(ranked[n:])
    if train & val:
        raise AssertionError("conversation-tree leakage")
    return train, val


def load_dialogue_jsonl(path):
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"dialogue data file does not exist: {source}")
    out = []
    for line_no, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{line_no}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{source}:{line_no}: expected JSON object")
        turns = row.get("turns")
        if not isinstance(turns, list) or len(turns) < 2:
            raise ValueError(f"{source}:{line_no}: turns must contain user and assistant")
        normalized = []
        for turn in turns:
            if not isinstance(turn, dict) or turn.get("role") not in ("user", "assistant"):
                raise ValueError(f"{source}:{line_no}: invalid turn role")
            if not isinstance(turn.get("content"), str) or not turn["content"].strip():
                raise ValueError(f"{source}:{line_no}: empty turn content")
            normalized.append((turn["role"], turn["content"]))
        if any(a[0] == b[0] for a, b in zip(normalized, normalized[1:])):
            raise ValueError(f"{source}:{line_no}: roles must alternate")
        if normalized[-1][0] != "assistant" or normalized[-2][0] != "user":
            raise ValueError(f"{source}:{line_no}: target must be assistant reply to user")
        if any(not isinstance(row.get(k), str) or not row[k] for k in ("id", "tree_id", "language")):
            raise ValueError(f"{source}:{line_no}: missing id/tree_id/language")
        out.append(DialogueExample(row["id"], row["tree_id"], row["language"], tuple(normalized)))
    ids = [x.example_id for x in out]
    if len(ids) != len(set(ids)):
        raise ValueError("dialogue example IDs must be unique")
    return out


if torch is not None:
    class DialogueSFTDataset(Dataset):
        """Assistant-only causal loss; every supervised window keeps the user turn.

        alpha.90 defect: long replies were split into continuation windows whose
        prefix was ``BOS + assistant marker + prior reply suffix`` only, so 57.7% of
        supervised rows contained no user turn at all and the model learned to emit
        generic text regardless of the question. Continuation windows now always keep
        the user context, and the reply suffix starts exactly where the target begins.
        """

        def __init__(self, examples, *, tokenizer=None, max_seq_len=512, min_context_tokens=24):
            if max_seq_len < 32:
                raise ValueError("max_seq_len must be at least 32")
            if min_context_tokens < 1:
                raise ValueError("min_context_tokens must be positive")
            self.tokenizer = tokenizer or ByteTokenizer()
            self.max_seq_len = max_seq_len
            self.min_context_tokens = min_context_tokens
            self.rows = []
            self.truncated_context_count = 0
            self.dropped_long_target_count = 0
            self.segmented_target_count = 0
            self.original_example_count = len(examples)
            self.target_token_count = 0
            self.supervised_target_token_count = 0
            self.windows_without_user_context = 0

            marker = self.tokenizer.encode(ASSISTANT_MARKER, add_bos=False)
            usable = max_seq_len - 1 - len(marker)
            if usable - min_context_tokens < 2:
                raise ValueError("max_seq_len leaves no room for a supervised target token")
            self.context_budget = min(usable - 2, max(min_context_tokens, usable // 3))
            remaining = usable - self.context_budget
            if remaining < 4:
                raise ValueError("max_seq_len leaves no room for target plus reply history")
            # Reserve one slot for the closing EOS: a window whose body slice is exactly
            # max_target_tokens long still appends EOS, so without this the ids length
            # reaches max_seq_len + 1 on any target whose length is a multiple of the stride.
            budget_after = remaining - 1
            self.max_target_tokens = max(2, (budget_after * 2) // 3)
            self.history_cap = budget_after - self.max_target_tokens
            if self.history_cap < 1:
                raise ValueError("max_seq_len leaves no room for reply continuation history")

            for ex in examples:
                if len(ex.turns) < 2 or ex.turns[-1][0] != "assistant":
                    raise ValueError("dialogue example must end with an assistant reply")
                target_with_eos = self.tokenizer.encode(ex.turns[-1][1], add_bos=False, add_eos=True)
                if not target_with_eos:
                    self.dropped_long_target_count += 1
                    continue
                eos = target_with_eos[-1]
                body = target_with_eos[:-1]
                self.target_token_count += len(body) + 1
                if not body:
                    continue
                context_ids, truncated = self._context_ids(ex.turns[:-1], self.context_budget)
                if truncated:
                    self.truncated_context_count += 1
                if not context_ids:
                    raise AssertionError("dialogue prompt lost the user turn")
                windows = self._reply_windows(body)
                if len(windows) > 1:
                    self.segmented_target_count += 1
                for start in windows:
                    supervised = list(body[start:start + self.max_target_tokens])
                    if start + len(supervised) >= len(body):
                        supervised.append(eos)
                    history = []
                    if start:
                        history = list(body[max(0, start - self.history_cap):start])
                        if not history:
                            raise AssertionError("continuation window lost its reply history")
                    prompt = [self.tokenizer.BOS] + context_ids + marker + history
                    if not context_ids:
                        self.windows_without_user_context += 1
                        raise AssertionError("every supervised window must carry user context")
                    ids = prompt + supervised
                    labels = [-100] * len(prompt) + supervised
                    if len(ids) > max_seq_len:
                        raise AssertionError("dialogue window exceeds max_seq_len")
                    self.rows.append({
                        "input_ids": torch.tensor(ids, dtype=torch.long),
                        "labels": torch.tensor(labels, dtype=torch.long),
                        "attention_mask": torch.ones(len(ids), dtype=torch.long),
                    })
                    self.supervised_target_token_count += len(supervised)

            if self.supervised_target_token_count != self.target_token_count:
                raise AssertionError("assistant target token coverage is not exactly once")
            if self.windows_without_user_context:
                raise AssertionError("dialogue supervision lost user context")
            if not self.rows:
                raise ValueError("no dialogue examples fit configured context length")

        def _reply_windows(self, body):
            stride = self.max_target_tokens
            return [start for start in range(0, len(body), stride)]

        def _context_ids(self, turns, budget):
            """Keep the newest turns that fit; truncate only the nearest turn's head."""
            parts = []
            used = 0
            truncated = False
            role_ids = list(iter_turn_ids(self.tokenizer, turns))
            nearest_index = len(role_ids) - 1
            for index in range(len(role_ids) - 1, -1, -1):
                _role, ids = role_ids[index]
                if used + len(ids) <= budget:
                    parts.insert(0, list(ids))
                    used += len(ids)
                    continue
                remaining = budget - used
                if remaining > 0 and index == nearest_index:
                    parts.insert(0, list(ids)[:remaining])
                    used += remaining
                truncated = True
                break
            return [token for part in parts for token in part], truncated

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]


    def collate_dialogue_sft(samples, *, pad_token_id=ByteTokenizer.PAD):
        if not samples:
            raise ValueError("cannot collate empty dialogue batch")
        width = max(int(x["input_ids"].numel()) for x in samples)
        ids = torch.full((len(samples), width), pad_token_id, dtype=torch.long)
        labels = torch.full((len(samples), width), -100, dtype=torch.long)
        mask = torch.zeros((len(samples), width), dtype=torch.long)
        for i, row in enumerate(samples):
            n = int(row["input_ids"].numel())
            ids[i, :n] = row["input_ids"]
            labels[i, :n] = row["labels"]
            mask[i, :n] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}
else:
    class DialogueSFTDataset:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is required for dialogue SFT") from _TORCH_IMPORT_ERROR

    def collate_dialogue_sft(*args, **kwargs):
        raise RuntimeError("PyTorch is required for dialogue SFT")
