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



def format_dialogue_context(turns):
    """Serialize dialogue context identically for training and inference."""
    return "".join(f"\n{role}: {content}" for role, content in turns)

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
        """Assistant-only loss with user-conditioned, bounded continuation windows."""

        def __init__(self, examples, *, tokenizer=None, max_seq_len=512):
            if max_seq_len < 32:
                raise ValueError("max_seq_len must be at least 32")
            self.tokenizer = tokenizer or ByteTokenizer()
            self.max_seq_len = max_seq_len
            self.rows = []
            self.truncated_context_count = 0
            self.dropped_long_target_count = 0
            self.segmented_target_count = 0
            self.original_example_count = len(examples)
            self.target_token_count = 0
            self.supervised_target_token_count = 0
            self.continuation_window_count = 0
            self.continuation_windows_with_user_context = 0
            self.user_conditioned_window_count = 0
            marker = self.tokenizer.encode("\nassistant:", add_bos=False)
            max_target_tokens = max_seq_len - len(marker) - 2
            continuation_chunk_size = max(1, max_target_tokens // 2)

            def encode_turn(role, content, budget):
                header = self.tokenizer.encode(f"\n{role}: ", add_bos=False)
                body = self.tokenizer.encode(content, add_bos=False)
                if budget < len(header) + 1 or not body:
                    return None
                keep = min(len(body), budget - len(header))
                return header + body[-keep:]

            def initial_context(turns, budget):
                if not turns or turns[-1][0] != "user":
                    raise ValueError("every assistant target must retain a preceding user turn")
                latest_user = encode_turn("user", turns[-1][1], budget)
                if latest_user is None:
                    raise ValueError("context budget cannot preserve a user marker and query token")
                reverse_parts = [latest_user]
                used = len(latest_user)
                for role, content in reversed(turns[:-1]):
                    remaining = budget - used
                    if remaining <= 0:
                        break
                    full = self.tokenizer.encode(f"\n{role}: {content}", add_bos=False)
                    part = encode_turn(role, content, remaining)
                    if part is None:
                        break
                    reverse_parts.append(part)
                    used += len(part)
                    if len(part) < len(full):
                        break
                return list(reversed(reverse_parts))

            for ex in examples:
                if len(ex.turns) < 2 or ex.turns[-2][0] != "user" or ex.turns[-1][0] != "assistant":
                    raise ValueError("assistant target must immediately follow a user turn")
                target_with_eos = self.tokenizer.encode(ex.turns[-1][1], add_bos=False, add_eos=True)
                if not target_with_eos:
                    self.dropped_long_target_count += 1
                    continue
                eos = target_with_eos[-1]
                target_body = target_with_eos[:-1]
                self.target_token_count += len(target_body) + 1
                is_segmented = len(target_with_eos) > max_target_tokens
                if is_segmented:
                    self.segmented_target_count += 1
                    chunks = [
                        target_body[start:start + continuation_chunk_size]
                        for start in range(0, len(target_body), continuation_chunk_size)
                    ]
                else:
                    chunks = [target_body]

                previous_target_tokens = []
                for chunk_index, chunk in enumerate(chunks):
                    final_chunk = chunk_index == len(chunks) - 1
                    supervised = list(chunk)
                    if final_chunk:
                        supervised.append(eos)
                    prefix_budget = max_seq_len - 1 - len(marker) - len(supervised)
                    if prefix_budget < 1:
                        raise AssertionError("target chunk leaves no room for a conditioned prefix")

                    prompt = [self.tokenizer.BOS]
                    if chunk_index == 0:
                        context_parts = initial_context(ex.turns[:-1], prefix_budget)
                        for part in context_parts:
                            prompt.extend(part)
                    else:
                        # Keep the original user condition in every continuation window.
                        user_header = self.tokenizer.encode("\nuser: ", add_bos=False)
                        user_body = self.tokenizer.encode(ex.turns[-2][1], add_bos=False)
                        minimum_user_budget = len(user_header) + 1
                        if prefix_budget < minimum_user_budget or not user_body:
                            raise ValueError("continuation window cannot preserve user question")
                        user_budget = min(
                            len(user_header) + len(user_body),
                            max(minimum_user_budget, prefix_budget // 2),
                        )
                        user_part = user_header + user_body[-(user_budget - len(user_header)):]
                        prompt.extend(user_part)
                        history_budget = prefix_budget - len(user_part)
                        history = previous_target_tokens[-history_budget:] if history_budget > 0 else []
                        self.continuation_window_count += 1
                        self.continuation_windows_with_user_context += 1
                        prompt.extend(marker)
                        prompt.extend(history)
                    if chunk_index == 0:
                        prompt.extend(marker)
                    ids = prompt + supervised
                    labels = [-100] * len(prompt) + supervised
                    if len(ids) > max_seq_len:
                        raise AssertionError("dialogue continuation window exceeds max_seq_len")
                    if chunk_index == 0:
                        # initial_context always includes the complete user header and
                        # at least one query token; continuation windows do likewise.
                        self.user_conditioned_window_count += 1
                    else:
                        self.user_conditioned_window_count += 1
                    self.rows.append({
                        "input_ids": torch.tensor(ids, dtype=torch.long),
                        "labels": torch.tensor(labels, dtype=torch.long),
                        "attention_mask": torch.ones(len(ids), dtype=torch.long),
                    })
                    self.supervised_target_token_count += len(supervised)
                    previous_target_tokens.extend(chunk)

            if self.continuation_windows_with_user_context != self.continuation_window_count:
                raise AssertionError("a continuation window is missing its original user condition")
            if self.user_conditioned_window_count != len(self.rows):
                raise AssertionError("every dialogue window must retain user conditioning")
            if self.supervised_target_token_count != self.target_token_count:
                raise AssertionError("assistant target token coverage is not exactly once")
            if not self.rows:
                raise ValueError("no dialogue examples fit configured context length")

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
