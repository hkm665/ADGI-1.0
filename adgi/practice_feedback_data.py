"""Practice-feedback episodes with corrected-answer-only causal supervision.

The initial attempt and feedback are retained as conditioning context, but never
included in the loss target. This module is an engineering data-path primitive;
it does not claim that practice-derived learning improves model capability.
"""
from __future__ import annotations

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


@dataclass(frozen=True)
class PracticeEpisode:
    episode_id: str
    scenario_id: str
    language: str
    prompt_turns: tuple[tuple[str, str], ...]
    initial_attempt: str
    feedback: str
    corrected_answer: str
    feedback_source: str
    feedback_version: str

    def validate(self) -> None:
        for name in ("episode_id", "scenario_id", "language", "initial_attempt",
                     "feedback", "corrected_answer", "feedback_source", "feedback_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty text")
        if not isinstance(self.prompt_turns, (tuple, list)) or not self.prompt_turns:
            raise ValueError("prompt_turns must be a non-empty sequence")
        normalized_turns = []
        for turn in self.prompt_turns:
            if not isinstance(turn, (tuple, list)) or len(turn) != 2:
                raise ValueError("each prompt turn must contain exactly role and content")
            role, content = turn
            if role not in ("user", "assistant"):
                raise ValueError("prompt turn role must be user or assistant")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("prompt turn content must be non-empty text")
            normalized_turns.append(role)
        if normalized_turns[-1] != "user":
            raise ValueError("prompt_turns must end with a user turn")
        if any(left == right for left, right in zip(normalized_turns, normalized_turns[1:])):
            raise ValueError("prompt turn roles must alternate")


def load_practice_episodes_jsonl(path: str | Path) -> list[PracticeEpisode]:
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"practice episode file does not exist: {source}")
    episodes = []
    with source.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{line_no}: invalid JSON") from exc
            if not isinstance(row, Mapping):
                raise ValueError(f"{source}:{line_no}: expected JSON object")
            turns = row.get("prompt_turns")
            if not isinstance(turns, list):
                raise ValueError(f"{source}:{line_no}: prompt_turns must be a list")
            normalized = []
            for turn in turns:
                if not isinstance(turn, Mapping):
                    raise ValueError(f"{source}:{line_no}: invalid prompt turn")
                normalized.append((turn.get("role"), turn.get("content")))
            try:
                episode = PracticeEpisode(
                    episode_id=row.get("episode_id"),
                    scenario_id=row.get("scenario_id"),
                    language=row.get("language"),
                    prompt_turns=tuple(normalized),
                    initial_attempt=row.get("initial_attempt"),
                    feedback=row.get("feedback"),
                    corrected_answer=row.get("corrected_answer"),
                    feedback_source=row.get("feedback_source"),
                    feedback_version=row.get("feedback_version"),
                )
                episode.validate()
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{source}:{line_no}: {exc}") from exc
            episodes.append(episode)
    ids = [x.episode_id for x in episodes]
    if len(ids) != len(set(ids)):
        raise ValueError("practice episode IDs must be unique")
    return episodes


if torch is not None:
    class PracticeFeedbackDataset(Dataset):
        """Condition on attempt + feedback; supervise only the corrected answer."""

        def __init__(self, episodes: Sequence[PracticeEpisode], *, tokenizer: Any,
                     max_seq_len: int = 1024):
            if max_seq_len < 32:
                raise ValueError("max_seq_len must be at least 32")
            if not callable(getattr(tokenizer, "encode", None)):
                raise TypeError("tokenizer must provide encode")
            self.rows = []
            self.stats = {
                "episode_count": len(episodes),
                "supervised_corrected_tokens": 0,
                "masked_attempt_tokens": 0,
                "masked_feedback_tokens": 0,
                "truncated_episodes": 0,
            }
            for episode in episodes:
                episode.validate()
                prompt_text = "".join(f"\n{role}: {content}" for role, content in episode.prompt_turns)
                attempt_text = f"\nassistant: {episode.initial_attempt}"
                feedback_text = f"\nfeedback: {episode.feedback}"
                correction_prefix = "\nassistant: "
                prompt_ids = tokenizer.encode(prompt_text, add_bos=False)
                attempt_ids = tokenizer.encode(attempt_text, add_bos=False)
                feedback_ids = tokenizer.encode(feedback_text, add_bos=False)
                correction_prefix_ids = tokenizer.encode(correction_prefix, add_bos=False)
                corrected_ids = tokenizer.encode(episode.corrected_answer, add_bos=False)
                if not corrected_ids:
                    raise ValueError(f"episode {episode.episode_id}: corrected answer tokenized to empty")
                eos = getattr(tokenizer, "EOS", None)
                if not isinstance(eos, int):
                    raise ValueError("tokenizer must expose integer EOS token ID")
                corrected_ids = list(corrected_ids) + [eos]
                bos = getattr(tokenizer, "BOS", None)
                prefix = ([bos] if isinstance(bos, int) else []) + list(prompt_ids)
                # Keep segments separate so truncation and audit counters remain exact.
                attempt_segment = list(attempt_ids)
                feedback_segment = list(feedback_ids)
                correction_segment = list(correction_prefix_ids)
                target_budget = max_seq_len - len(corrected_ids)
                if target_budget < 1:
                    raise ValueError(f"episode {episode.episode_id}: corrected answer exceeds max_seq_len")
                full_prefix = prefix + attempt_segment + feedback_segment + correction_segment
                if len(full_prefix) > target_budget:
                    self.stats["truncated_episodes"] += 1
                    overflow = len(full_prefix) - target_budget
                    # Drop oldest dialogue context first, retaining BOS when present.
                    trim_prompt = min(overflow, max(0, len(prefix) - 1))
                    if trim_prompt:
                        prefix = prefix[:1] + prefix[1 + trim_prompt:]
                        overflow -= trim_prompt
                    # Then trim from the oldest practice-context segment. All retained
                    # attempt/feedback tokens remain conditioning-only (label=-100).
                    for segment in (attempt_segment, feedback_segment, correction_segment):
                        if overflow <= 0:
                            break
                        drop = min(overflow, len(segment))
                        del segment[:drop]
                        overflow -= drop
                    full_prefix = prefix + attempt_segment + feedback_segment + correction_segment
                if not full_prefix:
                    raise ValueError(f"episode {episode.episode_id}: truncation removed all context")
                input_ids = full_prefix + corrected_ids
                labels = [-100] * len(full_prefix) + corrected_ids
                if len(input_ids) > max_seq_len:
                    raise AssertionError("practice episode exceeded max_seq_len")
                self.rows.append({
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                    "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
                })
                self.stats["supervised_corrected_tokens"] += len(corrected_ids)
                # Only count retained attempt/feedback tokens; all are masked.
                self.stats["masked_attempt_tokens"] += len(attempt_segment)
                self.stats["masked_feedback_tokens"] += len(feedback_segment)
            if not self.rows:
                raise ValueError("no practice episodes supplied")

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]


    def collate_practice_feedback(samples, *, pad_token_id=0):
        """Right-pad variable-length episode rows; padded labels never contribute to loss."""
        if not samples:
            raise ValueError("cannot collate empty practice-feedback batch")
        width = max(int(row["input_ids"].numel()) for row in samples)
        ids = torch.full((len(samples), width), pad_token_id, dtype=torch.long)
        labels = torch.full((len(samples), width), -100, dtype=torch.long)
        mask = torch.zeros((len(samples), width), dtype=torch.long)
        for index, row in enumerate(samples):
            length = int(row["input_ids"].numel())
            if row["labels"].numel() != length:
                raise ValueError("practice-feedback input_ids and labels must have equal lengths")
            if row.get("attention_mask") is not None and row["attention_mask"].numel() != length:
                raise ValueError("practice-feedback attention_mask must match input_ids")
            ids[index, :length] = row["input_ids"]
            labels[index, :length] = row["labels"]
            mask[index, :length] = row.get("attention_mask", torch.ones(length, dtype=torch.long))
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}
else:
    class PracticeFeedbackDataset:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is required for practice-feedback data") from _TORCH_IMPORT_ERROR

    def collate_practice_feedback(*args, **kwargs):
        raise RuntimeError("PyTorch is required for practice-feedback data")
