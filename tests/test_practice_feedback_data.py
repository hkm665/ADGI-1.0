import json
import tempfile
import unittest
from pathlib import Path

from adgi.native_transformer import ByteTokenizer, NativeTransformerConfig, build_model
from adgi.native_training import _count_valid_next_token_targets, _prepare_batch
from adgi.native_training import NativeTrainingConfig, train_native_transformer
from adgi.practice_feedback_data import (
    PracticeEpisode, PracticeFeedbackDataset, collate_practice_feedback, load_practice_episodes_jsonl,
)


class TinyTokenizer:
    BOS = 1
    EOS = 2
    PAD = 0

    def encode(self, text, add_bos=False, add_eos=False):
        ids = [3 + (ord(c) % 200) for c in text]
        if add_bos:
            ids.insert(0, self.BOS)
        if add_eos:
            ids.append(self.EOS)
        return ids


def episode(**overrides):
    values = dict(
        episode_id="ep-1",
        scenario_id="scenario-1",
        language="en",
        prompt_turns=(("user", "What is 2+2?"),),
        initial_attempt="5",
        feedback="Check the addition carefully.",
        corrected_answer="4",
        feedback_source="deterministic-arithmetic-validator",
        feedback_version="v1",
    )
    values.update(overrides)
    return PracticeEpisode(**values)


class PracticeFeedbackDatasetTests(unittest.TestCase):
    def test_only_corrected_answer_and_eos_are_supervised(self):
        item = episode()
        tokenizer = TinyTokenizer()
        dataset = PracticeFeedbackDataset([item], tokenizer=tokenizer, max_seq_len=256)
        row = dataset[0]
        ids = row["input_ids"].tolist()
        labels = row["labels"].tolist()
        expected = tokenizer.encode(item.corrected_answer) + [tokenizer.EOS]
        self.assertEqual([x for x in labels if x != -100], expected)
        self.assertEqual(labels[-len(expected):], expected)
        self.assertTrue(all(x == -100 for x in labels[:-len(expected)]))
        self.assertNotEqual(ids, labels)
        self.assertEqual(dataset.stats["supervised_corrected_tokens"], len(expected))
        self.assertGreater(dataset.stats["masked_attempt_tokens"], 0)
        self.assertGreater(dataset.stats["masked_feedback_tokens"], 0)

    def test_prompt_and_practice_segments_use_real_newlines(self):
        tokenizer = TinyTokenizer()
        item = episode()
        row = PracticeFeedbackDataset([item], tokenizer=tokenizer, max_seq_len=256)[0]
        ids = row["input_ids"].tolist()
        expected_prefix = tokenizer.encode("\nuser: What is 2+2?", add_bos=False)
        self.assertEqual(ids[1:1 + len(expected_prefix)], expected_prefix)

    def test_context_truncation_preserves_full_corrected_target(self):
        item = episode(prompt_turns=(("user", "x" * 100),))
        tokenizer = TinyTokenizer()
        dataset = PracticeFeedbackDataset([item], tokenizer=tokenizer, max_seq_len=80)
        row = dataset[0]
        expected = tokenizer.encode(item.corrected_answer) + [tokenizer.EOS]
        self.assertEqual(row["labels"].tolist()[-len(expected):], expected)
        self.assertEqual(int((row["labels"] != -100).sum()), len(expected))
        self.assertLessEqual(row["input_ids"].numel(), 80)
        self.assertEqual(dataset.stats["truncated_episodes"], 1)


    def test_practice_context_truncation_keeps_all_targets_masked_and_counters_exact(self):
        item = episode(
            initial_attempt="wrong " * 30,
            feedback="review " * 30,
            corrected_answer="right",
        )
        dataset = PracticeFeedbackDataset([item], tokenizer=TinyTokenizer(), max_seq_len=64)
        row = dataset[0]
        labels = row["labels"].tolist()
        expected = TinyTokenizer().encode("right") + [TinyTokenizer.EOS]
        self.assertEqual(labels[-len(expected):], expected)
        self.assertTrue(all(x == -100 for x in labels[:-len(expected)]))
        self.assertLessEqual(row["input_ids"].numel(), 64)
        self.assertEqual(
            dataset.stats["masked_attempt_tokens"] + dataset.stats["masked_feedback_tokens"]
            + len(TinyTokenizer().encode("\nassistant: ")),
            sum(x == -100 for x in labels) - 1,
        )

    def test_collator_pads_rows_and_masks_padding_labels(self):
        dataset = PracticeFeedbackDataset(
            [episode(), episode(episode_id="ep-2", corrected_answer="longer answer")],
            tokenizer=TinyTokenizer(),
            max_seq_len=256,
        )
        batch = collate_practice_feedback([dataset[0], dataset[1]], pad_token_id=TinyTokenizer.PAD)
        self.assertEqual(batch["input_ids"].shape, batch["labels"].shape)
        self.assertEqual(batch["input_ids"].shape, batch["attention_mask"].shape)
        for index, row in enumerate(dataset.rows):
            length = row["input_ids"].numel()
            self.assertTrue((batch["labels"][index, length:] == -100).all())
            self.assertTrue((batch["attention_mask"][index, length:] == 0).all())
            self.assertTrue((batch["input_ids"][index, length:] == TinyTokenizer.PAD).all())

    def test_real_transformer_forward_backward_smoke(self):
        import torch

        tokenizer = ByteTokenizer()
        episodes = [
            episode(),
            episode(episode_id="ep-long", corrected_answer="The corrected answer is four."),
        ]
        dataset = PracticeFeedbackDataset(episodes, tokenizer=tokenizer, max_seq_len=128)
        batch = collate_practice_feedback(dataset.rows, pad_token_id=tokenizer.PAD)
        prepared = _prepare_batch(batch, torch.device("cpu"))
        config = NativeTransformerConfig(
            vocab_size=tokenizer.vocab_size, d_model=16, n_layers=1,
            n_heads=4, n_kv_heads=2, d_ff=32, max_seq_len=128,
        )
        model = build_model(config)
        output = model(**prepared)
        self.assertTrue(torch.isfinite(output["loss"]).item())
        expected_targets = int((prepared["labels"][:, 1:] != -100).sum().item())
        self.assertEqual(_count_valid_next_token_targets(prepared), expected_targets)
        self.assertEqual(expected_targets, sum(
            len(tokenizer.encode(ep.corrected_answer, add_bos=False)) + 1 for ep in episodes
        ))
        output["loss"].backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(grad).all().item() for grad in grads))

        train_model = build_model(config)
        train_result = train_native_transformer(
            train_model,
            [batch],
            config=NativeTrainingConfig(epochs=1),
            device=torch.device("cpu"),
        )
        self.assertEqual(train_result["global_step"], 1)
        self.assertEqual(train_result["completed_epochs"], 1)
        self.assertEqual(train_result["history"][0]["target_tokens"], expected_targets)

    def test_collator_rejects_empty_batch(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            collate_practice_feedback([])

    def test_rejects_empty_feedback_and_non_user_final_prompt(self):
        with self.assertRaisesRegex(ValueError, "feedback"):
            episode(feedback="").validate()
        with self.assertRaisesRegex(ValueError, "end with a user"):
            episode(prompt_turns=(("assistant", "prior"),)).validate()
        with self.assertRaisesRegex(ValueError, "alternate"):
            episode(prompt_turns=(("user", "first"), ("user", "second"))).validate()

    def test_jsonl_loader_validates_and_rejects_duplicate_ids(self):
        row = {
            "episode_id": "ep-1", "scenario_id": "scenario-1", "language": "en",
            "prompt_turns": [{"role": "user", "content": "Question?"}],
            "initial_attempt": "wrong", "feedback": "Try again",
            "corrected_answer": "right", "feedback_source": "human-review",
            "feedback_version": "rubric-v1",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episodes.jsonl"
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                load_practice_episodes_jsonl(path)

    def test_rejects_malformed_prompt_turn_shape_without_index_error(self):
        with self.assertRaisesRegex(ValueError, "exactly role and content"):
            episode(prompt_turns=((),)).validate()

    def test_jsonl_loader_reports_physical_line_for_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episodes.jsonl"
            path.write_text("\n{invalid json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r":2: invalid JSON"):
                load_practice_episodes_jsonl(path)

    def test_jsonl_loader_reads_valid_episode(self):
        row = {
            "episode_id": "ep-1", "scenario_id": "scenario-1", "language": "en",
            "prompt_turns": [{"role": "user", "content": "Question?"}],
            "initial_attempt": "wrong", "feedback": "Try again",
            "corrected_answer": "right", "feedback_source": "human-review",
            "feedback_version": "rubric-v1",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "episodes.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            loaded = load_practice_episodes_jsonl(path)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].corrected_answer, "right")


if __name__ == "__main__":
    unittest.main()
