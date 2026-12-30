import json
import tempfile
import unittest
from pathlib import Path

import torch

from adgi.native_data import (
    TextDocument,
    TurnAnchoredDialogueDataset,
    build_text_dataloaders,
    collate_turn_anchored_blocks,
)
from adgi.native_transformer import (
    ByteTokenizer, NativeTransformerConfig, build_model,
)
from adgi.native_tokenizer import ByteBPETokenizer
from scripts.audit_turn_anchored_dialogue_dataset import audit_dataset, audit_paths


class TurnAnchoredDialogueDataTests(unittest.TestCase):
    def test_long_answer_chunks_keep_user_prompt_and_mask_conditioning_labels(self):
        answer = "A useful answer continuation. " * 30
        text = "User:\nWhat is two plus two?\n\nAssistant:\n" + answer
        document = TextDocument(
            "turn-1", text, "test",
            assistant_turn_end_offsets=(len(text),),
        )
        tokenizer = ByteTokenizer()
        dataset = TurnAnchoredDialogueDataset(
            [document], tokenizer=tokenizer, max_seq_len=96,
            question_context_tokens=64, answer_history_tokens=8,
        )

        self.assertGreater(len(dataset), 1)
        self.assertEqual(
            sum(dataset.target_token_counts),
            len(tokenizer.encode(answer, add_bos=False, add_eos=False)) + 1,
        )
        self.assertEqual(len(set(dataset.language_labels)), 1)
        self.assertTrue(any(count > 0 for count in dataset.answer_history_token_counts))

        for sample in dataset:
            input_ids = sample["input_ids"]
            labels = sample["labels"]
            first_target = int(torch.nonzero(labels != -100, as_tuple=False)[0].item())
            self.assertGreaterEqual(first_target, 1)
            self.assertTrue(torch.all(labels[:first_target] == -100))
            self.assertTrue(torch.equal(labels[first_target:], input_ids[first_target:]))
            visible = tokenizer.decode(input_ids.tolist(), errors="strict")
            self.assertIn("User:", visible)
            self.assertIn("What is two plus two?", visible)
            self.assertIn("Assistant:", visible)

    def test_head_tail_policy_preserves_long_question_start_end_and_marker(self):
        question = "START-OF-QUESTION " + ("middle-content " * 80) + " END-OF-QUESTION"
        answer = "A concise answer."
        text = f"User:\\n{question}\\n\\nAssistant:\\n{answer}"
        document = TextDocument(
            "long-question", text, "test",
            assistant_turn_end_offsets=(len(text),),
        )
        tokenizer = ByteTokenizer()
        dataset = TurnAnchoredDialogueDataset(
            [document], tokenizer=tokenizer, max_seq_len=256,
            question_context_tokens=96, answer_history_tokens=8,
            question_truncation_strategy="head_tail",
        )
        visible = tokenizer.decode(dataset[0]["input_ids"].tolist(), errors="strict")
        self.assertIn("User:", visible)
        self.assertIn("START-OF-QUESTION", visible)
        self.assertIn("END-OF-QUESTION", visible)
        self.assertIn("[...question truncated...]", visible)
        self.assertNotIn("middle-content " * 40, visible)
        labels = dataset[0]["labels"]
        first_target = int(torch.nonzero(labels != -100, as_tuple=False)[0].item())
        self.assertTrue(torch.all(labels[:first_target] == -100))
        self.assertEqual(
            sum(dataset.target_token_counts),
            len(tokenizer.encode(answer, add_bos=False, add_eos=False)) + 1,
        )

    def test_suffix_policy_remains_default_for_backward_compatibility(self):
        question = "START-OF-QUESTION " + ("middle-content " * 80) + " END-OF-QUESTION"
        text = f"User:\\n{question}\\n\\nAssistant:\\nAnswer."
        document = TextDocument(
            "legacy-suffix", text, "test",
            assistant_turn_end_offsets=(len(text),),
        )
        dataset = TurnAnchoredDialogueDataset(
            [document], tokenizer=ByteTokenizer(), max_seq_len=256,
            question_context_tokens=96, answer_history_tokens=8,
        )
        visible = ByteTokenizer().decode(dataset[0]["input_ids"].tolist(), errors="strict")
        self.assertNotIn("START-OF-QUESTION", visible)
        self.assertIn("END-OF-QUESTION", visible)

    def test_second_turn_context_retains_previous_conversation_history(self):
        first_turn = "User:\nFirst question?\n\nAssistant:\nFirst answer with useful context."
        second_turn = "\n\nUser:\nFollow-up question?\n\nAssistant:\nSecond answer."
        text = first_turn + second_turn
        offsets = (len(first_turn), len(text))
        document = TextDocument(
            "two-turns", text, "test", assistant_turn_end_offsets=offsets
        )
        tokenizer = ByteTokenizer()
        dataset = TurnAnchoredDialogueDataset(
            [document], tokenizer=tokenizer, max_seq_len=160,
            question_context_tokens=128, answer_history_tokens=8,
        )
        second_turn_samples = [
            dataset[index] for index, turn_index in enumerate(dataset.turn_indices)
            if turn_index == 1
        ]
        self.assertTrue(second_turn_samples)
        visible = tokenizer.decode(second_turn_samples[0]["input_ids"].tolist(), errors="strict")
        self.assertIn("First answer with useful context.", visible)
        self.assertIn("Follow-up question?", visible)

    def test_collator_pads_inputs_and_keeps_prefix_labels_masked(self):
        answer = "answer " * 20
        text = "User:\nquestion\n\nAssistant:\n" + answer
        document = TextDocument(
            "collate", text, "test", assistant_turn_end_offsets=(len(text),)
        )
        dataset = TurnAnchoredDialogueDataset(
            [document], tokenizer=ByteTokenizer(), max_seq_len=48,
            question_context_tokens=24, answer_history_tokens=8,
        )
        batch = collate_turn_anchored_blocks([dataset[0], dataset[-1]])
        self.assertEqual(batch["input_ids"].shape, batch["labels"].shape)
        self.assertEqual(batch["attention_mask"].shape, batch["input_ids"].shape)
        self.assertTrue(torch.all(batch["labels"][batch["attention_mask"] == 0] == -100))
        self.assertTrue(torch.any(batch["labels"] == -100))
        self.assertTrue(torch.any(batch["labels"] != -100))

    def test_masked_prefix_labels_produce_assistant_only_model_loss(self):
        text = "User:\nquestion\n\nAssistant:\n" + ("answer " * 20)
        document = TextDocument(
            "model-loss", text, "test", assistant_turn_end_offsets=(len(text),)
        )
        dataset = TurnAnchoredDialogueDataset(
            [document], tokenizer=ByteTokenizer(), max_seq_len=48,
            question_context_tokens=24, answer_history_tokens=8,
        )
        batch = collate_turn_anchored_blocks([dataset[0]])
        model = build_model(NativeTransformerConfig(
            vocab_size=260, d_model=32, n_layers=1, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=48,
        ))
        output = model(**batch)
        expected_targets = int((batch["labels"][:, 1:] != -100).sum().item())
        self.assertEqual(output["loss_token_count"], expected_targets)
        self.assertTrue(torch.isfinite(output["loss"]))

    def test_turn_anchored_audit_matches_every_assistant_target_and_eos(self):
        first = "User:\nFirst question?\n\nAssistant:\nFirst answer."
        second = "\n\nUser:\nFollow-up?\n\nAssistant:\nSecond answer."
        text = first + second
        starts = (
            len("User:\nFirst question?\n\n"),
            len(first) + len("\n\nUser:\nFollow-up?\n\n"),
        )
        ends = (len(first), len(text))
        document = TextDocument(
            "audit-turns", text, "test",
            assistant_turn_end_offsets=ends,
            assistant_turn_start_offsets=starts,
        )
        report = audit_dataset(
            [document], ByteTokenizer(), max_seq_len=64,
            question_context_tokens=32, answer_history_tokens=8,
        )
        self.assertTrue(report["target_sequence_exact_match"])
        self.assertEqual(report["assistant_turns"], 2)
        self.assertEqual(report["eos_targets"], 2)
        self.assertEqual(
            report["assistant_target_tokens"],
            len("First answer.") + len("Second answer.") + 2,
        )
        self.assertEqual(report["loss_target_policy"], "assistant_response_tokens_and_turn_eos_only")

    def test_turn_anchored_audit_paths_loads_checkpoint_and_reproduces_training_split(self):
        rows = []
        for index, question in enumerate(("First question?", "Second question?")):
            text = f"User:\n{question}\n\nAssistant:\nAnswer {index}."
            start = len(f"User:\n{question}\n\n")
            rows.append({
                "id": f"doc-{index}",
                "text": text,
                "assistant_turn_start_offsets": [start],
                "assistant_turn_end_offsets": [len(text)],
            })
        tokenizer = ByteBPETokenizer.train(
            ["First question Answer one", "Second question Answer two"],
            vocab_size=280,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "documents.jsonl"
            source.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            checkpoint = root / "checkpoint.pt"
            torch.save({"tokenizer_metadata": tokenizer.to_metadata()}, checkpoint)
            report = audit_paths(
                source, checkpoint, max_seq_len=64,
                question_context_tokens=32, answer_history_tokens=8,
                validation_fraction=0.5, seed=17,
            )
        self.assertTrue(report["target_sequence_exact_match"])
        self.assertTrue(report["target_count_matches_dataset"])
        self.assertEqual(report["assistant_turns"], 1)
        self.assertEqual(report["eos_targets"], 1)
        self.assertEqual(report["split"]["source_documents"], 2)
        self.assertEqual(report["split"]["training_documents"], 1)
        self.assertEqual(len(report["train_document_ids_sha256"]), 64)

    def test_context_budgets_must_leave_room_for_a_target(self):
        text = "User:\nquestion\n\nAssistant:\nanswer"
        document = TextDocument(
            "budget", text, "test", assistant_turn_end_offsets=(len(text),)
        )
        with self.assertRaisesRegex(ValueError, "smaller than max_seq_len"):
            TurnAnchoredDialogueDataset(
                [document], tokenizer=ByteTokenizer(), max_seq_len=32,
                question_context_tokens=24, answer_history_tokens=8,
            )

    def test_turn_anchored_dataset_rejects_documents_without_turn_offsets(self):
        document = TextDocument("legacy", "plain text without turn markers", "test")
        with self.assertRaisesRegex(ValueError, "requires assistant turn offsets"):
            TurnAnchoredDialogueDataset(
                [document], tokenizer=ByteTokenizer(), max_seq_len=128,
            )

    def test_text_dataloader_exposes_turn_anchored_mode_in_manifest(self):
        first = "User:\nWhat is A?\n\nAssistant:\nA is the first answer."
        second = "User:\nWhat is B?\n\nAssistant:\nB is the second answer."
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "documents.jsonl"
            rows = [
                {"id": "a", "text": first, "assistant_turn_end_offsets": [len(first)]},
                {"id": "b", "text": second, "assistant_turn_end_offsets": [len(second)]},
            ]
            source.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            train_loader, validation_loader, manifest = build_text_dataloaders(
                source, batch_size=1, max_seq_len=64, validation_fraction=0.5,
                seed=17, tokenizer=ByteTokenizer(),
                dialogue_windowing="turn_anchored",
                question_context_tokens=32, answer_history_tokens=8,
            )
            self.assertEqual(manifest["dialogue_windowing"], "turn_anchored")
            self.assertEqual(manifest["question_context_tokens"], 32)
            self.assertEqual(manifest["answer_history_tokens"], 8)
            batch = next(iter(train_loader))
            self.assertIn("labels", batch)
            self.assertTrue(torch.any(batch["labels"] == -100))
            validation_batch = next(iter(validation_loader))
            self.assertTrue(torch.any(validation_batch["labels"] != -100))


if __name__ == "__main__":
    unittest.main()
