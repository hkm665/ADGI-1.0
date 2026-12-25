import json
import tempfile
import unittest
from pathlib import Path

from adgi.native_dialogue_sft_data import iter_assistant_examples, load_dialogue_jsonl, split_tree_ids
from adgi.dialogue_prompt import ASSISTANT_MARKER, render_prompt


def node(mid, role, text, replies=None, **extra):
    return {"message_id": mid, "role": role, "text": text, "lang": "en", "replies": replies or [], **extra}


class DialogueTreeTests(unittest.TestCase):
    def test_branch_paths(self):
        tree = {"message_tree_id": "t", "prompt": node("u1", "prompter", "hello", [
            node("a1", "assistant", "hi", [node("u2", "prompter", "why", [node("a2", "assistant", "because")])]),
            node("a3", "assistant", "hey"),
        ])}
        rows = list(iter_assistant_examples(tree))
        self.assertEqual([x.example_id for x in rows], ["a1", "a2", "a3"])
        self.assertEqual(rows[1].turns, (("user", "hello"), ("assistant", "hi"), ("user", "why"), ("assistant", "because")))

    def test_rejects_deleted_reviewed_or_synthetic(self):
        tree = {"message_tree_id": "t", "prompt": node("u", "prompter", "hello", [
            node("a1", "assistant", "bad", review_result=False),
            node("a2", "assistant", "synthetic", synthetic=True),
            node("a3", "assistant", "good", review_result=True),
        ])}
        self.assertEqual([x.example_id for x in iter_assistant_examples(tree)], ["a3"])

    def test_split_is_deterministic_and_disjoint(self):
        a, b = split_tree_ids([str(i) for i in range(20)], seed=9)
        self.assertFalse(a & b)
        self.assertEqual((a, b), split_tree_ids([str(i) for i in range(20)], seed=9))

    def test_loader_rejects_adjacent_same_roles(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jsonl"
            p.write_text(json.dumps({"id": "x", "tree_id": "t", "language": "en", "turns": [
                {"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"},
                {"role": "assistant", "content": "again"},
            ]}) + "\n")
            with self.assertRaisesRegex(ValueError, "alternate"):
                load_dialogue_jsonl(p)


class DialogueDatasetLengthBudgetTests(unittest.TestCase):
    class FixedLengthTokenizer:
        BOS = 1
        PAD = 0
        EOS = 2

        def encode(self, text, add_bos=False, add_eos=False):
            ids = [3 + (ord(char) % 200) for char in text]
            if add_eos:
                ids.append(self.EOS)
            return ids

    def test_short_and_long_targets_are_segmented_without_dropping_tokens(self):
        from adgi.native_dialogue_sft_data import DialogueExample, DialogueSFTDataset
        examples = [
            DialogueExample("valid", "tree-valid", "en", (("user", "hi"), ("assistant", "x" * 40))),
            DialogueExample("long", "tree-long", "en", (("user", "hi"), ("assistant", "y" * 60))),
        ]
        dataset = DialogueSFTDataset(examples, tokenizer=self.FixedLengthTokenizer(), max_seq_len=64)
        self.assertGreater(len(dataset), 4)
        self.assertEqual(dataset.dropped_long_target_count, 0)
        self.assertEqual(dataset.segmented_target_count, 2)
        self.assertEqual(dataset.supervised_target_token_count, dataset.target_token_count)
        self.assertTrue(all(row["input_ids"].numel() <= 64 for row in dataset.rows))
        self.assertTrue(all(int((row["labels"] != -100).sum().item()) <= dataset.max_target_tokens
                            for row in dataset.rows))

    def test_long_target_is_segmented_with_exact_once_coverage(self):
        from adgi.native_dialogue_sft_data import DialogueExample, DialogueSFTDataset
        tokenizer = self.FixedLengthTokenizer()
        target = "abcdefghijklmnopqrstuvwxyz" * 5
        example = DialogueExample("long", "tree-long", "en", (("user", "question"), ("assistant", target)))
        dataset = DialogueSFTDataset([example], tokenizer=tokenizer, max_seq_len=64)

        self.assertGreater(len(dataset), 1)
        self.assertEqual(dataset.segmented_target_count, 1)
        self.assertEqual(dataset.dropped_long_target_count, 0)
        self.assertEqual(dataset.supervised_target_token_count, dataset.target_token_count)

        supervised = []
        eos_positions = []
        for row in dataset.rows:
            self.assertLessEqual(row["input_ids"].numel(), 64)
            labels = row["labels"].tolist()
            tokens = [token for token in labels if token != -100]
            supervised.extend(tokens)
            if tokenizer.EOS in tokens:
                eos_positions.append(len(supervised) - 1)
        expected = tokenizer.encode(target, add_bos=False, add_eos=True)
        self.assertEqual(supervised, expected)
        self.assertEqual(len(eos_positions), 1)
        self.assertEqual(eos_positions[0], len(expected) - 1)

    def test_continuation_window_retains_user_context_and_contiguous_reply_history(self):
        from adgi.native_dialogue_sft_data import DialogueExample, DialogueSFTDataset
        tokenizer = self.FixedLengthTokenizer()
        target = "0123456789" * 12
        turns = (("user", "question"), ("assistant", target))
        example = DialogueExample("long", "tree-long", "en", turns)
        dataset = DialogueSFTDataset([example], tokenizer=tokenizer, max_seq_len=64)
        context = tokenizer.encode("\nuser: question", add_bos=False)
        marker = tokenizer.encode(ASSISTANT_MARKER, add_bos=False)
        second = dataset[1]["input_ids"].tolist()
        self.assertEqual(second[0], tokenizer.BOS)
        self.assertEqual(second[1:1 + len(context)], context)
        marker_start = 1 + len(context)
        self.assertEqual(second[marker_start:marker_start + len(marker)], marker)
        first_target = [x for x in dataset[0]["labels"].tolist() if x != -100]
        second_labels = dataset[1]["labels"].tolist()
        masked_prefix = [token for token, label in zip(second, second_labels) if label == -100]
        second_prefix = masked_prefix[marker_start + len(marker):]
        self.assertTrue(second_prefix)
        self.assertEqual(second_prefix, first_target[-len(second_prefix):])

    def test_training_prompt_matches_canonical_inference_prompt_tokens(self):
        from adgi.native_dialogue_sft_data import DialogueExample, DialogueSFTDataset
        tokenizer = self.FixedLengthTokenizer()
        turns = (("user", "hello"),)
        example = DialogueExample("short", "tree-short", "en", turns + (("assistant", "world"),))
        dataset = DialogueSFTDataset([example], tokenizer=tokenizer, max_seq_len=64)
        row = dataset[0]
        prefix = [token for token, label in zip(row["input_ids"].tolist(), row["labels"].tolist()) if label == -100]
        canonical = [tokenizer.BOS] + tokenizer.encode(render_prompt(turns), add_bos=False)
        self.assertEqual(prefix, canonical)


    def test_exact_multiple_target_window_reserves_eos_and_respects_max_seq_len(self):
        from adgi.native_dialogue_sft_data import DialogueExample, DialogueSFTDataset
        tokenizer = self.FixedLengthTokenizer()
        example = DialogueExample(
            "exact-multiple", "tree-exact-multiple", "en",
            (("user", "question"), ("assistant", "x" * 34)),
        )
        dataset = DialogueSFTDataset([example], tokenizer=tokenizer, max_seq_len=64)
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.supervised_target_token_count, dataset.target_token_count)
        self.assertTrue(all(row["input_ids"].numel() <= 64 for row in dataset.rows))
        supervised = [
            token for row in dataset.rows for token in row["labels"].tolist() if token != -100
        ]
        self.assertEqual(supervised, tokenizer.encode("x" * 34, add_bos=False, add_eos=True))
        self.assertEqual(supervised.count(tokenizer.EOS), 1)



    def test_long_user_message_preserves_tail_and_training_inference_context_match(self):
        from adgi.native_dialogue_sft_data import DialogueExample, DialogueSFTDataset
        from adgi.dialogue_prompt import bounded_prompt_ids
        tokenizer = self.FixedLengthTokenizer()
        tail = "FINAL-CONSTRAINT-NEEDLE"
        message = ("EARLY-DETAIL-" * 20) + tail
        turns = (("user", message),)
        example = DialogueExample("long-user", "tree-long-user", "en",
                                  turns + (("assistant", "Understood."),))
        dataset = DialogueSFTDataset([example], tokenizer=tokenizer, max_seq_len=128)
        row = dataset[0]
        training_prefix = [token for token, label in zip(
            row["input_ids"].tolist(), row["labels"].tolist()
        ) if label == -100]
        inference_prefix, metadata = bounded_prompt_ids(tokenizer, turns, 128)
        self.assertTrue(metadata["context_truncated"])
        self.assertEqual(training_prefix, inference_prefix)
        marker_ids = tokenizer.encode(ASSISTANT_MARKER, add_bos=False)
        encoded_tail = tokenizer.encode(tail, add_bos=False)
        context_without_marker = inference_prefix[:-len(marker_ids)]
        self.assertEqual(context_without_marker[-len(encoded_tail):], encoded_tail)
        encoded_early = tokenizer.encode("EARLY-DETAIL-" * 5, add_bos=False)
        self.assertNotIn(encoded_early, [
            inference_prefix[i:i + len(encoded_early)]
            for i in range(len(inference_prefix) - len(encoded_early) + 1)
        ])
        self.assertLessEqual(len(inference_prefix), 128)

if __name__ == "__main__":
    unittest.main()
