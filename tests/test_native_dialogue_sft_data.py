import json
import tempfile
import unittest
from pathlib import Path

from adgi.native_dialogue_sft_data import iter_assistant_examples, load_dialogue_jsonl, split_tree_ids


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

    def test_short_target_longer_than_half_window_is_retained(self):
        from adgi.native_dialogue_sft_data import DialogueExample, DialogueSFTDataset
        examples = [
            DialogueExample("valid", "tree-valid", "en", (("user", "hi"), ("assistant", "x" * 40))),
            DialogueExample("too-long", "tree-long", "en", (("user", "hi"), ("assistant", "y" * 60))),
        ]
        dataset = DialogueSFTDataset(examples, tokenizer=self.FixedLengthTokenizer(), max_seq_len=64)
        self.assertEqual(len(dataset), 4)  # one intact short row plus three continuation chunks
        self.assertEqual(dataset.dropped_long_target_count, 0)
        self.assertEqual(dataset.segmented_target_count, 1)
        row = dataset[0]
        self.assertLessEqual(row["input_ids"].numel(), 64)
        supervised = int((row["labels"] != -100).sum().item())
        self.assertGreater(supervised, 32)
        self.assertEqual(supervised, 41)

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

    def test_continuation_prefix_preserves_user_question_and_prior_target_suffix(self):
        from adgi.native_dialogue_sft_data import DialogueExample, DialogueSFTDataset
        tokenizer = self.FixedLengthTokenizer()
        target = "0123456789" * 12
        example = DialogueExample("long", "tree-long", "en", (("user", "question"), ("assistant", target)))
        dataset = DialogueSFTDataset([example], tokenizer=tokenizer, max_seq_len=64)
        marker = tokenizer.encode("\nassistant:", add_bos=False)
        user_header = tokenizer.encode("\nuser: ", add_bos=False)
        user_body = tokenizer.encode("question", add_bos=False)
        second = dataset[1]["input_ids"].tolist()
        self.assertEqual(second[0], tokenizer.BOS)
        self.assertEqual(second[1:1 + len(user_header)], user_header)
        user_start = 1 + len(user_header)
        chunk_size = max(1, (64 - len(marker) - 2) // 2)
        prefix_budget = 64 - 1 - len(marker) - chunk_size
        user_budget = max(len(user_header) + 1, prefix_budget // 2)
        user_keep = min(len(user_body), user_budget - len(user_header))
        kept_user = second[user_start:user_start + user_keep]
        self.assertTrue(kept_user)
        self.assertEqual(kept_user, user_body[-len(kept_user):])
        marker_start = user_start + len(kept_user)
        self.assertEqual(second[marker_start:marker_start + len(marker)], marker)
        first_target = [x for x in dataset[0]["labels"].tolist() if x != -100]
        second_labels = dataset[1]["labels"].tolist()
        masked_prefix = [token for token, label in zip(second, second_labels) if label == -100]
        second_history = masked_prefix[marker_start + len(marker):]
        self.assertTrue(second_history)
        self.assertEqual(second_history, first_target[-len(second_history):])
        self.assertEqual(dataset.continuation_windows_with_user_context, dataset.continuation_window_count)
        self.assertEqual(dataset.user_conditioned_window_count, len(dataset))

    def test_long_user_question_is_truncated_without_losing_user_marker(self):
        from adgi.native_dialogue_sft_data import DialogueExample, DialogueSFTDataset
        tokenizer = self.FixedLengthTokenizer()
        example = DialogueExample("long-user", "tree-long-user", "en", (("user", "Q" * 400), ("assistant", "A" * 90)))
        dataset = DialogueSFTDataset([example], tokenizer=tokenizer, max_seq_len=64)
        user_header = tokenizer.encode("\nuser: ", add_bos=False)
        for row in dataset.rows:
            ids = row["input_ids"].tolist()
            self.assertEqual(ids[0], tokenizer.BOS)
            self.assertEqual(ids[1:1 + len(user_header)], user_header)
            self.assertLessEqual(len(ids), 64)


if __name__ == "__main__":
    unittest.main()
