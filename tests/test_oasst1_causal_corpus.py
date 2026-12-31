import gzip
import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_oasst1_causal_corpus import main, tree_document, usable


def node(mid, role, text, *, lang="en", replies=None, **extra):
    return {
        "message_id": mid, "role": role, "text": text, "lang": lang,
        "replies": replies or [], **extra,
    }


class OASST1CausalCorpusPreparationTests(unittest.TestCase):
    def test_pii_scores_and_unknown_encodings_fail_closed(self):
        for value in (0.1, float("nan"), "0.9", "NaN", "unknown", None):
            with self.subTest(pii_value=value):
                self.assertFalse(usable(node(
                    "pii-positive", "prompter", "must be excluded",
                    labels={"pii": {"value": value}},
                )))
        self.assertFalse(usable(node(
            "pii-missing-value", "prompter", "must be excluded",
            labels={"pii": {}},
        )))
        for value in (0, 0.0, "0", "false", "no", "negative"):
            with self.subTest(pii_value=value):
                self.assertTrue(usable(node(
                    "pii-negative", "prompter", "may be retained",
                    labels={"pii": {"value": value}},
                )))

    def test_malformed_or_conflicting_pii_label_containers_fail_closed(self):
        for labels in (
            "unsupported-container",
            0,
            False,
            [None],
            [{"name": "pii", "value": 0}, {"name": "pii", "value": 1}],
            [{"name": "pii", "value": "negative"}, {"name": "pii", "value": "unknown"}],
        ):
            with self.subTest(labels=labels):
                self.assertFalse(usable(node(
                    "malformed-pii", "prompter", "must be excluded",
                    labels=labels,
                )))

    def test_eligibility_flags_require_boolean_source_types(self):
        for field, rejected_value in (
            ("deleted", 1),
            ("deleted", "true"),
            ("synthetic", 1),
            ("synthetic", "false"),
            ("review_result", 0),
            ("review_result", "false"),
            ("review_result", None),
        ):
            with self.subTest(field=field, value=rejected_value):
                self.assertFalse(usable(node(
                    "malformed-flag", "assistant", "must be excluded",
                    **{field: rejected_value},
                )))

        self.assertFalse(usable(node(
            "deleted-flag", "assistant", "must be excluded", deleted=True,
        )))
        self.assertFalse(usable(node(
            "synthetic-flag", "assistant", "must be excluded", synthetic=True,
        )))
        self.assertFalse(usable(node(
            "review-flag", "assistant", "must be excluded", review_result=False,
        )))
        self.assertTrue(usable(node(
            "valid-flags", "assistant", "may be retained",
            deleted=False, synthetic=False, review_result=True,
        )))
        self.assertTrue(usable(node(
            "missing-flags", "assistant", "may be retained",
        )))

    def test_duplicate_tree_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "duplicate-trees.jsonl.gz"
            duplicate = {
                "message_tree_id": "same-tree",
                "prompt": node("m1", "prompter", "Hello"),
            }
            with gzip.open(archive, "wt", encoding="utf-8") as stream:
                stream.write(json.dumps(duplicate) + "\n")
                stream.write(json.dumps(duplicate) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate OASST1 message_tree_id"):
                main([
                    "--archive", str(archive), "--output-dir", str(root / "out"),
                    "--max-trees", "2",
                ])

    def test_malformed_tree_and_reply_records_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "tree record must be an object"):
            tree_document(["not", "an", "object"])
        for malformed_replies in ("", {}, ["not-an-object"], [None]):
            tree = {
                "message_tree_id": "malformed-replies",
                "prompt": {
                    "message_id": "root", "role": "prompter",
                    "text": "valid root", "lang": "en",
                    "replies": malformed_replies,
                },
            }
            with self.subTest(replies=malformed_replies):
                with self.assertRaisesRegex(ValueError, "non-list replies|non-object reply"):
                    tree_document(tree)
        accepted_none = {
            "message_tree_id": "null-replies",
            "prompt": {"message_id": "root", "role": "prompter", "text": "valid", "lang": "en", "replies": None},
        }
        self.assertIsNone(tree_document(accepted_none))

    def test_cycles_are_rejected_and_unusable_parent_prunes_descendants(self):
        cyclic = node("cycle", "prompter", "root")
        cyclic["replies"] = [node("child", "assistant", "child", replies=[cyclic])]
        with self.assertRaisesRegex(ValueError, "cycle detected"):
            tree_document({"message_tree_id": "cycle-tree", "prompt": cyclic})

        tree = {
            "message_tree_id": "pruned-tree",
            "prompt": node("root", "prompter", "root", replies=[
                node("deleted-parent", "assistant", "deleted", deleted=True, replies=[
                    node("hidden-child", "assistant", "must not leak"),
                ]),
                node("valid-leaf", "assistant", "valid"),
            ]),
        }
        _tree_id, text, _languages, _offsets, _spans = tree_document(tree)
        self.assertIn("valid", text)
        self.assertNotIn("must not leak", text)

    def test_non_target_messages_break_dialogue_continuity(self):
        cases = [
            (
                "unsupported-language-middle",
                node("root", "prompter", "你好", lang="zh", replies=[
                    node("middle-fr", "assistant", "bonjour", lang="fr", replies=[
                        node("tail-en", "assistant", "orphaned English continuation", lang="en"),
                    ]),
                ]),
            ),
            (
                "unsupported-role-middle",
                node("root", "prompter", "Hello", replies=[
                    node("middle-system", "system", "hidden instruction", replies=[
                        node("tail-assistant", "assistant", "orphaned answer"),
                    ]),
                ]),
            ),
        ]
        for tree_id, root in cases:
            with self.subTest(tree_id=tree_id):
                # No valid assistant response remains after pruning the unsupported branch.
                self.assertIsNone(tree_document({"message_tree_id": tree_id, "prompt": root}))

    def test_ineligible_root_prevents_orphaned_descendant_document(self):
        for root in (
            node("root-fr", "prompter", "bonjour", lang="fr", replies=[
                node("child-en", "assistant", "orphaned answer", lang="en"),
            ]),
            node("root-system", "system", "hidden system prompt", replies=[
                node("child-en-2", "assistant", "orphaned answer", lang="en"),
            ]),
        ):
            with self.subTest(root=root["message_id"]):
                self.assertIsNone(tree_document({
                    "message_tree_id": root["message_id"], "prompt": root,
                }))

    def test_branch_selection_only_uses_contiguous_supported_dialogue_paths(self):
        tree = {
            "message_tree_id": "contiguous-branch-selection",
            "prompt": node("root", "prompter", "valid question", replies=[
                node("broken-middle", "assistant", "français", lang="fr", replies=[
                    node("broken-long-tail", "assistant", "orphan A", replies=[
                        node("broken-long-tail-2", "assistant", "orphan B"),
                    ]),
                ]),
                node("valid-answer", "assistant", "valid answer"),
            ]),
        }
        result = tree_document(tree)
        self.assertIsNotNone(result)
        _tree_id, document, _languages, _offsets, _spans = result
        self.assertIn("valid question", document)
        self.assertIn("valid answer", document)
        self.assertNotIn("français", document)
        self.assertNotIn("orphan A", document)
        self.assertNotIn("orphan B", document)


    def test_assistant_turn_offsets_end_each_answer_and_drop_unanswered_tail(self):
        tree = {
            "message_tree_id": "turn-offsets",
            "prompt": node("u1", "prompter", "First question", replies=[
                node("a1", "assistant", "First answer", replies=[
                    node("u2", "prompter", "Follow-up question", replies=[
                        node("a2", "assistant", "Second answer", replies=[
                            node("u3", "prompter", "Unanswered trailing prompt"),
                        ]),
                    ]),
                ]),
            ]),
        }
        result = tree_document(tree)
        self.assertIsNotNone(result)
        _tree_id, document, _languages, offsets, message_spans = result
        self.assertEqual(len(offsets), 2)
        self.assertEqual(offsets[-1], len(document))
        self.assertTrue(document[:offsets[0]].endswith("First answer"))
        self.assertTrue(document[:offsets[1]].endswith("Second answer"))
        self.assertNotIn("Unanswered trailing prompt", document)
        self.assertEqual([span["role"] for span in message_spans],
                         ["User", "Assistant", "User", "Assistant"])
        self.assertEqual(message_spans[0]["body_start"], len("User:\n"))
        self.assertEqual(document[message_spans[0]["body_start"]:message_spans[0]["body_end"]],
                         "First question")
        self.assertEqual(document[message_spans[-1]["body_start"]:message_spans[-1]["body_end"]],
                         "Second answer")
        self.assertEqual(message_spans[-1]["message_end"], offsets[-1])

    def test_emits_one_filtered_document_per_tree_and_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "trees.jsonl.gz"
            trees = [
                {
                    "message_tree_id": "tree-a",
                    "prompt": node("a1", "prompter", "你好", lang="zh", replies=[
                        node("a2", "assistant", "你好！", lang="zh"),
                        node("a3", "assistant", "PII should be removed", lang="en",
                             labels={"pii": {"value": 1}}),
                        node("a4", "assistant", "PII boolean should be removed", lang="en",
                             labels={"pii": True}),
                        node("a5", "assistant", "PII list should be removed", lang="en",
                             labels=[{"name": "pii", "value": True}]),
                    ]),
                },
                {
                    "message_tree_id": "tree-b",
                    "prompt": node("b1", "prompter", "Hello", replies=[
                        node("b2", "assistant", "Hi there"),
                        node("b3", "assistant", "synthetic", synthetic=True),
                        node("b4", "assistant", "deleted", deleted=True),
                        node("b5", "assistant", "rejected", review_result=False),
                        node("b6", "assistant", "non-target language", lang="fr"),
                    ]),
                },
                {
                    "message_tree_id": "tree-c",
                    "prompt": node("c1", "prompter", "Good morning", replies=[
                        node("c2", "assistant", "Good morning to you"),
                    ]),
                },
            ]
            with gzip.open(archive, "wt", encoding="utf-8") as stream:
                for tree in trees:
                    stream.write(json.dumps(tree) + "\n")
            output = root / "prepared"
            self.assertEqual(main([
                "--archive", str(archive), "--output-dir", str(output),
                "--max-trees", "3", "--seed", "3",
            ]), 0)
            rows = [json.loads(line) for line in (output / "documents.jsonl").read_text().splitlines()]
            manifest = json.loads((output / "source-manifest.json").read_text())
            self.assertEqual(len(rows), 3)
            self.assertEqual(len({row["id"] for row in rows}), 3)
            joined = "\n".join(row["text"] for row in rows)
            self.assertIn("你好", joined)
            self.assertIn("Hello", joined)
            self.assertIn("Hi there", joined)
            self.assertNotIn("PII should be removed", joined)
            self.assertNotIn("PII boolean should be removed", joined)
            self.assertNotIn("PII list should be removed", joined)
            self.assertNotIn("synthetic", joined)
            self.assertNotIn("deleted", joined)
            self.assertNotIn("rejected", joined)
            self.assertNotIn("non-target language", joined)
            self.assertEqual(manifest["training_eligibility"], "INTERNAL_RESEARCH_PILOT_ONLY")
            self.assertEqual(manifest["production_training_eligibility"], "NOT_APPROVED")
            self.assertEqual(manifest["filters"]["split_unit"], "whole_conversation_tree")
            self.assertEqual(manifest["selected_tree_counts_by_language"], {"en": 2, "zh": 1})
            self.assertEqual(manifest["selected_assistant_turn_count"], 3)
            self.assertTrue(all(row["assistant_turn_end_offsets"][-1] == len(row["text"]) for row in rows))
            self.assertTrue(all(len(row["message_spans"]) == 2 for row in rows))
            self.assertTrue(all(
                row["text"][span["body_start"]:span["body_end"]]
                for row in rows for span in row["message_spans"]
            ))


if __name__ == "__main__":
    unittest.main()
