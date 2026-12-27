import gzip
import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_oasst1_causal_corpus import main, message_reuse_stats, tree_document, tree_documents, usable
from adgi.native_data import TextDocument, split_text_documents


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
        self.assertIsNotNone(tree_document(accepted_none))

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
        _tree_id, text, _languages = tree_document(tree)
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
                ("你好", "orphaned English continuation"),
            ),
            (
                "unsupported-role-middle",
                node("root", "prompter", "Hello", replies=[
                    node("middle-system", "system", "hidden instruction", replies=[
                        node("tail-assistant", "assistant", "orphaned answer"),
                    ]),
                ]),
                ("Hello", "orphaned answer"),
            ),
        ]
        for tree_id, root, expected_fragments in cases:
            with self.subTest(tree_id=tree_id):
                result = tree_document({"message_tree_id": tree_id, "prompt": root})
                self.assertIsNotNone(result)
                _id, document, _languages = result
                self.assertIn(expected_fragments[0], document)
                self.assertNotIn(expected_fragments[1], document)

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
        _tree_id, document, _languages = result
        self.assertIn("valid question", document)
        self.assertIn("valid answer", document)
        self.assertNotIn("français", document)
        self.assertNotIn("orphan A", document)
        self.assertNotIn("orphan B", document)


    def test_multiple_valid_branches_are_separate_and_bounded_paths(self):
        tree = {"message_tree_id": "branch-tree",
                "prompt": node("root", "prompter", "Question", replies=[
                    node("answer-a", "assistant", "Answer A"),
                    node("answer-b", "assistant", "Answer B"),
                    node("answer-c", "assistant", "Answer C"),
                ])}
        paths = tree_documents(tree, max_paths=2)
        self.assertEqual(len(paths), 2)
        self.assertIn("User:\n", paths[0][2])
        self.assertIn("\n\nAssistant:", paths[0][2])
        self.assertNotIn(chr(92) + "n", paths[0][2])
        self.assertEqual(len({item[1] for item in paths}), 2)
        self.assertTrue(all("Question" in item[2] for item in paths))
        self.assertFalse(any("Answer A" in item[2] and "Answer B" in item[2] for item in paths))
        self.assertEqual(paths, tree_documents(tree, max_paths=2))


    def test_message_reuse_audit_counts_shared_prefixes(self):
        stats = message_reuse_stats([
            "User:\\nShared question\\n\\nAssistant:\\nAnswer A",
            "User:\\nShared question\\n\\nAssistant:\\nAnswer B",
        ])
        self.assertEqual(stats["message_occurrences"], 4)
        self.assertEqual(stats["unique_normalized_messages"], 3)
        self.assertEqual(stats["reused_message_occurrences"], 1)
        self.assertEqual(stats["max_occurrences_of_one_message"], 2)
        self.assertAlmostEqual(stats["reuse_ratio"], 0.25)

    def test_tree_group_id_keeps_sibling_paths_on_same_split_side(self):
        documents = [
            TextDocument("a-1", "Question A Answer one", "fixture", (), "tree-a"),
            TextDocument("a-2", "Question A Answer two", "fixture", (), "tree-a"),
            TextDocument("b-1", "Question B Answer one", "fixture", (), "tree-b"),
            TextDocument("c-1", "Question C Answer one", "fixture", (), "tree-c"),
            TextDocument("d-1", "Question D Answer one", "fixture", (), "tree-d"),
        ]
        train, validation = split_text_documents(documents, validation_fraction=0.5, seed=19)
        train_groups = {item.group_id for item in train}
        validation_groups = {item.group_id for item in validation}
        self.assertFalse(train_groups & validation_groups)
        self.assertIn("tree-a", train_groups | validation_groups)
        self.assertIn(sum(item.group_id == "tree-a" for item in train), (0, 2))
        self.assertIn(sum(item.group_id == "tree-a" for item in validation), (0, 2))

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
                    "prompt": node("c1", "prompter", "Good morning"),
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
            self.assertEqual(manifest["selected_path_message_counts_by_language"], {"en": 3, "zh": 2})\n            self.assertEqual(manifest["selected_path_message_reuse"]["message_occurrences"], 5)\n            self.assertEqual(manifest["selected_path_message_reuse"]["unique_normalized_messages"], 5)\n            self.assertEqual(manifest["selected_path_message_reuse"]["reuse_ratio"], 0.0)
            self.assertNotIn("selected_message_counts_by_language", manifest)


if __name__ == "__main__":
    unittest.main()
