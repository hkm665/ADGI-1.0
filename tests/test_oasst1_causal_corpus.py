import gzip
import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_oasst1_causal_corpus import main, usable


def node(mid, role, text, *, lang="en", replies=None, **extra):
    return {
        "message_id": mid, "role": role, "text": text, "lang": lang,
        "replies": replies or [], **extra,
    }


class OASST1CausalCorpusPreparationTests(unittest.TestCase):
    def test_pii_labels_in_supported_shapes_fail_closed(self):
        self.assertFalse(usable(node("p1", "assistant", "private", labels={"pii": {"value": 1}})))
        self.assertFalse(usable(node("p2", "assistant", "private", labels={"pii": 1})))
        self.assertFalse(usable(node("p3", "assistant", "private", labels=[
            {"name": "pii", "value": "true"}
        ])))
        self.assertFalse(usable(node("p4", "assistant", "private", labels={"pii": {"unexpected": "shape"}})))
        self.assertFalse(usable(node("p5", "assistant", "private", labels="unsupported-container")))
        self.assertFalse(usable(node("p6", "assistant", "private", labels={"pii": {"value": ""}})))
        self.assertFalse(usable(node("p7", "assistant", "private", labels={"pii": None})))
        self.assertTrue(usable(node("p8", "assistant", "public", labels={"pii": {"value": 0}})))

    def test_duplicate_usable_tree_ids_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "duplicate-trees.jsonl.gz"
            tree = {
                "message_tree_id": "duplicate-tree",
                "prompt": node("p1", "prompter", "A valid prompt"),
            }
            with gzip.open(archive, "wt", encoding="utf-8") as stream:
                stream.write(json.dumps(tree) + "\n")
                second = {
                    "message_tree_id": "duplicate-tree",
                    "prompt": node("p2", "prompter", "A different valid prompt"),
                }
                stream.write(json.dumps(second) + "\n")
            with self.assertRaisesRegex(ValueError, "duplicate usable message_tree_id"):
                main([
                    "--archive", str(archive),
                    "--output-dir", str(root / "out"),
                    "--max-trees", "2",
                ])

    def test_malformed_reply_node_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "bad-reply.jsonl.gz"
            tree = {
                "message_tree_id": "bad-reply",
                "prompt": node("p1", "prompter", "A valid prompt", replies=["not-an-object"]),
            }
            with gzip.open(archive, "wt", encoding="utf-8") as stream:
                stream.write(json.dumps(tree) + "\n")
            with self.assertRaisesRegex(ValueError, "non-object reply"):
                main([
                    "--archive", str(archive),
                    "--output-dir", str(root / "out"),
                    "--max-trees", "2",
                ])

    def test_repeated_ancestor_message_id_is_rejected_as_cycle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "cycle.jsonl.gz"
            tree = {
                "message_tree_id": "cycle",
                "prompt": node("same-id", "prompter", "A valid prompt", replies=[
                    node("same-id", "assistant", "A repeated node ID"),
                ]),
            }
            with gzip.open(archive, "wt", encoding="utf-8") as stream:
                stream.write(json.dumps(tree) + "\n")
            with self.assertRaisesRegex(ValueError, "cycle detected"):
                main([
                    "--archive", str(archive),
                    "--output-dir", str(root / "out"),
                    "--max-trees", "2",
                ])

    def test_non_object_archive_record_fails_with_line_number(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "bad-tree.jsonl.gz"
            with gzip.open(archive, "wt", encoding="utf-8") as stream:
                stream.write(json.dumps(["not", "an", "object"]) + "\n")
            with self.assertRaisesRegex(ValueError, "line 1 must be an object"):
                main([
                    "--archive", str(archive),
                    "--output-dir", str(root / "out"),
                    "--max-trees", "2",
                ])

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
            self.assertNotIn("synthetic", joined)
            self.assertNotIn("deleted", joined)
            self.assertNotIn("rejected", joined)
            self.assertNotIn("non-target language", joined)
            self.assertEqual(manifest["training_eligibility"], "INTERNAL_RESEARCH_PILOT_ONLY")
            self.assertEqual(manifest["production_training_eligibility"], "NOT_APPROVED")
            self.assertEqual(manifest["filters"]["split_unit"], "whole_conversation_tree")
            self.assertEqual(manifest["selected_tree_counts_by_language"], {"en": 2, "zh": 1})


if __name__ == "__main__":
    unittest.main()
