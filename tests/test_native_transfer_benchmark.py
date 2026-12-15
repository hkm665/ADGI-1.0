import unittest

from adgi.native_transfer_benchmark import (
    build_semantic_transfer_matrix,
    score_semantic_transfer_predictions,
)


def row(example_id, task, scenario, template, skeleton, lexicon, text, value):
    return {
        "id": example_id,
        "task_family_id": task,
        "scenario_family_id": scenario,
        "template_family_id": template,
        "semantic_skeleton_id": skeleton,
        "lexical_family_id": lexicon,
        "text": text,
        "context": {},
        "target": {"operation_hint": "lookup", "arguments": {"entity": value}},
    }


class NativeTransferBenchmarkTests(unittest.TestCase):
    def dataset(self):
        source = [
            row(f"s{i}", "source-task", f"source-scenario-{i}",
                f"source-template-{i}", "skeleton-basic", "lexicon-basic",
                f"look up source entity {i}", f"source-{i}")
            for i in range(6)
        ]
        targets = [
            row("t-known", "target-task", "target-scenario-1", "target-template-1",
                "skeleton-basic", "lexicon-basic", "find target alpha", "target-1"),
            row("t-lexical", "target-task", "target-scenario-2", "target-template-2",
                "skeleton-basic", "lexicon-new", "retrieve target beta", "target-2"),
            row("t-structure", "target-task", "target-scenario-3", "target-template-3",
                "skeleton-new", "lexicon-basic", "locate target gamma", "target-3"),
            row("t-joint", "target-task", "target-scenario-4", "target-template-4",
                "skeleton-new", "lexicon-new", "obtain target delta", "target-4"),
        ]
        return source + targets

    def test_builds_four_way_transfer_matrix_without_family_leakage(self):
        result = build_semantic_transfer_matrix(
            self.dataset(), source_task_families=["source-task"], seed=11
        )
        manifest = result["manifest"]
        train = set(manifest["source_train_ids"])
        anchor = set(manifest["source_anchor_eval_ids"])
        target = set(manifest["target_eval_ids"])
        self.assertTrue(train)
        self.assertTrue(anchor)
        self.assertFalse(train & anchor)
        self.assertFalse(train & target)
        self.assertFalse(anchor & target)
        self.assertEqual(len(train) + len(anchor), 6)
        self.assertEqual(len(target), 4)
        self.assertEqual(manifest["target_cells"]["known_structure_known_lexicon"], ["t-known"])
        self.assertEqual(manifest["target_cells"]["known_structure_new_lexicon"], ["t-lexical"])
        self.assertEqual(manifest["target_cells"]["new_structure_known_lexicon"], ["t-structure"])
        self.assertEqual(manifest["target_cells"]["new_structure_new_lexicon"], ["t-joint"])
        self.assertFalse(manifest["gold_labels_in_manifest"])
        self.assertTrue(all("target" not in row for row in result["target_eval_inputs"]))
        self.assertEqual(
            {row["id"] for row in result["target_eval_inputs"]},
            {row["id"] for row in result["target_eval"]},
        )

    def test_model_input_projection_whitelists_fields_and_rejects_nested_gold(self):
        data = self.dataset()
        data[-1]["expected_semantic_frame"] = {"operation_hint": "leak"}
        result = build_semantic_transfer_matrix(
            data, source_task_families=["source-task"], seed=11
        )
        self.assertTrue(all(set(row) == {"id", "text", "context"}
                            for row in result["target_eval_inputs"]))

        nested = self.dataset()
        nested[-1]["context"] = {"conversation": [{"target": {"secret": "gold"}}]}
        with self.assertRaisesRegex(ValueError, "reserved evaluator/gold field"):
            build_semantic_transfer_matrix(
                nested, source_task_families=["source-task"], seed=11
            )

    def test_split_is_deterministic_for_same_seed_and_dataset(self):
        first = build_semantic_transfer_matrix(
            self.dataset(), source_task_families=["source-task"], seed=19
        )["manifest"]
        second = build_semantic_transfer_matrix(
            self.dataset(), source_task_families=["source-task"], seed=19
        )["manifest"]
        self.assertEqual(first, second)

    def test_normalized_duplicate_text_is_kept_in_one_partition(self):
        data = self.dataset()
        data[1]["text"] = "  LOOK UP SOURCE ENTITY 0  "
        result = build_semantic_transfer_matrix(
            data, source_task_families=["source-task"], seed=3
        )
        train = set(result["manifest"]["source_train_ids"])
        anchor = set(result["manifest"]["source_anchor_eval_ids"])
        self.assertEqual("s0" in train, "s1" in train)
        self.assertEqual("s0" in anchor, "s1" in anchor)

    def test_cross_task_template_or_text_leakage_is_rejected(self):
        data = self.dataset()
        data[-1]["text"] = data[0]["text"]
        with self.assertRaisesRegex(ValueError, "crosses task families"):
            build_semantic_transfer_matrix(
                data, source_task_families=["source-task"]
            )

    def test_requires_an_unseen_target_task_family(self):
        with self.assertRaisesRegex(ValueError, "unseen target task family"):
            build_semantic_transfer_matrix(
                self.dataset()[:6], source_task_families=["source-task"]
            )

    def test_scores_predictions_by_transfer_cell_and_requires_complete_coverage(self):
        result = build_semantic_transfer_matrix(
            self.dataset(), source_task_families=["source-task"], seed=11
        )
        targets = result["target_eval"]
        predictions = [
            {"id": item["id"], "prediction": dict(item["target"])}
            for item in targets
        ]
        predictions[0]["prediction"]["arguments"]["entity"] = "wrong"
        score = score_semantic_transfer_predictions(targets, predictions)
        self.assertEqual(score["overall"]["example_count"], 4)
        self.assertLess(score["overall"]["exact_match"], 1.0)
        self.assertIn("new_structure_new_lexicon", score["by_transfer_cell"])
        with self.assertRaisesRegex(ValueError, "missing predictions"):
            score_semantic_transfer_predictions(targets, predictions[:-1])

    def test_rejects_execution_authority_in_gold_target(self):
        data = self.dataset()
        data[0]["target"]["capability_id"] = "delete_employee"
        with self.assertRaisesRegex(ValueError, "execution authority"):
            build_semantic_transfer_matrix(
                data, source_task_families=["source-task"]
            )


if __name__ == "__main__":
    unittest.main()
