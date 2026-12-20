import json
import tempfile
import unittest
from pathlib import Path

from experiments.adgi_model_output.evaluate_context_prototypes_jsonl import (
    _macro_f1,
    document_split,
    load_jsonl,
)


class ContextPrototypeEvaluationTests(unittest.TestCase):
    def _records(self, count=120):
        return [
            {
                "document_id": f"doc-{index:04d}",
                "expression": "bank",
                "code": 1073741834,
                "sense_id": "financial" if index % 2 == 0 else "river",
                "context_vector": [float(index % 3), 1.0],
            }
            for index in range(count)
        ]

    def test_document_split_is_deterministic_and_document_disjoint(self):
        records = self._records()
        first, first_docs = document_split(records, seed=41)
        second, second_docs = document_split(records, seed=41)
        self.assertEqual(first_docs, second_docs)
        self.assertEqual(
            {name: [row["document_id"] for row in rows] for name, rows in first.items()},
            {name: [row["document_id"] for row in rows] for name, rows in second.items()},
        )
        self.assertFalse(first_docs["train"] & first_docs["validation"])
        self.assertFalse(first_docs["train"] & first_docs["test"])
        self.assertFalse(first_docs["validation"] & first_docs["test"])

    def test_explicit_document_splits_are_honored(self):
        records = self._records(count=12)
        for index, row in enumerate(records):
            row["split"] = ("train", "validation", "test")[index % 3]
        partitions, docs = document_split(records)
        self.assertEqual(len(partitions["train"]), 4)
        self.assertEqual(len(partitions["validation"]), 4)
        self.assertEqual(len(partitions["test"]), 4)
        self.assertFalse(docs["train"] & docs["validation"])
        self.assertFalse(docs["train"] & docs["test"])

    def test_explicit_split_rejects_one_document_in_multiple_partitions(self):
        records = self._records(count=6)
        records[1]["document_id"] = records[0]["document_id"]
        records[0]["split"] = "train"
        records[1]["split"] = "test"
        for index, row in enumerate(records[2:], 2):
            row["split"] = ("validation", "train", "test", "validation")[index - 2]
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            document_split(records)

    def test_explicit_split_rejects_exact_context_leakage(self):
        records = self._records(count=6)
        for index, row in enumerate(records):
            row["split"] = ("train", "validation", "test")[index % 3]
            row["context_text"] = f"unique context {index}"
        records[1]["context_text"] = records[0]["context_text"].upper()
        with self.assertRaisesRegex(ValueError, "identical normalized context_text"):
            document_split(records)

    def test_explicit_split_must_be_present_on_every_row(self):
        records = self._records(count=6)
        records[0]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "every row or on none"):
            document_split(records)

    def test_document_split_rejects_too_few_documents(self):
        with self.assertRaisesRegex(ValueError, "at least three"):
            document_split(self._records(count=2))

    def test_document_split_rejects_invalid_fractions(self):
        with self.assertRaisesRegex(ValueError, "below one"):
            document_split(self._records(), train_fraction=0.8, validation_fraction=0.2)

    def test_macro_f1_matches_perfect_and_majority_predictions(self):
        gold = ["financial", "financial", "river", "river"]
        self.assertEqual(_macro_f1(gold, gold), 1.0)
        self.assertAlmostEqual(
            _macro_f1(gold, ["financial"] * 4),
            1.0 / 3.0,
        )

    def test_jsonl_loader_rejects_non_object_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "occurrences.jsonl"
            path.write_text("[1, 2, 3]\\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must be an object"):
                load_jsonl(path)

    def test_jsonl_loader_rejects_code_expression_aliasing(self):
        rows = self._records(count=3)
        rows[1]["expression"] = "river bank"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "occurrences.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "maps to multiple expressions"):
                load_jsonl(path)


if __name__ == "__main__":
    unittest.main()
