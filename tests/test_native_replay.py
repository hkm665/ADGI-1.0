import unittest
from unittest import mock
try:
    import torch
except ImportError:
    torch = None
from adgi.native_replay import ApprovedReplayBuffer

@unittest.skipIf(torch is None, "PyTorch is required")
class ApprovedReplayBufferTests(unittest.TestCase):
    def provenance(self, task="dialogue", source="case-1", **overrides):
        value = {"approval_id": "review-001", "source_id": source, "source_dataset_sha256": "a" * 64,
                 "task_family": task, "source_split": "train", "training_eligible": True}
        value.update(overrides)
        return value

    def example(self, start=4, length=4):
        ids = torch.arange(start, start + length, dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones(length, dtype=torch.long), "labels": ids.clone()}

    def test_tensor_fingerprint_does_not_require_numpy(self):
        buffer = ApprovedReplayBuffer()
        with mock.patch.object(
            torch.Tensor, "numpy",
            side_effect=AssertionError("replay fingerprint must not require NumPy"),
        ):
            result = buffer.add(
                self.example(),
                provenance=self.provenance(source="no-numpy-fingerprint"),
            )
        self.assertTrue(result["accepted"])

    def test_requires_explicit_approval_and_train_split(self):
        buffer = ApprovedReplayBuffer()
        with self.assertRaisesRegex(ValueError, "explicitly approved"):
            buffer.add(self.example(), provenance=self.provenance(training_eligible=False))
        with self.assertRaisesRegex(ValueError, "training-split"):
            buffer.add(self.example(), provenance=self.provenance(source_split="sealed_test"))
        self.assertEqual(len(buffer), 0)

    def test_rejects_raw_text_and_malformed_provenance(self):
        buffer = ApprovedReplayBuffer()
        with self.assertRaisesRegex(ValueError, "unsupported replay fields"):
            buffer.add({**self.example(), "raw_text": "private dialogue"}, provenance=self.provenance())
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            buffer.add(self.example(), provenance=self.provenance(source_dataset_sha256="bad"))

    def test_deduplicates_and_fifo_evicts_to_token_budget(self):
        buffer = ApprovedReplayBuffer(max_examples=2, max_tokens=8)
        first = self.example(4, 4)
        self.assertTrue(buffer.add(first, provenance=self.provenance(source="1"))["accepted"])
        self.assertEqual(buffer.add(first, provenance=self.provenance(source="1"))["reason"], "duplicate")
        buffer.add(self.example(8, 4), provenance=self.provenance(source="2"))
        buffer.add(self.example(12, 4), provenance=self.provenance(source="3"))
        self.assertEqual(len(buffer), 2)
        self.assertEqual(buffer.token_count, 8)
        self.assertEqual({x["provenance"]["source_id"] for x in buffer.sample(2)}, {"2", "3"})

    def test_task_balanced_sampling_is_deterministic(self):
        buffer = ApprovedReplayBuffer()
        buffer.add(self.example(4), provenance=self.provenance(task="dialogue", source="d1"))
        buffer.add(self.example(8), provenance=self.provenance(task="dialogue", source="d2"))
        buffer.add(self.example(12), provenance=self.provenance(task="code", source="c1"))
        one, two = buffer.sample(3, seed=13), buffer.sample(3, seed=13)
        self.assertEqual([x["provenance"] for x in one], [x["provenance"] for x in two])
        counts = {
            family: sum(item["provenance"]["task_family"] == family for item in one)
            for family in ("code", "dialogue")
        }
        self.assertEqual(counts, {"code": 1, "dialogue": 2})

    def test_small_replay_budget_rotates_across_all_task_families(self):
        buffer = ApprovedReplayBuffer()
        families = ("code", "dialogue", "math", "planning", "structured-data")
        for index, family in enumerate(families):
            self.assertTrue(buffer.add(
                self.example(4 + index * 10),
                provenance=self.provenance(task=family, source=f"family-{index}"),
            )["accepted"])
        selected = {
            buffer.sample(1, seed=seed)[0]["provenance"]["task_family"]
            for seed in range(128)
        }
        self.assertSetEqual(selected, set(families))
        for seed in range(16):
            first = buffer.sample(2, seed=seed)
            second = buffer.sample(2, seed=seed)
            self.assertEqual(
                [item["provenance"]["task_family"] for item in first],
                [item["provenance"]["task_family"] for item in second],
            )

    def test_restore_rejects_aggregate_over_capacity_without_truncating(self):
        buffer = ApprovedReplayBuffer(max_examples=4, max_tokens=4)
        self.assertTrue(buffer.add(
            self.example(length=2), provenance=self.provenance(source="existing")
        )["accepted"])
        before = buffer.state_dict()
        bad_state = {
            "schema": before["schema"],
            "max_examples": 4,
            "max_tokens": 4,
            "items": [
                {"example": self.example(length=3),
                 "provenance": self.provenance(source="overflow-a")},
                {"example": self.example(start=10, length=3),
                 "provenance": self.provenance(source="overflow-b")},
            ],
        }
        with self.assertRaisesRegex(ValueError, "total token capacity"):
            buffer.load_state_dict(bad_state)
        self.assertEqual(buffer.state_dict()["items"][0]["provenance"]["source_id"], "existing")
        self.assertEqual(buffer.token_count, 2)

    def test_state_round_trip_and_capacity_binding(self):
        buffer = ApprovedReplayBuffer(max_examples=4, max_tokens=32)
        buffer.add(self.example(), provenance=self.provenance())
        restored = ApprovedReplayBuffer(max_examples=4, max_tokens=32)
        restored.load_state_dict(buffer.state_dict())
        self.assertEqual((len(restored), restored.token_count), (1, 4))
        with self.assertRaisesRegex(ValueError, "capacity"):
            ApprovedReplayBuffer(max_examples=5, max_tokens=32).load_state_dict(buffer.state_dict())


    def test_supports_context_prefix_with_independent_sequence_length(self):
        buffer = ApprovedReplayBuffer()
        example = self.example()
        example["context_input_ids"] = torch.tensor([1, 20, 21], dtype=torch.long)
        example["context_type_ids"] = torch.tensor([0, 1, 1], dtype=torch.long)
        example["context_attention_mask"] = torch.ones(3, dtype=torch.long)
        self.assertTrue(buffer.add(example, provenance=self.provenance()).get("accepted"))
        restored = ApprovedReplayBuffer()
        restored.load_state_dict(buffer.state_dict())
        item = restored.sample(1)[0]["example"]
        self.assertEqual(item["input_ids"].numel(), 4)
        self.assertEqual(item["context_input_ids"].numel(), 3)
        self.assertEqual(restored.token_count, 7)

    def test_context_tokens_are_included_in_replay_capacity(self):
        example = self.example(length=4)
        example["context_input_ids"] = torch.tensor([20, 21, 22], dtype=torch.long)
        example["context_type_ids"] = torch.tensor([0, 1, 1], dtype=torch.long)
        example["context_attention_mask"] = torch.tensor([1, 1, 0], dtype=torch.long)
        too_small = ApprovedReplayBuffer(max_examples=4, max_tokens=5)
        self.assertEqual(
            too_small.add(example, provenance=self.provenance())["reason"],
            "example_exceeds_token_budget",
        )
        exact = ApprovedReplayBuffer(max_examples=4, max_tokens=6)
        self.assertTrue(exact.add(example, provenance=self.provenance())["accepted"])
        self.assertEqual(exact.token_count, 6)


    def test_failed_restore_is_atomic_and_oversized_state_rejected(self):
        buffer = ApprovedReplayBuffer(max_examples=1, max_tokens=16)
        buffer.add(self.example(4), provenance=self.provenance(source="kept"))
        state = buffer.state_dict()
        bad = buffer.state_dict()
        bad["items"].append(bad["items"][0])
        with self.assertRaisesRegex(ValueError, "example capacity"):
            buffer.load_state_dict(bad)
        self.assertEqual(len(buffer), 1)
        self.assertEqual(buffer.sample(1)[0]["provenance"]["source_id"], "kept")
        bad_mask = self.example()
        bad_mask["attention_mask"] = torch.tensor([1, 2, 1, 1])
        with self.assertRaisesRegex(ValueError, "zero/one"):
            buffer.add(bad_mask, provenance=self.provenance(source="bad-mask"))

    def test_add_batch_preflights_all_rows_before_mutation(self):
        buffer = ApprovedReplayBuffer()
        batch = {key: torch.stack([value, value]) for key, value in self.example().items()}
        invalid = [
            self.provenance(source="batch-good"),
            self.provenance(source="batch-bad", source_split="sealed_test"),
        ]
        with self.assertRaisesRegex(ValueError, "training-split"):
            buffer.add_batch(batch, provenance=invalid)
        self.assertEqual(len(buffer), 0)
        self.assertEqual(buffer.token_count, 0)

    def test_add_batch_preflights_empty_later_row_and_supports_bfloat_mask(self):
        buffer = ApprovedReplayBuffer()
        example = self.example()
        batch = {key: torch.stack([value, value]) for key, value in example.items()}
        batch["attention_mask"][1] = 0
        with self.assertRaisesRegex(ValueError, "at least one unmasked"):
            buffer.add_batch(batch, provenance=[
                self.provenance(source="batch-valid"),
                self.provenance(source="batch-empty"),
            ])
        self.assertEqual(len(buffer), 0)

        bfloat_example = self.example()
        bfloat_example["attention_mask"] = torch.ones(4, dtype=torch.bfloat16)
        self.assertTrue(buffer.add(
            bfloat_example, provenance=self.provenance(source="bfloat-mask")
        )["accepted"])

    def test_add_batch_rejects_late_duplicate_without_partial_commit(self):
        buffer = ApprovedReplayBuffer()
        repeated = self.example(4)
        batch = {key: torch.stack([value, value]) for key, value in repeated.items()}
        results = buffer.add_batch(batch, provenance=[
            self.provenance(source="duplicate-in-batch"),
            self.provenance(source="duplicate-in-batch"),
        ])
        self.assertEqual(len(buffer), 0)
        self.assertEqual(buffer.token_count, 0)
        self.assertEqual([item["reason"] for item in results],
                         ["batch_rejected", "batch_rejected"])
        self.assertEqual(results[0]["detail"], "duplicate_within_batch")

    def test_add_batch_rejects_late_over_budget_row_without_partial_commit(self):
        buffer = ApprovedReplayBuffer(max_examples=4, max_tokens=5)
        first = self.example(4, 2)
        second = self.example(20, 6)
        batch = {
            "input_ids": torch.stack([first["input_ids"].new_tensor([4, 5, 0, 0, 0, 0]),
                                      second["input_ids"]]),
            "attention_mask": torch.stack([torch.tensor([1, 1, 0, 0, 0, 0]),
                                           torch.ones(6, dtype=torch.long)]),
        }
        results = buffer.add_batch(batch, provenance=[
            self.provenance(source="fits"),
            self.provenance(source="too-large"),
        ])
        self.assertEqual(len(buffer), 0)
        self.assertEqual(buffer.token_count, 0)
        self.assertTrue(all(not item["accepted"] for item in results))
        self.assertEqual(results[0]["detail"], "example_exceeds_token_budget")

    def test_add_batch_rejects_internal_capacity_overflow_without_partial_commit(self):
        buffer = ApprovedReplayBuffer(max_examples=2, max_tokens=3)
        batch = {
            "input_ids": torch.tensor([[1, 2, 0, 0, 0], [3, 4, 0, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 0, 0, 0], [1, 1, 0, 0, 0]]),
        }
        result = buffer.add_batch(batch, provenance=[
            self.provenance(source="total-a"),
            self.provenance(source="total-b"),
        ])
        self.assertEqual(len(buffer), 0)
        self.assertTrue(all(not item["accepted"] for item in result))
        self.assertEqual(result[0]["detail"], "batch_exceeds_token_capacity")

        too_many = {
            "input_ids": torch.tensor([[1, 2], [3, 4], [5, 6]]),
            "attention_mask": torch.ones(3, 2, dtype=torch.long),
        }
        result = buffer.add_batch(too_many, provenance=[
            self.provenance(source="count-a"),
            self.provenance(source="count-b"),
            self.provenance(source="count-c"),
        ])
        self.assertEqual(len(buffer), 0)
        self.assertEqual(result[0]["detail"], "batch_exceeds_example_capacity")

    def test_add_batch_fifo_evicts_only_preexisting_items(self):
        buffer = ApprovedReplayBuffer(max_examples=3, max_tokens=8)
        for source, start in (("old-a", 1), ("old-b", 5)):
            self.assertTrue(buffer.add(
                self.example(start, 4), provenance=self.provenance(source=source)
            )["accepted"])
        incoming = {
            "input_ids": torch.tensor([[9, 10, 0, 0], [11, 12, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0]]),
        }
        results = buffer.add_batch(incoming, provenance=[
            self.provenance(source="new-a"),
            self.provenance(source="new-b"),
        ])
        self.assertTrue(all(item["accepted"] for item in results))
        retained = {
            item["provenance"]["source_id"] for item in buffer.sample(3, seed=3)
        }
        self.assertEqual(retained, {"old-b", "new-a", "new-b"})
        self.assertEqual(buffer.token_count, 8)

    def test_typed_lcsi_records_round_trip_and_count_toward_replay_budget(self):
        buffer = ApprovedReplayBuffer(max_examples=4, max_tokens=16)
        example = self.example(length=4)
        example["cognitive_state_input_ids"] = torch.tensor([[1, 20, 21], [1, 30, 0]])
        example["cognitive_state_type_ids"] = torch.tensor([[0, 1, 1], [0, 2, 0]])
        example["cognitive_state_attention_mask"] = torch.tensor([[1, 1, 1], [1, 1, 0]])
        example["cognitive_state_mode"] = "cross_attention"
        result = buffer.add(example, provenance=self.provenance(source="typed-lcsi"))
        self.assertTrue(result["accepted"])
        self.assertEqual(buffer.token_count, 9)

        restored = ApprovedReplayBuffer(max_examples=4, max_tokens=16)
        restored.load_state_dict(buffer.state_dict())
        item = restored.sample(1)[0]["example"]
        self.assertEqual(item["cognitive_state_input_ids"].shape, (2, 3))
        self.assertEqual(item["cognitive_state_type_ids"].shape, (2, 3))
        self.assertEqual(item["cognitive_state_mode"], "cross_attention")
        self.assertEqual(restored.token_count, 9)

    def test_add_batch_accepts_batched_typed_lcsi_records(self):
        buffer = ApprovedReplayBuffer(max_examples=4, max_tokens=32)
        example = self.example(length=3)
        batch = {
            "input_ids": torch.stack([example["input_ids"], example["input_ids"] + 10]),
            "attention_mask": torch.ones(2, 3, dtype=torch.long),
            "cognitive_state_input_ids": torch.tensor([
                [[1, 20, 21], [1, 22, 0]],
                [[1, 30, 31], [1, 32, 0]],
            ]),
            "cognitive_state_type_ids": torch.tensor([
                [[0, 1, 1], [0, 1, 0]],
                [[0, 2, 2], [0, 2, 0]],
            ]),
            "cognitive_state_attention_mask": torch.tensor([
                [[1, 1, 1], [1, 1, 0]],
                [[1, 1, 1], [1, 1, 0]],
            ]),
            "cognitive_state_mode": "pooled",
        }
        results = buffer.add_batch(batch, provenance=[
            self.provenance(source="typed-batch-a"),
            self.provenance(source="typed-batch-b"),
        ])
        self.assertTrue(all(result["accepted"] for result in results))
        self.assertEqual(len(buffer), 2)
        self.assertEqual(buffer.token_count, 16)

    def test_replay_enforces_native_provider_state_record_bounds(self):
        buffer = ApprovedReplayBuffer()
        example = self.example()
        example["cognitive_state_input_ids"] = torch.ones(33, 2, dtype=torch.long)
        example["cognitive_state_type_ids"] = torch.zeros(33, 2, dtype=torch.long)
        example["cognitive_state_attention_mask"] = torch.ones(33, 2, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "32x128 bound"):
            buffer.add(example, provenance=self.provenance(source="too-many-records"))

        example["cognitive_state_input_ids"] = torch.ones(1, 129, dtype=torch.long)
        example["cognitive_state_type_ids"] = torch.zeros(1, 129, dtype=torch.long)
        example["cognitive_state_attention_mask"] = torch.ones(1, 129, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "32x128 bound"):
            buffer.add(example, provenance=self.provenance(source="too-long-record"))

    def test_replay_rejects_partial_or_invalid_typed_lcsi_records(self):
        buffer = ApprovedReplayBuffer()
        example = self.example()
        example["cognitive_state_input_ids"] = torch.tensor([[1, 20]])
        with self.assertRaisesRegex(ValueError, "require all three"):
            buffer.add(example, provenance=self.provenance(source="partial-state"))
        example["cognitive_state_type_ids"] = torch.tensor([[0, 1]])
        example["cognitive_state_attention_mask"] = torch.tensor([[1, 2]])
        with self.assertRaisesRegex(ValueError, "zero/one"):
            buffer.add(example, provenance=self.provenance(source="bad-state-mask"))

    def test_add_batch_requires_per_example_provenance(self):
        buffer = ApprovedReplayBuffer()
        batch = {key: torch.stack([value, value]) for key, value in self.example().items()}
        results = buffer.add_batch(batch, provenance=[self.provenance(source="b1"), self.provenance(source="b2")])
        self.assertEqual([x["accepted"] for x in results], [True, True])

if __name__ == "__main__":
    unittest.main()
