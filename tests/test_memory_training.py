import unittest

from adgi.causal_memory import CausalMemoryRuntime, MemoryRecord
from adgi.memory_training import (
    MemoryTrainingSplitError,
    split_approved_memory_records,
)


def item(memory_id, version, source_ref, source_hash, causal_group_id):
    return {
        "memory_id": memory_id,
        "version": version,
        "content": f"approved content {memory_id} v{version}",
        "source_refs": [source_ref],
        "source_hash": source_hash,
        "approval_ref": f"approval:{memory_id}",
        "causal_group_id": causal_group_id,
    }


class MemoryTrainingSplitTests(unittest.TestCase):
    def test_related_versions_sources_and_causal_nodes_never_cross_splits(self):
        records = [
            item("entity-a", 1, "source:a", "hash:a", "causal:one"),
            item("entity-a", 2, "source:a", "hash:a-v2", "causal:one"),
            item("entity-b", 1, "source:b", "hash:b", "causal:one"),
            item("entity-c", 1, "source:c", "hash:c", "causal:two"),
            item("entity-d", 1, "source:d", "hash:d", "causal:three"),
            item("entity-e", 1, "source:e", "hash:e", "causal:four"),
        ]
        result = split_approved_memory_records(
            records, train_ratio=0.5, validation_ratio=0.25, test_ratio=0.25,
            seed="fixed-seed",
        )
        assignment = {}
        for split in ("train", "validation", "test"):
            for record in result[split]:
                assignment[(record["memory_id"], record["version"])] = split
        self.assertEqual(assignment[("entity-a", 1)], assignment[("entity-a", 2)])
        self.assertEqual(assignment[("entity-a", 1)], assignment[("entity-b", 1)])
        self.assertEqual(result["manifest"]["record_count"], len(records))
        self.assertEqual(result["manifest"]["group_count"], 4)

    def test_source_reference_overlap_also_unifies_groups(self):
        records = [
            item("a", 1, "shared-source", "hash:a", "causal:a"),
            item("b", 1, "shared-source", "hash:b", "causal:b"),
        ]
        result = split_approved_memory_records(records, seed="seed")
        self.assertEqual(result["manifest"]["group_count"], 1)
        assigned = [name for name in ("train", "validation", "test") if result[name]]
        self.assertEqual(len(assigned), 1)

    def test_split_is_deterministic_for_fixed_seed(self):
        records = [item(f"id-{i}", 1, f"source:{i}", f"hash:{i}", f"causal:{i}")
                   for i in range(20)]
        first = split_approved_memory_records(records, seed="repeatable")
        second = split_approved_memory_records(records, seed="repeatable")
        self.assertEqual(first, second)

    def test_unapproved_or_untraceable_record_is_rejected(self):
        bad = item("bad", 1, "source:bad", "hash:bad", "causal:bad")
        bad.pop("approval_ref")
        with self.assertRaises(MemoryTrainingSplitError):
            split_approved_memory_records([bad])

    def test_ratios_must_sum_to_one(self):
        with self.assertRaises(MemoryTrainingSplitError):
            split_approved_memory_records([], train_ratio=0.7,
                                          validation_ratio=0.2, test_ratio=0.2)


    def test_corpus_fingerprint_changes_with_content_and_approval(self):
        original = item("fingerprint", 1, "source:fingerprint",
                        "stable-source-hash", "causal:fingerprint")
        first = split_approved_memory_records([original], seed="same")
        changed_content = dict(original, content="edited training text")
        second = split_approved_memory_records([changed_content], seed="same")
        changed_approval = dict(original, approval_ref="approval:replacement")
        third = split_approved_memory_records([changed_approval], seed="same")
        self.assertNotEqual(
            first["manifest"]["corpus_fingerprint"],
            second["manifest"]["corpus_fingerprint"],
        )
        self.assertNotEqual(
            first["manifest"]["corpus_fingerprint"],
            third["manifest"]["corpus_fingerprint"],
        )
        reversed_refs = dict(original, source_refs=list(reversed(original["source_refs"])))
        reordered = split_approved_memory_records([reversed_refs], seed="same")
        self.assertEqual(
            first["manifest"]["corpus_fingerprint"],
            reordered["manifest"]["corpus_fingerprint"],
        )

    def test_runtime_export_produces_splitter_compatible_causal_groups(self):
        runtime = CausalMemoryRuntime()
        try:
            def approved_record(key, content):
                return runtime.write(MemoryRecord(
                    tenant_id="tenant-training", domain_id="domain-training",
                    idempotency_key=key, entity_type="FACT", content=content,
                    source_refs=(f"source:{key}",), status="ACTIVE",
                    allowed_subjects=("alice",), allowed_purposes=("training",),
                    metadata={
                        "approved_for_training": True,
                        "training_approval_ref": f"approval:{key}",
                    },
                ))

            left = approved_record("left", "approved left fact")
            right = approved_record("right", "approved right fact")
            runtime.link(
                left, right, "SUPPORTS", tenant_id="tenant-training",
                domain_id="domain-training", evidence_refs=("edge:training",),
                epistemic_status="DECLARED", confidence=0.8,
            )
            exported = runtime.export_training_records(
                subject="alice", purpose="training",
                tenant_id="tenant-training", domain_id="domain-training",
            )
            self.assertEqual(len(exported), 2)
            self.assertEqual(exported[0]["causal_group_id"],
                             exported[1]["causal_group_id"])
            split = split_approved_memory_records(exported, seed="integration")
            self.assertEqual(split["manifest"]["group_count"], 1)
            self.assertEqual(split["manifest"]["record_count"], 2)
        finally:
            runtime.close()



if __name__ == "__main__":
    unittest.main()
