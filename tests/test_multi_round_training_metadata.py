"""Validation tests for round-aware native checkpoint metadata."""
import unittest
from types import SimpleNamespace

from adgi.native_pretrain import _validate_round_context

from adgi.native_training import _validated_multi_round_metadata


class MultiRoundTrainingMetadataTests(unittest.TestCase):
    def round_one(self):
        return {
            "schema": "adgi-mrke-round-v1",
            "round_id": "corpus-a-round-1",
            "round_index": 1,
            "round_objective": "extract atomic facts",
            "source_corpus_id": "corpus-a",
            "source_digest": "a" * 64,
            "round_policy_version": "mrke-default-v1",
            "strategy": "progressive",
        }

    def test_legacy_run_is_explicitly_round_unaware(self):
        self.assertEqual(_validated_multi_round_metadata(None), {"round_aware": False})

    def test_round_one_metadata_is_marked_round_aware(self):
        result = _validated_multi_round_metadata(self.round_one())
        self.assertTrue(result["round_aware"])
        self.assertEqual(result["round_index"], 1)

    def test_later_round_requires_parent_and_prior_ledger_reference(self):
        value = self.round_one()
        value.update({
            "round_id": "corpus-a-round-2",
            "round_index": 2,
        })
        with self.assertRaisesRegex(ValueError, "parent_round_id"):
            _validated_multi_round_metadata(value)
        value.update({
            "parent_round_id": "corpus-a-round-1",
            "prior_extractions_ref": "ledger://corpus-a/round-1",
            "prior_ledger_digest": "b" * 64,
        })
        self.assertEqual(_validated_multi_round_metadata(value)["round_index"], 2)

    def test_rejects_missing_required_identity(self):
        value = self.round_one()
        del value["source_corpus_id"]
        with self.assertRaisesRegex(ValueError, "missing fields"):
            _validated_multi_round_metadata(value)

    def test_rejects_invalid_source_digest(self):
        value = self.round_one()
        value["source_digest"] = "not-a-digest"
        with self.assertRaisesRegex(ValueError, "source_digest"):
            _validated_multi_round_metadata(value)


    def test_round_context_requires_task_and_untrusted_evidence(self):
        metadata = _validated_multi_round_metadata(self.round_one())
        documents = [SimpleNamespace(
            document_id="doc-1",
            context=(
                SimpleNamespace(channel="task", text='{"round_id":"corpus-a-round-1","round_objective":"extract atomic facts"}', trust="candidate"),
                SimpleNamespace(channel="evidence", text="source text", trust="untrusted"),
            ),
        )]
        _validate_round_context(documents, metadata)

    def test_round_context_rejects_missing_prior_ledger_on_later_round(self):
        value = self.round_one()
        value.update({
            "round_id": "corpus-a-round-2",
            "round_index": 2,
            "parent_round_id": "corpus-a-round-1",
            "prior_extractions_ref": "ledger://corpus-a/round-1",
            "prior_ledger_digest": "b" * 64,
        })
        metadata = _validated_multi_round_metadata(value)
        documents = [SimpleNamespace(
            document_id="doc-2",
            context=(
                SimpleNamespace(channel="task", text='{"round_id":"corpus-a-round-2","round_objective":"extract atomic facts"}', trust="candidate"),
                SimpleNamespace(channel="evidence", text="source text", trust="untrusted"),
            ),
        )]
        with self.assertRaisesRegex(ValueError, "candidate prior-ledger"):
            _validate_round_context(documents, metadata)

    def test_rejects_boolean_round_index(self):
        value = self.round_one()
        value["round_index"] = True
        with self.assertRaisesRegex(ValueError, "round_index"):
            _validated_multi_round_metadata(value)


if __name__ == "__main__":
    unittest.main()
