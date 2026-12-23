import tempfile
import unittest
from pathlib import Path

from adgi.cognition import CognitiveStateStore
from adgi.expert_evidence_runtime import (
    CognitiveEvidenceResolver, ExpertEvidenceResolutionError,
)


class CognitiveEvidenceResolverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = CognitiveStateStore(Path(self.temp.name) / "cognition.json")
        self.resolver = CognitiveEvidenceResolver(self.store)

    def tearDown(self):
        self.temp.cleanup()

    def add_evidence(self, evidence_id="evidence-1"):
        self.store.add_evidence(
            evidence_id, "source record content", "source:official-record",
            "independence:official-record",
        )
        return f"cognitive:evidence:{evidence_id}@1"

    def test_resolves_existing_record_and_returns_revision_digest(self):
        reference = self.add_evidence()
        result = self.resolver.resolve(reference)
        self.assertEqual(result.status, "resolved")
        self.assertEqual(result.evidence_id, "evidence-1")
        self.assertEqual(result.revision, 1)
        self.assertEqual(len(result.record_digest), 64)
        self.assertEqual(result.source, "source:official-record")

    def test_external_reference_scheme_is_not_mistaken_for_verified_evidence(self):
        result = self.resolver.resolve("https://example.invalid/report")
        self.assertEqual(result.status, "unresolved")
        self.assertEqual(result.reason, "unsupported_reference_scheme")

    def test_missing_ledger_record_is_not_resolved(self):
        result = self.resolver.resolve("cognitive:evidence:missing@1")
        self.assertEqual(result.status, "not_found")

    def test_revision_pinning_rejects_a_reference_after_evidence_changes(self):
        reference = self.add_evidence()
        self.store.revise_evidence("evidence-1", "revised source content")
        stale = self.resolver.resolve(reference)
        current = self.resolver.resolve("cognitive:evidence:evidence-1@2")
        self.assertEqual(stale.status, "stale")
        self.assertEqual(current.status, "resolved")
        self.assertNotEqual(stale.record_digest, current.record_digest)

    def test_current_record_must_match_latest_append_only_history_entry(self):
        reference = self.add_evidence()
        self.store.data["evidence"]["evidence-1"]["history"][-1]["content"] = "tampered"
        result = self.resolver.resolve(reference)
        self.assertEqual(result.status, "stale")
        self.assertEqual(result.reason, "current_evidence_differs_from_latest_history")

    def test_non_sequential_history_is_rejected(self):
        reference = self.add_evidence()
        self.store.data["evidence"]["evidence-1"]["history"][-1]["revision"] = 3
        result = self.resolver.resolve(reference)
        self.assertEqual(result.status, "invalid")
        self.assertEqual(result.reason, "evidence_history_revision_sequence_invalid")

    def test_reference_must_pin_a_positive_revision(self):
        with self.assertRaises(ExpertEvidenceResolutionError):
            self.resolver.resolve("")
        self.assertEqual(
            self.resolver.resolve("cognitive:evidence:evidence-1").reason,
            "evidence_reference_must_pin_revision",
        )
        self.assertEqual(
            self.resolver.resolve("cognitive:evidence:evidence-1@0").reason,
            "malformed_cognitive_evidence_reference",
        )

    def test_resolve_many_enforces_list_and_count_contract(self):
        with self.assertRaises(ExpertEvidenceResolutionError):
            self.resolver.resolve_many("not-a-list")
        with self.assertRaises(ExpertEvidenceResolutionError):
            self.resolver.resolve_many(["cognitive:evidence:x@1"] * 33)


if __name__ == "__main__":
    unittest.main()
