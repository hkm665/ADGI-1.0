import tempfile
import unittest
from pathlib import Path

from adgi.cognition import CognitiveStateError, CognitiveStateStore


class CognitiveStateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = CognitiveStateStore(Path(self.temp.name) / "cognition.json")

    def tearDown(self):
        self.temp.cleanup()

    def test_evidence_and_claims_persist_across_reload(self):
        self.store.add_evidence("ev1", "observed x=1", "sensor-A", "sensor-A")
        self.store.add_evidence("ev2", "observed x=1 independently", "audit-B", "audit-B")
        self.store.add_claim("claim1", "x was 1", ["ev1", "ev2"])
        self.store.set_claim_status("claim1", "validated", "two independent evidence groups")
        reloaded = CognitiveStateStore(self.store.path)
        self.assertEqual(reloaded.snapshot()["claims"]["claim1"]["status"], "validated")
        self.assertEqual(reloaded.independence_report("claim1")["independent_group_count"], 2)

    def test_validation_requires_evidence(self):
        self.store.add_claim("claim1", "unsupported assertion")
        with self.assertRaises(CognitiveStateError):
            self.store.set_claim_status("claim1", "validated", "looks right")

    def test_validation_requires_validated_dependencies(self):
        self.store.add_evidence("ev1", "evidence", "source", "group")
        self.store.add_claim("base", "base claim", ["ev1"])
        self.store.add_claim("derived", "derived claim", ["ev1"], ["base"])
        with self.assertRaises(CognitiveStateError):
            self.store.set_claim_status("derived", "validated", "premature")
        self.store.set_claim_status("base", "validated", "reviewed")
        self.store.set_claim_status("derived", "validated", "reviewed after dependency")

    def test_evidence_revision_invalidates_direct_and_transitive_claims(self):
        self.store.add_evidence("ev1", "old observation", "source", "group")
        self.store.add_claim("base", "base claim", ["ev1"])
        self.store.set_claim_status("base", "validated", "reviewed")
        self.store.add_claim("derived", "derived claim", ["ev1"], ["base"])
        self.store.set_claim_status("derived", "validated", "reviewed")
        self.store.add_claim("third", "third-level claim", [], ["derived"])
        invalidated = self.store.revise_evidence("ev1", "corrected observation")
        self.assertEqual(invalidated, ["base", "derived", "third"])
        snapshot = self.store.snapshot()
        self.assertTrue(all(snapshot["claims"][key]["status"] == "unknown" for key in invalidated))

    def test_evidence_revision_rejects_blank_provenance_without_mutation(self):
        self.store.add_evidence("ev1", "original", "source-A", "group-A")
        before = self.store.snapshot()
        for kwargs in ({"source": ""}, {"source": "   "},
                       {"independence_group": ""}, {"independence_group": "  "}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(CognitiveStateError):
                    self.store.revise_evidence("ev1", "replacement", **kwargs)
                self.assertEqual(self.store.snapshot(), before)

    def test_evidence_revision_rejects_non_string_provenance(self):
        self.store.add_evidence("ev1", "original", "source-A", "group-A")
        with self.assertRaises(CognitiveStateError):
            self.store.revise_evidence("ev1", "replacement", source=123)
        with self.assertRaises(CognitiveStateError):
            self.store.revise_evidence("ev1", "replacement", independence_group=[])
        self.assertEqual(self.store.snapshot()["evidence"]["ev1"]["content"], "original")

    def test_changing_validated_dependency_invalidates_dependents(self):
        self.store.add_evidence("ev1", "evidence", "source", "group")
        self.store.add_claim("base", "base claim", ["ev1"])
        self.store.set_claim_status("base", "validated", "reviewed")
        self.store.add_claim("derived", "derived claim", ["ev1"], ["base"])
        self.store.set_claim_status("derived", "validated", "reviewed")
        self.store.set_claim_status("base", "rejected", "new counterevidence")
        snapshot = self.store.snapshot()
        self.assertEqual(snapshot["claims"]["derived"]["status"], "unknown")

    def test_claim_cannot_reference_missing_evidence(self):
        with self.assertRaises(CognitiveStateError):
            self.store.add_claim("claim1", "claim", ["missing"])


if __name__ == "__main__":
    unittest.main()
