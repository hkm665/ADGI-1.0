import unittest

from adgi.knowledge_assimilation import (
    KnowledgeAtom,
    KnowledgeDestination,
    build_parameter_candidate_manifest,
    route_knowledge_atom,
)


def atom(**overrides):
    values = {
        "atom_id": "a-1",
        "content": "A reusable reasoning principle.",
        "knowledge_kind": "principle",
        "source_ref": "reviewed-source:1",
        "confidence": 0.99,
        "verification_status": "verified",
        "domain": "reasoning",
        "generalizability": 0.92,
        "update_frequency": "low",
        "privacy_class": "public",
        "human_reviewed": True,
    }
    values.update(overrides)
    return KnowledgeAtom(**values)


class SelectiveKnowledgeRoutingTests(unittest.TestCase):
    def test_verified_transferable_principle_becomes_parameter_candidate(self):
        decision = route_knowledge_atom(atom())
        self.assertEqual(decision.destination, KnowledgeDestination.PARAMETER_CANDIDATE.value)
        self.assertTrue(decision.eligible_for_parameter_learning)

    def test_verified_semantic_foundation_can_be_absorbed(self):
        decision = route_knowledge_atom(atom(knowledge_kind="semantic_foundation"))
        self.assertEqual(decision.destination, KnowledgeDestination.PARAMETER_CANDIDATE.value)

    def test_versioned_fact_is_externalized(self):
        decision = route_knowledge_atom(atom(
            knowledge_kind="versioned_fact", version="v3"
        ))
        self.assertEqual(decision.destination, KnowledgeDestination.VERSIONED_STORE.value)
        self.assertFalse(decision.eligible_for_parameter_learning)

    def test_dynamic_state_is_not_absorbed_into_weights(self):
        decision = route_knowledge_atom(atom(
            knowledge_kind="dynamic_state", update_frequency="high"
        ))
        self.assertEqual(decision.destination, KnowledgeDestination.DYNAMIC_STORE.value)

    def test_task_context_goes_to_working_memory(self):
        decision = route_knowledge_atom(atom(knowledge_kind="task_context"))
        self.assertEqual(decision.destination, KnowledgeDestination.WORKING_MEMORY.value)

    def test_low_confidence_or_unreviewed_candidate_is_quarantined(self):
        for changed in (
            {"confidence": 0.80},
            {"verification_status": "candidate"},
            {"human_reviewed": False},
            {"generalizability": 0.50},
        ):
            with self.subTest(changed=changed):
                decision = route_knowledge_atom(atom(**changed))
                self.assertEqual(decision.destination, KnowledgeDestination.QUARANTINE.value)

    def test_scoped_or_expiring_knowledge_is_not_parameter_candidate(self):
        for changed in (
            {"valid_from": "2026-01-01"},
            {"valid_until": "2027-01-01"},
            {"spatial_scope": "Amsterdam"},
            {"subject_scope": "company:acme"},
        ):
            with self.subTest(changed=changed):
                decision = route_knowledge_atom(atom(**changed))
                self.assertEqual(decision.destination, KnowledgeDestination.VERSIONED_STORE.value)

    def test_license_metadata_is_validated_but_does_not_authorize_training(self):\n        candidate = atom(license_status="cc_by", license_ref="license:source-1")\n        manifest = build_parameter_candidate_manifest([candidate])\n        self.assertEqual(manifest["eligible_count"], 1)\n        self.assertFalse(manifest["training_authorized"])\n        with self.assertRaisesRegex(ValueError, "license_status"):\n            route_knowledge_atom(atom(license_status="unknown-license"))\n\n    def test_internal_atoms_need_explicit_training_approval(self):
        decision = route_knowledge_atom(atom(privacy_class="internal"))
        self.assertEqual(decision.destination, KnowledgeDestination.QUARANTINE.value)
        approved = route_knowledge_atom(atom(
            privacy_class="internal", internal_training_approved=True
        ))
        self.assertEqual(approved.destination, KnowledgeDestination.PARAMETER_CANDIDATE.value)

    def test_restricted_and_contradicted_atoms_are_quarantined(self):
        for changed in (
            {"privacy_class": "restricted"},
            {"verification_status": "contradicted"},
        ):
            with self.subTest(changed=changed):
                decision = route_knowledge_atom(atom(**changed))
                self.assertEqual(decision.destination, KnowledgeDestination.QUARANTINE.value)

    def test_manifest_contains_only_eligible_atoms_and_is_deterministic(self):
        eligible = atom(atom_id="stable")
        dynamic = atom(
            atom_id="weather", knowledge_kind="dynamic_state", update_frequency="high"
        )
        first = build_parameter_candidate_manifest([dynamic, eligible])
        second = build_parameter_candidate_manifest([eligible, dynamic])
        self.assertEqual(first["eligible_count"], 1)
        self.assertEqual(first["eligible_atoms"][0]["atom_id"], "stable")
        self.assertEqual(first["manifest_sha256"], second["manifest_sha256"])
        self.assertFalse(first["training_authorized"])

    def test_duplicate_ids_and_invalid_metadata_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_parameter_candidate_manifest([atom(), atom()])
        with self.assertRaisesRegex(ValueError, "confidence"):
            route_knowledge_atom(atom(confidence=float("nan")))


if __name__ == "__main__":
    unittest.main()
