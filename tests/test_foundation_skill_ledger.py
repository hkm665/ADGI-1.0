import json
import tempfile
import unittest
from pathlib import Path

from adgi.foundation_skill_ledger import (
    SkillLedgerError, _empty_ledger, add_candidate, load_active_skill,
    load_ledger, promote_skill, record_validation, rollback_skill,
    save_ledger, validate_skill, create_ledger_anchor, revoke_skill, verify_ledger_anchor,
)


def sample_skill(description="Validate a bounded user payload"):
    return {
        "skill_id": "payload-validation",
        "task_family": "json_payload_validation",
        "description": description,
        "input_schema": {"type": "object", "required": ["name"]},
        "output_schema": {"type": "object", "required": ["valid"]},
        "operators": [{"name": "require_fields", "config": {"fields": ["name"]}}],
        "preconditions": ["Input is a decoded JSON object."],
        "failure_boundaries": ["Does not validate authorization or database state."],
        "provenance": {
            "dataset_id": "foundation-test", "dataset_version": "1", "source_partition": "synthesis_input",
            "source_example_ids": ["train-001"], "source_example_hashes": ["a" * 64],
            "generator_id": "task-authoring-service", "code_version": "git:abc123",
            "dependency_version": "stdlib", "validator_version": "validator-v1",
        },
    }


class FoundationSkillLedgerTests(unittest.TestCase):
    def validate(self, ledger, artifact, **overrides):
        args = {
            "license_status": "approved_reuse",
            "content_review_status": "expert_approved",
            "verification_status": "passed",
            "oracle_id": "isolated-json-validator-v1",
            "evidence_ref": "sha256:independent-test-report",
            "oracle_kind": "json_schema",
            "generator_id": "task-authoring-service",
            "negative_case_passed": True,
            "negative_case_evidence_ref": "sha256:negative-case-report",
            "reviewer_id": "independent-reviewer-01",
            "reviewer_domain": "software-engineering",
            "review_evidence_ref": "sha256:expert-review-report",
            "validation_run_id": "validation-run-001",
            "validation_report_sha256": "d" * 64,
            "validation_dataset_sha256": "e" * 64,
            "validation_split": "validation",
            "validation_record_count": 12,
            "validation_pass_count": 12,
        }
        args.update(overrides)
        return record_validation(ledger, "payload-validation", artifact["version"], **args)

    def eligible(self, ledger, skill):
        artifact = add_candidate(ledger, skill)
        self.validate(ledger, artifact)
        return artifact

    def test_candidate_is_not_runtime_loadable_before_promotion(self):
        ledger = _empty_ledger()
        add_candidate(ledger, sample_skill())
        with self.assertRaises(SkillLedgerError):
            load_active_skill(ledger, "payload-validation")

    def test_unknown_operator_is_rejected(self):
        skill = sample_skill()
        skill["operators"] = [{"name": "execute_python", "config": {}}]
        with self.assertRaises(SkillLedgerError):
            validate_skill(skill)

    def test_candidate_creation_with_missing_parent_is_atomic(self):
        ledger = _empty_ledger()
        with self.assertRaises(SkillLedgerError):
            add_candidate(ledger, sample_skill(), parent_version="v404")
        self.assertNotIn("payload-validation", ledger["skills"])
        self.assertEqual(ledger["ledger_revision"], 0)

    def test_validation_partition_cannot_be_used_as_skill_training_lineage(self):
        skill = sample_skill()
        skill["provenance"]["source_partition"] = "validation"
        with self.assertRaises(SkillLedgerError):
            add_candidate(_empty_ledger(), skill)

    def test_duplicate_training_record_hash_is_rejected(self):
        skill = sample_skill()
        skill["provenance"]["source_example_ids"] = ["train-001", "train-002"]
        skill["provenance"]["source_example_hashes"] = ["a" * 64, "a" * 64]
        with self.assertRaises(SkillLedgerError):
            add_candidate(_empty_ledger(), skill)

    def test_malformed_operator_config_is_rejected_at_artifact_creation(self):
        skill = sample_skill()
        skill["operators"] = [{"name": "range_check",
                               "config": {"field": "age", "minimum": "not-a-number"}}]
        with self.assertRaises(SkillLedgerError):
            add_candidate(_empty_ledger(), skill)


    def test_validation_requires_immutable_run_and_dataset_hashes(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaisesRegex(SkillLedgerError, "validation_report_sha256"):
            self.validate(ledger, artifact, validation_report_sha256="not-a-digest")
        self.assertEqual(artifact["state"], "synthesized")

    def test_validation_cannot_claim_pass_with_failed_records(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaisesRegex(SkillLedgerError, "every validation record"):
            self.validate(ledger, artifact, validation_pass_count=11)
        self.assertEqual(artifact["state"], "synthesized")

    def test_validation_evidence_must_name_validation_split(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaisesRegex(SkillLedgerError, "VALIDATION split"):
            self.validate(ledger, artifact, validation_split="train")

    def test_validation_requires_all_independent_gates(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaises(SkillLedgerError):
            self.validate(ledger, artifact, license_status="review_required")
        self.assertEqual(artifact["state"], "synthesized")

    def test_machine_pass_without_expert_review_is_not_eligible(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaises(SkillLedgerError):
            self.validate(ledger, artifact, content_review_status="pending")

    def test_negative_case_is_mandatory(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaises(SkillLedgerError):
            self.validate(ledger, artifact, negative_case_passed=False)

    def test_generator_cannot_be_its_own_oracle(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaises(SkillLedgerError):
            self.validate(ledger, artifact, oracle_id="task-authoring-service")

    def test_generator_must_match_skill_lineage(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaises(SkillLedgerError):
            self.validate(ledger, artifact, generator_id="unrelated-generator")

    def test_unknown_oracle_kind_is_rejected(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaises(SkillLedgerError):
            self.validate(ledger, artifact, oracle_kind="llm_self_judge")

    def test_reviewer_oracle_and_generator_must_be_distinct(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaises(SkillLedgerError):
            self.validate(ledger, artifact, reviewer_id="task-authoring-service")

    def test_promoted_skill_survives_clean_reload_and_hash_check(self):
        ledger = _empty_ledger()
        artifact = self.eligible(ledger, sample_skill())
        promote_skill(ledger, "payload-validation", artifact["version"],
                      approver="release-manager", approval_ref="approval-001")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            save_ledger(path, ledger)
            loaded = load_ledger(path)
            active = load_active_skill(loaded, "payload-validation")
        self.assertEqual(active["version"], "v1")
        self.assertEqual(active["artifact_sha256"], artifact["artifact_sha256"])
        self.assertEqual(active["skill"]["task_family"], "json_payload_validation")

    def test_duplicate_artifact_is_rejected(self):
        ledger = _empty_ledger()
        add_candidate(ledger, sample_skill())
        with self.assertRaises(SkillLedgerError):
            add_candidate(ledger, sample_skill())

    def test_new_version_requires_explicit_parent_and_can_be_rolled_back(self):
        ledger = _empty_ledger()
        first = self.eligible(ledger, sample_skill())
        promote_skill(ledger, "payload-validation", first["version"],
                      approver="release-manager", approval_ref="approval-001")
        second_skill = sample_skill("Validate a bounded user payload and reject extras")
        second = add_candidate(ledger, second_skill, parent_version="v1")
        self.validate(ledger, second, evidence_ref="sha256:independent-test-report-v2")
        promote_skill(ledger, "payload-validation", second["version"],
                      approver="release-manager", approval_ref="approval-002")
        rollback_skill(ledger, "payload-validation", target_version="v1",
                       approver="incident-commander", approval_ref="rollback-001")
        self.assertEqual(load_active_skill(ledger, "payload-validation")["version"], "v1")
        self.assertEqual(ledger["skills"]["payload-validation"]["v2"]["state"], "deprecated")

    def test_tampered_skill_is_rejected_on_reload(self):
        ledger = _empty_ledger()
        artifact = self.eligible(ledger, sample_skill())
        promote_skill(ledger, "payload-validation", artifact["version"],
                      approver="release-manager", approval_ref="approval-001")
        ledger["skills"]["payload-validation"]["v1"]["skill"]["description"] = "tampered"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            path.write_text(json.dumps(ledger), encoding="utf-8")
            with self.assertRaises(SkillLedgerError):
                load_ledger(path)

    def test_event_tampering_is_rejected(self):
        ledger = _empty_ledger()
        artifact = self.eligible(ledger, sample_skill())
        promote_skill(ledger, "payload-validation", artifact["version"],
                      approver="release-manager", approval_ref="approval-001")
        ledger["events"][0]["revision"] = 99
        with self.assertRaises(SkillLedgerError):
            load_active_skill(ledger, "payload-validation")

    def test_artifact_parent_metadata_is_covered_by_digest(self):
        ledger = _empty_ledger()
        first = self.eligible(ledger, sample_skill())
        promote_skill(ledger, "payload-validation", first["version"],
                      approver="release-manager", approval_ref="approval-001")
        second = add_candidate(ledger, sample_skill("A changed payload contract"), parent_version="v1")
        second["parent_version"] = None
        with self.assertRaises(SkillLedgerError):
            load_active_skill(ledger, "payload-validation")

    def test_artifact_evidence_tampering_is_rejected(self):
        ledger = _empty_ledger()
        artifact = self.eligible(ledger, sample_skill())
        promote_skill(ledger, "payload-validation", artifact["version"],
                      approver="release-manager", approval_ref="approval-001")
        ledger["skills"]["payload-validation"]["v1"]["evidence"]["oracle_id"] = "rewritten-oracle"
        with self.assertRaises(SkillLedgerError):
            load_active_skill(ledger, "payload-validation")

    def test_event_evidence_is_covered_by_hash_chain(self):
        ledger = _empty_ledger()
        artifact = self.eligible(ledger, sample_skill())
        promote_skill(ledger, "payload-validation", artifact["version"],
                      approver="release-manager", approval_ref="approval-001")
        ledger["events"][1]["evidence"]["oracle_id"] = "rewritten-oracle"
        with self.assertRaises(SkillLedgerError):
            load_active_skill(ledger, "payload-validation")

    def test_active_pointer_and_promoted_state_must_match(self):
        ledger = _empty_ledger()
        artifact = self.eligible(ledger, sample_skill())
        promote_skill(ledger, "payload-validation", artifact["version"],
                      approver="release-manager", approval_ref="approval-001")
        ledger["active"]["payload-validation"] = "v999"
        with self.assertRaises(SkillLedgerError):
            load_active_skill(ledger, "payload-validation")



    def test_unreachable_lifecycle_labels_are_not_accepted(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        for state in ("proposed", "validated"):
            forged = json.loads(json.dumps(ledger))
            forged["skills"]["payload-validation"]["v1"]["state"] = state
            from adgi.foundation_skill_ledger import _artifact_digest
            forged["skills"]["payload-validation"]["v1"]["artifact_sha256"] = _artifact_digest(
                forged["skills"]["payload-validation"]["v1"])
            with self.subTest(state=state), self.assertRaisesRegex(SkillLedgerError, "invalid lifecycle state"):
                load_active_skill(forged, "payload-validation")


    def test_validation_event_cannot_be_forged_with_malformed_report_hash_even_if_internal_hashes_recomputed(self):
        ledger = _empty_ledger()
        artifact = self.eligible(ledger, sample_skill())
        artifact["evidence"]["validation_report_sha256"] = "not-a-sha256"
        validation_event = next(event for event in ledger["events"]
                                if event["action"] == "validation_passed_eligible")
        validation_event["evidence"] = json.loads(json.dumps(artifact["evidence"]))
        from adgi.foundation_skill_ledger import _artifact_digest, _evidence_digest, _event_digest
        artifact["evidence_sha256"] = _evidence_digest(artifact["evidence"])
        artifact["artifact_sha256"] = _artifact_digest(artifact)
        previous = "GENESIS"
        for index, event in enumerate(ledger["events"], 1):
            event["revision"] = index
            event["previous_event_sha256"] = previous
            event["event_sha256"] = _event_digest(event)
            previous = event["event_sha256"]
        with self.assertRaisesRegex(SkillLedgerError, "validation_report_sha256"):
            load_active_skill(ledger, "payload-validation")

    def test_validation_event_evidence_is_not_aliased_to_artifact(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        self.validate(ledger, artifact)
        event = ledger["events"][-1]
        self.assertIsNot(artifact["evidence"], event["evidence"])
        artifact["evidence"]["post_validation_note"] = "mutable"
        self.assertNotIn("post_validation_note", event["evidence"])

    def test_promoted_state_requires_validation_and_promotion_events(self):
        ledger = _empty_ledger()
        artifact = self.eligible(ledger, sample_skill())
        promote_skill(ledger, "payload-validation", artifact["version"],
                      approver="release-manager", approval_ref="approval-001")
        forged = json.loads(json.dumps(ledger))
        forged["events"] = [event for event in forged["events"] if event["action"] != "validation_passed_eligible"]
        # Rebuild the remaining event chain to isolate the missing lifecycle proof.
        forged["ledger_revision"] = len(forged["events"])
        previous = "GENESIS"
        from adgi.foundation_skill_ledger import _event_digest
        for index, event in enumerate(forged["events"], 1):
            event["revision"] = index
            event["previous_event_sha256"] = previous
            event["event_sha256"] = _event_digest(event)
            previous = event["event_sha256"]
        with self.assertRaises(SkillLedgerError):
            load_active_skill(forged, "payload-validation")

    def test_promotion_event_is_bound_to_artifact_promotion_evidence(self):
        ledger = _empty_ledger()
        artifact = self.eligible(ledger, sample_skill())
        promote_skill(ledger, "payload-validation", artifact["version"],
                      approver="release-manager", approval_ref="approval-001")
        ledger["skills"]["payload-validation"]["v1"]["evidence"]["promotion"]["approver"] = "forged"
        from adgi.foundation_skill_ledger import _evidence_digest, _refresh_artifact_hash
        artifact = ledger["skills"]["payload-validation"]["v1"]
        artifact["evidence_sha256"] = _evidence_digest(artifact["evidence"])
        _refresh_artifact_hash(artifact)
        with self.assertRaises(SkillLedgerError):
            load_active_skill(ledger, "payload-validation")

    def test_rollback_to_current_active_version_is_rejected_without_event(self):
        ledger = _empty_ledger()
        artifact = self.eligible(ledger, sample_skill())
        promote_skill(ledger, "payload-validation", artifact["version"],
                      approver="release-manager", approval_ref="approval-001")
        before = len(ledger["events"])
        with self.assertRaisesRegex(SkillLedgerError, "rollback_to_active_version"):
            rollback_skill(ledger, "payload-validation", target_version="v1",
                           approver="incident-commander", approval_ref="rollback-noop")
        self.assertEqual(len(ledger["events"]), before)

    def test_revoke_active_skill_removes_runtime_pointer_and_is_audited(self):
        ledger = _empty_ledger()
        artifact = self.eligible(ledger, sample_skill())
        promote_skill(ledger, "payload-validation", artifact["version"],
                      approver="release-manager", approval_ref="approval-001")
        revoke_skill(ledger, "payload-validation", "v1", approver="security-owner",
                     reason="oracle evidence withdrawn", approval_ref="revoke-001")
        self.assertNotIn("payload-validation", ledger["active"])
        with self.assertRaises(SkillLedgerError):
            load_active_skill(ledger, "payload-validation")

    def test_external_hmac_anchor_detects_whole_ledger_rewrite(self):
        ledger = _empty_ledger()
        artifact = self.eligible(ledger, sample_skill())
        promote_skill(ledger, "payload-validation", artifact["version"],
                      approver="release-manager", approval_ref="approval-001")
        key = b"external-custodian-key-material-32-bytes-minimum"
        anchor = create_ledger_anchor(ledger, anchor_id="anchor-001",
                                      custodian_id="independent-custodian", key=key)
        self.assertTrue(verify_ledger_anchor(ledger, anchor, key=key))
        rewritten = json.loads(json.dumps(ledger))
        rewritten["events"][0]["at"] = "2020-01-01T00:00:00+00:00"
        previous = "GENESIS"
        from adgi.foundation_skill_ledger import _event_digest
        for event in rewritten["events"]:
            event["previous_event_sha256"] = previous
            event["event_sha256"] = _event_digest(event)
            previous = event["event_sha256"]
        with self.assertRaisesRegex(SkillLedgerError, "anchor"):
            verify_ledger_anchor(rewritten, anchor, key=key)

    def test_load_can_require_external_anchor(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.json"
            save_ledger(path, _empty_ledger())
            with self.assertRaisesRegex(SkillLedgerError, "anchor is required"):
                load_ledger(path, require_anchor=True)

    def test_ledger_write_is_atomic_and_round_trips(self):
        ledger = _empty_ledger()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "ledger.json"
            save_ledger(path, ledger)
            self.assertEqual(load_ledger(path)["ledger_revision"], 0)
            self.assertEqual(list(path.parent.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
