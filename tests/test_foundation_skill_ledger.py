import json
import tempfile
import unittest
from pathlib import Path

from adgi.foundation_skill_ledger import (
    SkillLedgerError, _empty_ledger, add_candidate, load_active_skill,
    load_ledger, promote_skill, record_validation, rollback_skill,
    save_ledger, validate_skill,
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
        "provenance": {"dataset_id": "foundation-test", "dataset_version": "1",
                       "split": "train", "training_record_ids": ["train-001"],
                       "training_record_hashes": ["a" * 64],
                       "generator_id": "task-authoring-service",
                       "code_version": "git:abc123", "dependency_version": "stdlib",
                       "validator_version": "validator-v1"},
    }


class FoundationSkillLedgerTests(unittest.TestCase):
    def eligible(self, ledger, skill):
        artifact = add_candidate(ledger, skill)
        record_validation(
            ledger, skill["skill_id"], artifact["version"],
            license_status="approved_reuse",
            content_review_status="expert_approved",
            verification_status="passed",
            oracle_id="isolated-json-validator-v1",
            evidence_ref="sha256:independent-test-report",
            oracle_kind="json_schema", generator_id="task-authoring-service",
            negative_case_passed=True, negative_case_evidence_ref="sha256:negative-case-report",
            reviewer_id="independent-reviewer-01", reviewer_domain="software-engineering",
            review_evidence_ref="sha256:expert-review-report",
        )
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
        skill["provenance"]["split"] = "validation"
        with self.assertRaises(SkillLedgerError):
            add_candidate(_empty_ledger(), skill)

    def test_malformed_operator_config_is_rejected_at_artifact_creation(self):
        skill = sample_skill()
        skill["operators"] = [{"name": "range_check",
                               "config": {"field": "age", "minimum": "not-a-number"}}]
        with self.assertRaises(SkillLedgerError):
            add_candidate(_empty_ledger(), skill)

    def test_validation_requires_all_independent_gates(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaises(SkillLedgerError):
            record_validation(
                ledger, "payload-validation", artifact["version"],
                license_status="review_required",
                content_review_status="expert_approved",
                verification_status="passed", oracle_id="oracle",
                evidence_ref="report", oracle_kind="json_schema", generator_id="task-authoring-service",
            negative_case_passed=True, negative_case_evidence_ref="sha256:negative-case-report",
            reviewer_id="independent-reviewer-01", reviewer_domain="software-engineering",
            review_evidence_ref="sha256:expert-review-report",
            )
        self.assertEqual(artifact["state"], "synthesized")

    def test_machine_pass_without_expert_review_is_not_eligible(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaises(SkillLedgerError):
            record_validation(
                ledger, "payload-validation", artifact["version"],
                license_status="approved_reuse",
                content_review_status="pending",
                verification_status="passed", oracle_id="oracle",
                evidence_ref="report", oracle_kind="json_schema", generator_id="task-authoring-service",
            negative_case_passed=True, negative_case_evidence_ref="sha256:negative-case-report",
            reviewer_id="independent-reviewer-01", reviewer_domain="software-engineering",
            review_evidence_ref="sha256:expert-review-report",
            )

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
        record_validation(
            ledger, "payload-validation", second["version"],
            license_status="approved_reuse",
            content_review_status="expert_approved",
            verification_status="passed", oracle_id="isolated-json-validator-v1",
            evidence_ref="sha256:independent-test-report-v2",
            oracle_kind="json_schema", generator_id="task-authoring-service",
            negative_case_passed=True, negative_case_evidence_ref="sha256:negative-case-report",
            reviewer_id="independent-reviewer-01", reviewer_domain="software-engineering",
            review_evidence_ref="sha256:expert-review-report",
        )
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

    def test_generator_cannot_be_its_own_oracle(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaises(SkillLedgerError):
            record_validation(
                ledger, "payload-validation", artifact["version"],
                license_status="approved_reuse", content_review_status="expert_approved",
                verification_status="passed", oracle_id="task-authoring-service",
                evidence_ref="report", oracle_kind="json_schema", generator_id="task-authoring-service",
                negative_case_passed=True, negative_case_evidence_ref="sha256:negative-case-report",
                reviewer_id="independent-reviewer-01", reviewer_domain="software-engineering",
                review_evidence_ref="sha256:expert-review-report",
            )

    def test_unknown_oracle_kind_is_rejected(self):
        ledger = _empty_ledger()
        artifact = add_candidate(ledger, sample_skill())
        with self.assertRaises(SkillLedgerError):
            record_validation(
                ledger, "payload-validation", artifact["version"],
                license_status="approved_reuse", content_review_status="expert_approved",
                verification_status="passed", oracle_id="oracle",
                evidence_ref="report", oracle_kind="llm_self_judge",
                generator_id="task-authoring-service", negative_case_passed=True,
                negative_case_evidence_ref="sha256:negative-case-report",
                reviewer_id="independent-reviewer-01", reviewer_domain="software-engineering",
                review_evidence_ref="sha256:expert-review-report",
            negative_case_passed=True, negative_case_evidence_ref="sha256:negative-case-report",
            reviewer_id="independent-reviewer-01", reviewer_domain="software-engineering",
            review_evidence_ref="sha256:expert-review-report",
            )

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

    def test_ledger_write_is_atomic_and_round_trips(self):
        ledger = _empty_ledger()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "ledger.json"
            save_ledger(path, ledger)
            self.assertEqual(load_ledger(path)["ledger_revision"], 0)
            self.assertEqual(list(path.parent.glob("*.tmp")), [])

if __name__ == "__main__":
    unittest.main()
