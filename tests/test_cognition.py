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
        self.store.add_evidence("ev-third", "third-level supporting observation", "sensor-C", "group-C")
        self.store.add_claim("third", "third-level claim", ["ev-third"], ["derived"])
        invalidated = self.store.revise_evidence("ev1", "corrected observation")
        self.assertEqual(invalidated, ["base", "derived", "third"])
        snapshot = self.store.snapshot()
        self.assertTrue(all(snapshot["claims"][key]["status"] == "unknown" for key in invalidated))

    def test_evidence_revision_requires_explicit_reassessment_before_reuse(self):
        self.store.add_evidence("ev-base", "original observation", "sensor-A", "group-A")
        self.store.add_claim("base", "base claim", ["ev-base"])
        self.store.set_claim_status("base", "validated", "initial review")
        self.store.add_claim("derived", "derived claim", ["ev-base"], ["base"])
        self.store.set_claim_status("derived", "validated", "initial review")
        self.store.add_evidence("ev-third", "third-level supporting observation", "sensor-C", "group-C")
        self.store.add_claim("third", "third-level claim", ["ev-third"], ["derived"])
        self.store.set_claim_status("third", "validated", "initial review")
        affected = self.store.revise_evidence("ev-base", "corrected observation")
        self.assertEqual(affected, ["base", "derived", "third"])
        for claim_id in affected:
            with self.subTest(claim_id=claim_id):
                with self.assertRaises(CognitiveStateError):
                    self.store.set_claim_status(claim_id, "validated", "attempt without reassessment")
        self.store.data["claims"]["base"]["status"] = "conditional"
        result = self.store.find_reusable_knowledge("base claim")
        self.assertEqual(result["returned_count"], 0)
        self.assertEqual(result["excluded_claim_counts"]["evidence_reassessment_required"], 1)
        self.store.reassess_claim("base", "reviewed corrected source and provenance")
        self.store.set_claim_status("base", "validated", "revalidated after evidence review")
        self.store.reassess_claim("derived", "reviewed corrected evidence and restored dependency")
        self.store.set_claim_status("derived", "validated", "revalidated after dependency")
        self.store.reassess_claim("third", "reviewed dependency chain")
        self.store.set_claim_status("third", "validated", "revalidated after dependency chain")
        final = self.store.find_reusable_knowledge("base claim")
        self.assertGreaterEqual(final["returned_count"], 1)

    def test_strategy_experiences_require_independent_missions_for_positive_signal(self):
        self.store.record_strategy_experience(
            mission_id="mission-A", trigger="search_incomplete", action="increase_candidate_budget",
            context={"max_features": 2}, outcome="effective",
            before_fingerprint="before-A", after_fingerprint="after-A",
            assessment={"assessment_version": 2})
        first = self.store.find_strategy_experiences("search_incomplete", {"max_features": 2})
        self.assertEqual(first["action_signals"][0]["historical_signal"], "insufficient_or_mixed_evidence")
        self.store.record_strategy_experience(
            mission_id="mission-B", trigger="search_incomplete", action="increase_candidate_budget",
            context={"max_features": 2}, outcome="effective",
            before_fingerprint="before-B", after_fingerprint="after-B",
            assessment={"assessment_version": 2})
        repeated = self.store.find_strategy_experiences("search_incomplete", {"max_features": 2})
        self.assertEqual(repeated["action_signals"][0]["independent_mission_count"], 2)
        self.assertEqual(repeated["action_signals"][0]["historical_signal"],
                         "repeated_positive_signal_candidate_for_revalidation")
        self.assertFalse(repeated["action_signals"][0]["automatic_adoption"])
        reloaded = CognitiveStateStore(self.store.path)
        self.assertEqual(reloaded.summary()["strategy_experience_count"], 2)
        self.assertEqual(reloaded.find_strategy_experiences("search_incomplete")["matched_experience_count"], 2)
        with self.assertRaises(CognitiveStateError):
            self.store.record_strategy_experience(
                mission_id="mission-A", trigger="search_incomplete", action="increase_candidate_budget",
                context={"max_features": 2}, outcome="effective")

    def test_legacy_strategy_experiences_are_audited_but_excluded_from_policy(self):
        self.store.record_strategy_experience(
            mission_id="legacy-A", trigger="search_incomplete", action="increase_candidate_budget",
            context={"max_features": 1}, outcome="ineffective")
        self.store.record_strategy_experience(
            mission_id="modern-A", trigger="search_incomplete", action="increase_candidate_budget",
            context={"max_features": 1}, outcome="effective",
            assessment={"assessment_version": 2})
        result = self.store.find_strategy_experiences("search_incomplete", {"max_features": 1})
        self.assertEqual(result["matched_experience_count"], 1)
        self.assertEqual(result["excluded_legacy_experience_count"], 1)
        self.assertEqual(result["action_signals"][0]["historical_signal"], "insufficient_or_mixed_evidence")


    def test_strategy_experience_reports_repeated_negative_signal(self):
        for mission_id in ("failed-A", "failed-B"):
            self.store.record_strategy_experience(
                mission_id=mission_id, trigger="search_incomplete", action="increase_candidate_budget",
                context={"max_features": 1}, outcome="ineffective",
                assessment={"assessment_version": 2})
        result = self.store.find_strategy_experiences("search_incomplete", {"max_features": 1})
        self.assertEqual(result["action_signals"][0]["historical_signal"],
                         "repeated_negative_signal_candidate_for_replacement")
        self.assertEqual(result["action_signals"][0]["effectiveness_rate"], 0.0)

    def test_strategy_experience_rejects_non_json_assessment_without_mutation(self):
        before = self.store.snapshot()
        with self.assertRaises(CognitiveStateError):
            self.store.record_strategy_experience(
                mission_id="bad", trigger="search_incomplete", action="increase_candidate_budget",
                context={}, outcome="effective", assessment={"bad": object()})
        self.assertEqual(self.store.snapshot(), before)

    def test_evidence_revision_history_preserves_prior_content_and_provenance(self):
        self.store.add_evidence("ev1", "original measurement", "sensor-A", "group-A")
        self.store.revise_evidence("ev1", "corrected measurement", source="audit-B",
                                   independence_group="group-B")
        evidence = self.store.snapshot()["evidence"]["ev1"]
        self.assertEqual(evidence["revision"], 2)
        self.assertEqual(len(evidence["history"]), 2)
        self.assertEqual(evidence["history"][0]["content"], "original measurement")
        self.assertEqual(evidence["history"][0]["source"], "sensor-A")
        self.assertEqual(evidence["history"][1]["content"], "corrected measurement")
        self.assertEqual(evidence["history"][1]["source"], "audit-B")
        self.assertEqual(evidence["content"], "corrected measurement")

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

    def test_cross_task_retrieval_returns_provenance_and_reuse_boundary(self):
        self.store.add_evidence("ev1", "sensor confirms pressure drift under high load",
                                "sensor-A", "sensor-A")
        self.store.add_claim("mission:old:claim", "pressure drift increases under high load",
                             ["ev1"])
        self.store.set_claim_status("mission:old:claim", "conditional",
                                    "conditional on the tested operating range")
        result = self.store.find_reusable_knowledge("pressure drift high load")
        self.assertEqual(result["returned_count"], 1)
        item = result["results"][0]
        self.assertEqual(item["claim_id"], "mission:old:claim")
        self.assertEqual(item["evidence"][0]["source"], "sensor-A")
        self.assertIn("revalidate", item["reuse_rule"])
        self.assertIn("not semantic similarity", result["matching_method"])
        self.assertIn("does not alter candidate generation", result["transfer_boundary"])

    def test_cross_task_retrieval_excludes_unknown_and_rejected_claims(self):
        self.store.add_evidence("ev1", "pressure drift observed", "sensor-A", "sensor-A")
        self.store.add_claim("unknown", "pressure drift may be harmful", ["ev1"])
        self.store.add_claim("rejected", "pressure drift is harmless", ["ev1"])
        self.store.set_claim_status("rejected", "rejected", "counterevidence")
        result = self.store.find_reusable_knowledge("pressure drift")
        self.assertEqual(result["returned_count"], 0)
        self.assertEqual(result["excluded_claim_counts"]["candidate"], 1)
        self.assertEqual(result["excluded_claim_counts"]["rejected"], 1)

    def test_cross_task_retrieval_excludes_claims_with_unresolved_counterevidence_even_if_status_was_changed(self):
        self.store.add_evidence("support", "pressure remains stable", "sensor-A", "group-A")
        self.store.add_evidence("counter", "pressure instability observed", "audit-B", "group-B")
        self.store.add_claim("challenged", "pressure remains stable", ["support"])
        self.store.set_claim_status("challenged", "conditional", "initial conditional assessment")
        self.store.challenge_claim("challenged", "counter", "contradictory independent observation")
        with self.assertRaises(CognitiveStateError):
            self.store.set_claim_status("challenged", "conditional", "attempted reopen")
        # Simulate a legacy or manually corrupted record that bypassed the transition API.
        self.store.data["claims"]["challenged"]["status"] = "conditional"
        result = self.store.find_reusable_knowledge("pressure stable")
        self.assertEqual(result["returned_count"], 0)
        self.assertEqual(result["excluded_claim_counts"]["counterevidence_unresolved"], 1)

    def test_cross_task_retrieval_supports_chinese_queries(self):
        self.store.add_evidence("ev-cn", "高负荷条件下压力漂移增加", "传感器甲", "设备组甲")
        self.store.add_claim("claim-cn", "高负荷会导致压力漂移", ["ev-cn"])
        self.store.set_claim_status("claim-cn", "conditional", "仅在原测试工况下成立")
        result = self.store.find_reusable_knowledge("高负荷压力漂移")
        self.assertEqual(result["returned_count"], 1)
        self.assertEqual(result["results"][0]["claim_id"], "claim-cn")

    def test_scoped_retrieval_only_returns_matching_declared_scope(self):
        self.store.add_evidence("ev-scope", "pressure drift under high load", "sensor-A", "group-A")
        self.store.add_claim("claim-scoped", "pressure drift increases under high load",
                             ["ev-scope"], scope={"machine": "M1", "environment": "hot"})
        self.store.set_claim_status("claim-scoped", "conditional", "validated only in declared scope")
        same = self.store.find_reusable_knowledge(
            "pressure drift", target_scope={"machine": "M1", "environment": "hot"})
        self.assertEqual(same["returned_count"], 1)
        self.assertEqual(same["results"][0]["scope_assessment"], "exact_declared_scope_match")
        mismatch = self.store.find_reusable_knowledge(
            "pressure drift", target_scope={"machine": "M2", "environment": "hot"})
        self.assertEqual(mismatch["returned_count"], 0)
        self.assertEqual(mismatch["excluded_claim_counts"]["scope_mismatch"], 1)
        narrower = self.store.find_reusable_knowledge("pressure drift", target_scope={"machine": "M1"})
        self.assertEqual(narrower["returned_count"], 0)
        self.assertEqual(narrower["excluded_claim_counts"]["scope_unverified"], 1)
        broader = self.store.find_reusable_knowledge("pressure drift", target_scope={"machine": "M1", "environment": "hot", "site": "B"})
        self.assertEqual(broader["returned_count"], 0)
        self.assertEqual(broader["excluded_claim_counts"]["scope_unverified"], 1)

    def test_scoped_retrieval_excludes_legacy_or_incomplete_scope(self):
        self.store.add_evidence("ev-legacy", "pressure drift under high load", "sensor-A", "group-A")
        self.store.add_claim("claim-legacy", "pressure drift increases under high load", ["ev-legacy"])
        self.store.set_claim_status("claim-legacy", "conditional", "scope not recorded")
        result = self.store.find_reusable_knowledge(
            "pressure drift", target_scope={"machine": "M1"})
        self.assertEqual(result["returned_count"], 0)
        self.assertEqual(result["excluded_claim_counts"]["scope_unverified"], 1)

    def test_counterevidence_challenge_rejects_claim_and_invalidates_dependency_chain(self):
        self.store.add_evidence("support", "initial pressure stable", "sensor-A", "group-A")
        self.store.add_evidence("counter", "pressure instability observed", "audit-B", "group-B")
        self.store.add_claim("base", "pressure is stable", ["support"])
        self.store.set_claim_status("base", "validated", "initial validation")
        self.store.add_claim("derived", "stable pressure implies safe operation", ["support"], ["base"])
        self.store.set_claim_status("derived", "validated", "dependency validated")
        self.store.add_claim("third", "safe operation permits extended cycle", ["support"], ["derived"])
        self.store.set_claim_status("third", "validated", "dependency validated")
        invalidated = self.store.challenge_claim("base", "counter", "independent audit contradicts stability")
        snapshot = self.store.snapshot()
        self.assertEqual(invalidated, ["derived", "third"])
        self.assertEqual(snapshot["claims"]["base"]["status"], "rejected")
        self.assertEqual(snapshot["claims"]["base"]["counter_evidence_ids"], ["counter"])
        self.assertEqual(snapshot["claims"]["derived"]["status"], "unknown")
        self.assertEqual(snapshot["claims"]["third"]["status"], "unknown")
        self.assertEqual(snapshot["claims"]["base"]["status_history"][-1]["status"], "rejected")

    def test_challenged_claim_cannot_be_revalidated_without_explicit_rebuttal(self):
        self.store.add_evidence("support", "supporting pressure evidence", "sensor-A", "group-A")
        self.store.add_evidence("counter", "contradicting pressure evidence", "audit-B", "group-B")
        self.store.add_claim("claim", "pressure remains stable", ["support"])
        self.store.set_claim_status("claim", "validated", "initial review")
        self.store.challenge_claim("claim", "counter", "independent contradiction")
        with self.assertRaises(CognitiveStateError):
            self.store.set_claim_status("claim", "validated", "cannot ignore counterevidence")
        self.assertEqual(self.store.snapshot()["claims"]["claim"]["status"], "rejected")

    def test_independent_rebuttal_allows_explicit_reassessment(self):
        self.store.add_evidence("support", "supporting pressure evidence", "sensor-A", "group-A")
        self.store.add_evidence("counter", "contradicting pressure evidence", "audit-B", "group-B")
        self.store.add_evidence("rebuttal", "calibrated repeat measurement rebuts audit", "lab-C", "group-C")
        self.store.add_claim("claim", "pressure remains stable", ["support"])
        self.store.set_claim_status("claim", "validated", "initial review")
        self.store.challenge_claim("claim", "counter", "independent contradiction")
        with self.assertRaises(CognitiveStateError):
            self.store.resolve_counterevidence("claim", "counter", "rebutted",
                                               "same source cannot independently rebut", ["support"])
        self.store.resolve_counterevidence("claim", "counter", "rebutted",
                                           "independent calibrated measurement rebuts it", ["rebuttal"])
        self.store.set_claim_status("claim", "validated", "reassessed after rebuttal")
        saved = self.store.snapshot()["claims"]["claim"]
        self.assertEqual(saved["status"], "validated")
        self.assertEqual(saved["counter_evidence_resolutions"]["counter"]["disposition"], "rebutted")

    def test_accepted_counterevidence_keeps_claim_blocked_from_validation(self):
        self.store.add_evidence("support", "supporting evidence", "sensor-A", "group-A")
        self.store.add_evidence("counter", "strong counter evidence", "audit-B", "group-B")
        self.store.add_claim("claim", "claim", ["support"])
        self.store.set_claim_status("claim", "validated", "initial review")
        self.store.challenge_claim("claim", "counter", "counterexample")
        self.store.resolve_counterevidence("claim", "counter", "accepted",
                                           "counterevidence is confirmed")
        with self.assertRaises(CognitiveStateError):
            self.store.set_claim_status("claim", "validated", "must remain blocked")

    def test_challenge_claim_rejects_duplicate_or_missing_counterevidence(self):
        self.store.add_evidence("support", "supporting observation", "sensor-A", "group-A")
        self.store.add_claim("claim", "a claim", ["support"])
        with self.assertRaises(CognitiveStateError):
            self.store.challenge_claim("claim", "missing", "counter")
        self.store.add_evidence("counter", "contradicting observation", "audit-B", "group-B")
        self.store.challenge_claim("claim", "counter", "contradiction")
        with self.assertRaises(CognitiveStateError):
            self.store.challenge_claim("claim", "counter", "duplicate")

    def test_claim_status_history_records_counterevidence_invalidation(self):
        self.store.add_evidence("ev-history", "initial pressure measurement", "sensor-A", "group-A")
        self.store.add_claim("claim-history", "pressure remains stable", ["ev-history"])
        self.store.set_claim_status("claim-history", "validated", "initial review")
        self.store.set_claim_status("claim-history", "rejected", "counterevidence disproved it")
        history = self.store.snapshot()["claims"]["claim-history"]["status_history"]
        self.assertEqual([item["status"] for item in history],
                         ["candidate", "validated", "rejected"])
        self.assertIn("counterevidence", history[-1]["reason"])

    def test_claim_scope_rejects_invalid_dimensions(self):
        self.store.add_evidence("ev-invalid-scope", "evidence", "sensor-A", "group-A")
        with self.assertRaises(CognitiveStateError):
            self.store.add_claim("bad-scope", "claim", ["ev-invalid-scope"], scope={"": "M1"})
        with self.assertRaises(CognitiveStateError):
            self.store.add_claim("bad-scope-2", "claim", ["ev-invalid-scope"], scope={"machine": ""})

    def test_cross_task_retrieval_rejects_empty_or_invalid_queries(self):
        for query in ("", "   ", "!!!"):
            with self.subTest(query=query):
                with self.assertRaises(CognitiveStateError):
                    self.store.find_reusable_knowledge(query)
        with self.assertRaises(CognitiveStateError):
            self.store.find_reusable_knowledge("pressure", limit=0)

    def test_knowledge_transfer_creates_new_candidate_with_fresh_evidence(self):
        self.store.add_evidence("old-ev", "old pressure measurement", "sensor-old", "old-group")
        self.store.add_claim("old-claim", "pressure drift increases under high load",
                             ["old-ev"], scope={"machine": "M1", "process": "etch"})
        self.store.set_claim_status("old-claim", "validated", "validated in source task")
        self.store.add_evidence("new-ev", "new independent pressure measurement",
                                "sensor-new", "new-group")
        transferred = self.store.propose_knowledge_transfer(
            "old-claim", "new-claim",
            {"machine": "M1", "process": "etch", "site": "B"},
            ["new-ev"], "test transfer in a new site with fresh measurements",
        )
        self.assertEqual(transferred["status"], "candidate")
        self.assertEqual(transferred["evidence_ids"], ["new-ev"])
        self.assertEqual(transferred["transfer"]["source_claim_id"], "old-claim")
        self.assertFalse(transferred["transfer"]["status_inherited"])
        self.assertEqual(self.store.snapshot()["claims"]["old-claim"]["status"], "validated")

    def test_knowledge_transfer_rejects_source_claim_without_declared_scope(self):
        self.store.add_evidence("old-ev", "old measurement", "sensor-old", "old-group")
        self.store.add_claim("old-claim", "unscoped claim", ["old-ev"])
        self.store.set_claim_status("old-claim", "conditional", "scope was never recorded")
        self.store.add_evidence("new-ev", "new measurement", "sensor-new", "new-group")
        with self.assertRaises(CognitiveStateError):
            self.store.propose_knowledge_transfer(
                "old-claim", "transferred", {"machine": "M1"},
                ["new-ev"], "must not invent applicability for an unscoped claim",
            )
        self.assertNotIn("transferred", self.store.snapshot()["claims"])

    def test_knowledge_transfer_rejects_claim_with_unresolved_counterevidence(self):
        self.store.add_evidence("support", "supporting measurement", "sensor-A", "group-A")
        self.store.add_evidence("counter", "contradicting measurement", "audit-B", "group-B")
        self.store.add_evidence("new-ev", "new task measurement", "sensor-C", "group-C")
        self.store.add_claim("old-claim", "scoped claim", ["support"], scope={"machine": "M1"})
        self.store.set_claim_status("old-claim", "validated", "initial review")
        self.store.challenge_claim("old-claim", "counter", "independent contradiction")
        # A rejected claim cannot be reopened while its counterevidence is unresolved.
        with self.assertRaises(CognitiveStateError):
            self.store.set_claim_status("old-claim", "conditional", "provisional reconsideration")
        with self.assertRaises(CognitiveStateError):
            self.store.propose_knowledge_transfer(
                "old-claim", "transferred", {"machine": "M1"},
                ["new-ev"], "unresolved contradiction blocks reuse",
            )
        self.assertNotIn("transferred", self.store.snapshot()["claims"])

    def test_knowledge_transfer_rejects_scope_mismatch_or_missing_dimensions(self):
        self.store.add_evidence("old-ev", "old measurement", "sensor-old", "old-group")
        self.store.add_claim("old-claim", "claim", ["old-ev"],
                             scope={"machine": "M1", "process": "etch"})
        self.store.set_claim_status("old-claim", "conditional", "conditional source")
        self.store.add_evidence("new-ev", "new measurement", "sensor-new", "new-group")
        with self.assertRaises(CognitiveStateError):
            self.store.propose_knowledge_transfer(
                "old-claim", "mismatch", {"machine": "M2", "process": "etch"},
                ["new-ev"], "mismatch must fail",
            )
        with self.assertRaises(CognitiveStateError):
            self.store.propose_knowledge_transfer(
                "old-claim", "incomplete", {"machine": "M1"},
                ["new-ev"], "missing dimension must fail",
            )
        self.assertNotIn("mismatch", self.store.snapshot()["claims"])
        self.assertNotIn("incomplete", self.store.snapshot()["claims"])

    def test_knowledge_transfer_requires_new_independence_group(self):
        self.store.add_evidence("old-ev", "old pressure measurement", "sensor-old", "shared-sensor")
        self.store.add_claim("old-claim", "pressure drift increases", ["old-ev"],
                             scope={"machine": "M1"})
        self.store.set_claim_status("old-claim", "conditional", "conditional in source scope")
        self.store.add_evidence("new-ev", "new pressure measurement", "sensor-old", "shared-sensor")
        with self.assertRaises(CognitiveStateError):
            self.store.propose_knowledge_transfer(
                "old-claim", "unsafe-transfer", {"machine": "M1"},
                ["new-ev"], "same independence group cannot independently confirm transfer",
            )
        self.assertNotIn("unsafe-transfer", self.store.snapshot()["claims"])

    def test_evidence_integrity_report_detects_exact_duplicates_and_shared_sources(self):
        self.store.add_evidence("ev-a", "  Pressure   Drift observed ", "sensor-A", "group-A")
        self.store.add_evidence("ev-b", "pressure drift OBSERVED", "sensor-A-copy", "group-A")
        self.store.add_evidence("ev-c", "independent audit confirms a separate reading", "audit-B", "group-B")
        self.store.add_claim("claim-integrity", "pressure drift", ["ev-a", "ev-b", "ev-c"])
        report = self.store.evidence_integrity_report("claim-integrity")
        self.assertEqual(report["unique_content_count"], 2)
        self.assertEqual(len(report["exact_duplicate_clusters"]), 1)
        self.assertEqual(report["exact_duplicate_clusters"][0]["evidence_ids"], ["ev-a", "ev-b"])
        self.assertEqual(report["independent_group_count"], 2)
        self.assertIn("not cryptographic", report["limitations"][1])

    def test_knowledge_transfer_rejects_reuse_of_source_evidence(self):
        self.store.add_evidence("old-ev", "old measurement", "sensor-old", "old-group")
        self.store.add_claim("old-claim", "claim", ["old-ev"],
                             scope={"machine": "M1"})
        self.store.set_claim_status("old-claim", "conditional", "conditional source")
        with self.assertRaises(CognitiveStateError):
            self.store.propose_knowledge_transfer(
                "old-claim", "copied-claim", {"machine": "M1"},
                ["old-ev"], "cannot reuse the source observation",
            )
        self.assertNotIn("copied-claim", self.store.snapshot()["claims"])

    def test_claim_cannot_reference_missing_evidence(self):
        with self.assertRaises(CognitiveStateError):
            self.store.add_claim("claim1", "claim", ["missing"])


if __name__ == "__main__":
    unittest.main()
