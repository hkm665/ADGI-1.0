import unittest
from adgi.dialogue_state import build_dialogue_state_proposal


def event(kind="correct", previous=None, new="市场部", status="resolved",
          target_status="resolved_user_turn", source="t2", scope="current_department"):
    return {"event_id": source, "source_turn_id": source,
            "source_interpretation_id": "i-" + source,
            "epistemic_status": "candidate_not_verified_fact",
            "target_validation": {"status": target_status},
            "update": {"update_type": kind, "status": status, "target_turn_id": "t1",
                       "target_field": "department", "previous_value": previous,
                       "new_value": new, "scope": scope}}


class DialogueStateProposalTests(unittest.TestCase):
    def test_resolved_correction_is_unapplied_candidate(self):
        result = build_dialogue_state_proposal([event()])
        self.assertEqual(result["items"][0]["status"], "candidate_pending_review")
        self.assertFalse(result["applied"])
        self.assertFalse(result["world_state_mutated"])
        self.assertEqual(result["dispatch_authority"], "none")

    def test_untrusted_or_unresolved_updates_need_clarification(self):
        result = build_dialogue_state_proposal([
            event(status="ambiguous"), event(target_status="unknown_target_turn", source="t3")])
        self.assertEqual(result["summary"]["unresolved_count"], 2)

    def test_sequential_revision_supersedes_candidate_only(self):
        result = build_dialogue_state_proposal([
            event(new="市场部"), event(previous="市场部", new="研发部", source="t3")])
        self.assertEqual([x["status"] for x in result["items"]],
                         ["superseded_candidate", "candidate_pending_review"])


    def test_missing_or_empty_scope_remains_unresolved(self):
        for scope in (None, "", {}):
            with self.subTest(scope=scope):
                result = build_dialogue_state_proposal([
                    event(new="市场部", scope=scope),
                ])
                self.assertEqual(len(result["items"]), 1)
                self.assertEqual(result["items"][0]["status"], "needs_clarification")
                self.assertEqual(result["summary"]["unresolved_count"], 1)

    def test_updates_in_different_scopes_are_not_reconciled_as_revisions(self):
        result = build_dialogue_state_proposal([
            event(new="市场部", scope="current_department"),
            event(previous="市场部", new="研发部", source="t3", scope="historical_department"),
        ])
        self.assertEqual(
            [item["status"] for item in result["items"]],
            ["candidate_pending_review", "candidate_pending_review"],
        )
        self.assertEqual(result["summary"]["superseded_candidate_count"], 0)

    def test_divergent_updates_are_conflicted(self):
        result = build_dialogue_state_proposal([
            event(new="市场部"), event(new="研发部", source="t3")])
        self.assertEqual([x["status"] for x in result["items"]], ["conflicted", "conflicted"])
        self.assertEqual(result["summary"]["conflict_count"], 1)

    def test_incomplete_context_forces_candidate_clarification(self):
        result = build_dialogue_state_proposal([event()], context_complete=False)
        self.assertEqual(result["status"], "incomplete_requires_clarification")
        self.assertEqual(result["items"][0]["status"], "needs_clarification")
        self.assertFalse(result["context_complete"])

    def test_retraction_requires_matching_prior_candidate(self):
        result = build_dialogue_state_proposal([
            event(new="市场部"),
            event(kind="retract", previous="销售部", new=None, source="t3")])
        self.assertEqual(result["items"][1]["status"], "needs_clarification")
        self.assertEqual(result["summary"]["retracted_candidate_count"], 0)

    def test_retraction_is_not_applied(self):
        result = build_dialogue_state_proposal([
            event(new="市场部"), event(kind="retract", previous="市场部", new=None, source="t3")])
        self.assertEqual(result["items"][1]["status"], "retracted_candidate")
        self.assertFalse(result["applied"])


    def test_incomplete_context_downgrades_conflict_chain(self):
        result = build_dialogue_state_proposal([
            event(new="市场部"),
            event(new="研发部", source="t3"),
        ], context_complete=False)
        self.assertEqual(
            [item["status"] for item in result["items"]],
            ["needs_clarification", "needs_clarification"],
        )
        self.assertEqual(
            [item["pre_incomplete_status"] for item in result["items"]],
            ["conflicted", "conflicted"],
        )
        self.assertEqual(result["summary"]["conflict_count"], 0)
        self.assertTrue(result["reconciliation_suppressed"])

    def test_incomplete_context_downgrades_retraction_chain(self):
        result = build_dialogue_state_proposal([
            event(new="市场部"),
            event(kind="retract", previous="市场部", new=None, source="t3"),
        ], context_complete=False)
        self.assertEqual(
            [item["status"] for item in result["items"]],
            ["needs_clarification", "needs_clarification"],
        )
        self.assertEqual(result["summary"]["retracted_candidate_count"], 0)
        self.assertEqual(result["summary"]["superseded_candidate_count"], 0)


if __name__ == "__main__":
    unittest.main()
