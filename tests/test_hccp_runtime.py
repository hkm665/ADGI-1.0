import unittest

from adgi.hccp_runtime import HCCPRuntime


class HCCPRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.runtime = HCCPRuntime()
        def count_context(context):
            turns = context["recent_turns"]
            evidence = context["active_older_evidence"]
            return (
                sum(len(item["text"].split()) for item in turns + evidence)
                + 2 * len(turns)
                + 2 * len(evidence)
            )
        self.count = count_context

    def test_recent_dialogue_is_verbatim_and_old_evidence_is_injected(self):
        self.runtime.append_turn(
            "s1", "t1", "我们预算是100元",
            evidence_records=[{
                "id": "budget-1", "text": "预算是100元", "kind": "fact",
                "claim_key": "budget", "importance": 1.0,
            }],
        )
        self.runtime.append_turn("s1", "t2", "请按这个预算安排。", role="user")
        self.runtime.append_turn("s1", "t3", "好的，我会按预算安排。", role="assistant")
        result = self.runtime.materialize(
            "s1", token_budget=30, token_counter=self.count,
            tokenizer_fingerprint="test-tokenizer-v1",
            chat_template_fingerprint="test-chat-template-v1", recent_turn_limit=2,
        )
        self.assertEqual([x["turn_id"] for x in result["recent_turns"]], ["t2", "t3"])
        self.assertEqual(result["recent_turns"][0]["text"], "请按这个预算安排。")
        self.assertEqual([x["id"] for x in result["active_older_evidence"]], ["budget-1"])

    def test_correction_updates_old_evidence_but_preserves_recent_raw_turn(self):
        self.runtime.append_turn(
            "s1", "t1", "库存100",
            evidence_records=[{
                "id": "stock-old", "text": "库存100", "kind": "fact",
                "claim_key": "stock",
            }],
        )
        self.runtime.append_turn(
            "s1", "t2", "更正，库存是80",
            evidence_records=[{
                "id": "stock-new", "text": "库存80", "kind": "correction",
                "claim_key": "stock", "supersedes": ["stock-old"],
            }],
        )
        result = self.runtime.materialize(
            "s1", token_budget=20, token_counter=self.count,
            tokenizer_fingerprint="test-tokenizer-v1",
            chat_template_fingerprint="test-chat-template-v1", recent_turn_limit=1,
        )
        self.assertEqual([x["text"] for x in result["recent_turns"]], ["更正，库存是80"])
        self.assertEqual(result["active_older_evidence"], [])
        self.assertEqual(result["lineage"][0]["state"], "superseded")

    def test_identical_turn_replay_is_idempotent_but_conflicting_replay_fails(self):
        self.runtime.append_turn("s1", "t1", "hello")
        self.assertEqual(self.runtime.append_turn("s1", "t1", "hello")["status"], "already_present")
        with self.assertRaisesRegex(ValueError, "different content"):
            self.runtime.append_turn("s1", "t1", "different")

    def test_materialized_output_cannot_mutate_stored_session_state(self):
        self.runtime.append_turn(
            "s1", "t1", "原始对话",
            evidence_records=[{
                "id": "fact", "text": "原始事实", "kind": "fact",
                "source": {"origin": "user"},
            }],
        )
        first = self.runtime.materialize(
            "s1", token_budget=20, token_counter=self.count,
            tokenizer_fingerprint="test-tokenizer-v1",
            chat_template_fingerprint="test-chat-template-v1",
            recent_turn_limit=1,
        )
        first["recent_turns"][0]["text"] = "被篡改"
        first["lineage"][0]["source"]["origin"] = "tampered"
        second = self.runtime.materialize(
            "s1", token_budget=20, token_counter=self.count,
            tokenizer_fingerprint="test-tokenizer-v1",
            chat_template_fingerprint="test-chat-template-v1",
            recent_turn_limit=1,
        )
        self.assertEqual(second["recent_turns"][0]["text"], "原始对话")
        self.assertEqual(second["lineage"][0]["source"]["origin"], "user")

    def test_sessions_are_isolated(self):
        self.runtime.append_turn(
            "s1", "t1", "secret context",
            evidence_records=[{"id": "fact", "text": "secret", "kind": "fact"}],
        )
        result = self.runtime.materialize(
            "s2", token_budget=10, token_counter=self.count,
            tokenizer_fingerprint="test-tokenizer-v1",
            chat_template_fingerprint="test-chat-template-v1",
        )
        self.assertEqual(result["recent_turns"], [])
        self.assertEqual(result["active_older_evidence"], [])

    def test_recent_verbatim_turns_are_never_silently_pruned(self):
        self.runtime.append_turn("s1", "t1", "one two three four")
        with self.assertRaisesRegex(ValueError, "recent verbatim conversation exceeds"):
            self.runtime.materialize(
                "s1", token_budget=2, token_counter=self.count,
            tokenizer_fingerprint="test-tokenizer-v1",
            chat_template_fingerprint="test-chat-template-v1",
                recent_turn_limit=1,
            )

    def test_protected_older_fact_is_not_silently_pruned_by_budget(self):
        self.runtime.append_turn(
            "s1", "t1", "历史预算信息",
            evidence_records=[{
                "id": "budget", "text": "预算一百元", "kind": "constraint",
            }],
        )
        self.runtime.append_turn("s1", "t2", "继续讨论")
        with self.assertRaisesRegex(ValueError, "protected older evidence exceeds"):
            self.runtime.materialize(
                "s1", token_budget=4, token_counter=self.count,
            tokenizer_fingerprint="test-tokenizer-v1",
            chat_template_fingerprint="test-chat-template-v1",
                recent_turn_limit=1,
            )

    def test_evidence_from_recent_turn_is_not_injected_twice(self):
        self.runtime.append_turn(
            "s1", "t1", "库存100",
            evidence_records=[{
                "id": "stock", "text": "库存100", "kind": "fact",
                "claim_key": "stock",
            }],
        )
        result = self.runtime.materialize(
            "s1", token_budget=10, token_counter=self.count,
            tokenizer_fingerprint="test-tokenizer-v1",
            chat_template_fingerprint="test-chat-template-v1", recent_turn_limit=1,
        )
        self.assertEqual(result["active_older_evidence"], [])
        self.assertEqual(result["metrics"]["recent_verbatim_turn_count"], 1)

    def test_older_evidence_keeps_conversation_append_order(self):
        self.runtime.append_turn(
            "s1", "t1", "先记录第二个字典序ID",
            evidence_records=[{
                "id": "z-first", "text": "先发生", "kind": "background",
                "importance": 0.5,
            }],
        )
        self.runtime.append_turn(
            "s1", "t2", "再记录第一个字典序ID",
            evidence_records=[{
                "id": "a-second", "text": "后发生", "kind": "background",
                "importance": 0.5,
            }],
        )
        result = self.runtime.materialize(
            "s1", token_budget=30, token_counter=self.count,
            tokenizer_fingerprint="test-tokenizer-v1",
            chat_template_fingerprint="test-chat-template-v1",
            recent_turn_limit=0,
        )
        self.assertEqual(
            [item["id"] for item in result["active_older_evidence"]],
            ["z-first", "a-second"],
        )

    def test_recent_duplicate_alias_does_not_reinject_older_canonical_fact(self):
        self.runtime.append_turn(
            "s1", "t1", "预算100元",
            evidence_records=[{
                "id": "budget-old", "text": "预算100元", "kind": "fact",
                "claim_key": "budget",
            }],
        )
        self.runtime.append_turn(
            "s1", "t2", "预算100元，按这个执行",
            evidence_records=[{
                "id": "budget-recent", "text": "预算100元", "kind": "fact",
                "claim_key": "budget",
            }],
        )
        result = self.runtime.materialize(
            "s1", token_budget=20, token_counter=self.count,
            tokenizer_fingerprint="test-tokenizer-v1",
            chat_template_fingerprint="test-chat-template-v1",
            recent_turn_limit=1,
        )
        self.assertEqual(result["active_older_evidence"], [])

    def test_assistant_or_model_candidate_evidence_requires_independent_verification(self):
        with self.assertRaisesRegex(ValueError, "independent evidence_verifier"):
            self.runtime.append_turn(
                "s1", "assistant-1", "我认为库存100",
                role="assistant",
                evidence_records=[{
                    "id": "assistant-fact", "text": "库存100", "kind": "fact",
                }],
            )
        with self.assertRaisesRegex(ValueError, "independent evidence_verifier"):
            self.runtime.append_turn(
                "s1", "user-1", "库存100",
                evidence_records=[{
                    "id": "candidate", "text": "库存100", "kind": "fact",
                    "origin": "model_candidate", "verified": True,
                }],
            )

        approved_runtime = HCCPRuntime(
            evidence_verifier=lambda item: item.get("text") == "库存100"
        )
        result = approved_runtime.append_turn(
            "s1", "assistant-2", "已验证的历史事实",
            role="assistant",
            evidence_records=[{
                "id": "verified-fact", "text": "库存100", "kind": "fact",
            }],
        )
        self.assertEqual(result["status"], "appended")

    def test_correction_cannot_reference_unknown_evidence(self):
        with self.assertRaisesRegex(ValueError, "unknown prior evidence"):
            self.runtime.append_turn(
                "s1", "t1", "更正",
                evidence_records=[{
                    "id": "new", "text": "new", "kind": "correction",
                    "claim_key": "x", "supersedes": ["missing"],
                }],
            )

    def test_clear_session_does_not_clear_other_sessions(self):
        self.runtime.append_turn("s1", "t1", "first")
        self.runtime.append_turn("s2", "t1", "second")
        self.runtime.clear_session("s1")
        result = self.runtime.materialize(
            "s2", token_budget=10, token_counter=self.count,
            tokenizer_fingerprint="test-tokenizer-v1",
            chat_template_fingerprint="test-chat-template-v1",
        )
        self.assertEqual(result["recent_turns"][0]["text"], "second")


if __name__ == "__main__":
    unittest.main()
