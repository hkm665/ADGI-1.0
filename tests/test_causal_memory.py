import tempfile
import unittest
from pathlib import Path

from adgi.causal_memory import (
    CausalMemoryError, CausalMemoryRuntime, MemoryRecord, MemoryHandle,
)


class CausalMemoryRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "memory.sqlite"
        self.runtime = CausalMemoryRuntime(self.path)
        self.scope = dict(subject="alice", purpose="answer", tenant_id="t1", domain_id="d1")

    def tearDown(self):
        self.runtime.close()
        self.temp.cleanup()

    def record(self, key, content, **kwargs):
        values = dict(tenant_id="t1", domain_id="d1", idempotency_key=key,
                      entity_type="FACT", content=content, source_refs=("source:1",),
                      importance=0.8, reliability=0.9, allowed_subjects=("alice",),
                      allowed_purposes=("answer",), decay_class="STABLE")
        values.update(kwargs)
        return MemoryRecord(**values)

    def test_write_is_idempotency_keyed_and_versioned(self):
        first = self.runtime.write(self.record("fact-1", "the sky is blue"))
        second = self.runtime.write(self.record("fact-1", "the sky appears blue"))
        self.assertEqual(first.memory_id, second.memory_id)
        self.assertEqual((first.version, second.version), (1, 2))
        old = self.runtime.get(first, **self.scope)
        new = self.runtime.get(second, **self.scope)
        self.assertEqual(old["status"], "SUPERSEDED")
        self.assertEqual(new["content"], "the sky appears blue")

    def test_causal_edges_require_evidence_and_epistemic_status(self):
        a = self.runtime.write(self.record("a", "heater enabled"))
        b = self.runtime.write(self.record("b", "room temperature increased"))
        with self.assertRaises(CausalMemoryError):
            self.runtime.link(a, b, "CAUSES", tenant_id="t1", domain_id="d1")
        edge = self.runtime.link(a, b, "CAUSES", tenant_id="t1", domain_id="d1",
                                 evidence_refs=("experiment:42",),
                                 epistemic_status="SUPPORTED", confidence=0.8)
        self.assertTrue(edge)

    def test_temporal_validity_excludes_expired_memory(self):
        handle = self.runtime.write(self.record(
            "temporary", "temporary access granted", decay_class="STABLE",
            valid_from="2026-01-01T00:00:00+00:00",
            valid_to="2026-01-02T00:00:00+00:00"))
        result = self.runtime.search("temporary access", **self.scope,
                                     token_budget=100,
                                     target_time="2026-01-03T00:00:00+00:00")
        self.assertEqual(result.items, [])

    def test_search_loads_direct_memory_under_token_budget(self):
        self.runtime.write(self.record("one", "ADGI causal memory engine"))
        self.runtime.write(self.record("two", "unrelated kitchen inventory"))
        result = self.runtime.search("causal memory", **self.scope, token_budget=100)
        self.assertEqual(len(result.items), 1)
        self.assertEqual(result.items[0]["idempotency_key"], "one")
        self.assertGreater(result.tokens_used, 0)

    def test_acl_is_checked_even_after_cache_warmup(self):
        allowed = {"value": True}
        runtime = CausalMemoryRuntime(
            self.path.with_name("acl.sqlite"),
            acl_checker=lambda item, subject, purpose: allowed["value"])
        try:
            handle = runtime.write(self.record("acl", "restricted secret"))
            runtime.get(handle, **self.scope)
            allowed["value"] = False
            with self.assertRaises(PermissionError):
                runtime.get(handle, **self.scope)
        finally:
            runtime.close()

    def test_tenant_isolation(self):
        handle = self.runtime.write(self.record("tenant", "private fact"))
        with self.assertRaises(KeyError):
            self.runtime.get(handle, subject="alice", purpose="answer",
                             tenant_id="t2", domain_id="d1")

    def test_correction_preserves_old_version_and_links_new_version(self):
        original = self.runtime.write(self.record("correct-me", "old value"))
        replacement = self.record("correct-me", "corrected value")
        corrected = self.runtime.correct(original, replacement, authority="owner",
                                          evidence_refs=("audit:9",))
        self.assertEqual(corrected.version, 2)
        old = self.runtime.get(original, **self.scope)
        new = self.runtime.get(corrected, **self.scope)
        self.assertEqual(old["content"], "old value")
        self.assertEqual(old["status"], "SUPERSEDED")
        self.assertEqual(new["metadata"]["correction_of"]["version"], 1)

    def test_feedback_changes_reuse_utility_not_reliability(self):
        handle = self.runtime.write(self.record("feedback", "useful fact", reuse_utility=0.0))
        self.runtime.feedback(handle, "helped", 1.0, "eval:1")
        item = self.runtime.get(handle, **self.scope)
        self.assertEqual(item["reuse_utility"], 1.0)
        self.assertEqual(item["reliability"], 0.9)
        self.assertEqual(item["confidence"], 0.5)

    def test_invalid_scores_and_empty_acl_are_rejected(self):
        with self.assertRaises(CausalMemoryError):
            self.runtime.write(self.record("bad-score", "bad", importance=1.5))
        with self.assertRaises(CausalMemoryError):
            self.runtime.write(self.record("bad-acl", "bad", allowed_subjects=()))

    def test_cache_keys_include_subject_purpose_and_policy_version(self):
        handle = self.runtime.write(self.record("cache", "cache value"))
        self.runtime.get(handle, **self.scope, policy_version="1")
        self.runtime.get(handle, **self.scope, policy_version="2")
        self.assertEqual(self.runtime.stats(tenant_id="t1", domain_id="d1")["cache_entries"], 2)


if __name__ == "__main__":
    unittest.main()
