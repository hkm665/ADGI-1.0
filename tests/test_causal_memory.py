import json
from dataclasses import asdict
import tempfile
import unittest
import uuid
from unittest.mock import patch
from pathlib import Path

from adgi.causal_memory import (
    CausalMemoryError, CausalMemoryRuntime, MemoryRecord, MemoryHandle,
    model_visible_memory_item,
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


    def test_retrieval_token_count_mode_distinguishes_exact_and_approximate(self):
        default_result = self.runtime.search(
            "sky blue", **self.scope, token_budget=4096,
        )
        self.assertEqual(default_result.token_count_mode, "utf8_bytes_upper_bound")
        exact_runtime = CausalMemoryRuntime(
            self.path.with_name("exact-token-counter.sqlite"),
            token_counter=lambda serialized: len(serialized.split()),
        )
        try:
            exact_runtime.write(self.record("exact-token", "sky blue"))
            exact_result = exact_runtime.search(
                "sky blue", **self.scope, token_budget=4096,
            )
            self.assertEqual(exact_result.token_count_mode, "injected_projection_token_counter")
            self.assertEqual(
                exact_result.tokens_used,
                exact_runtime._count_model_tokens(exact_result.items),
            )
        finally:
            exact_runtime.close()



    def test_second_runtime_archive_invalidates_cached_final_materialization(self):
        handle = self.runtime.write(self.record("cross-runtime-archive", "current value"))
        self.runtime.get(handle, **self.scope)  # populate runtime A's hot cache
        other = CausalMemoryRuntime(self.path)
        try:
            other.archive(
                handle, tenant_id="t1", domain_id="d1", reason="cross-runtime invalidation",
            )
            # Exact-version get is an audit/history read and must reflect the
            # current canonical row, not the stale cached ACTIVE payload.
            self.assertEqual(self.runtime.get(handle, **self.scope)["status"], "ARCHIVED")
            with self.assertRaisesRegex(CausalMemoryError, "no longer current"):
                self.runtime.get(handle, **self.scope, current_only=True)
            result = self.runtime.materialize(
                (handle,), token_budget=4096, **self.scope,
            )
            self.assertEqual(result.items, [])
            self.assertEqual(result.omitted_due_to_budget, 1)
        finally:
            other.close()

    def test_second_runtime_acl_change_is_rechecked_after_cache_hit(self):
        handle = self.runtime.write(self.record("cross-runtime-acl", "restricted value"))
        self.runtime.get(handle, **self.scope)
        other = CausalMemoryRuntime(self.path)
        try:
            other._db.execute(
                "UPDATE memories SET allowed_subjects=? WHERE memory_id=? AND version=?",
                (json.dumps(["different-subject"]), handle.memory_id, handle.version),
            )
            other._db.commit()
            with self.assertRaisesRegex(PermissionError, "current ACL"):
                self.runtime.get(handle, **self.scope)
        finally:
            other.close()

    def test_get_and_materialize_recheck_valid_time_at_requested_as_of(self):
        handle = self.runtime.write(self.record(
            "valid-window", "valid only in the past",
            valid_from="2020-01-01T00:00:00+00:00",
            valid_to="2020-01-02T00:00:00+00:00",
        ))
        with self.assertRaisesRegex(CausalMemoryError, "not valid"):
            self.runtime.get(
                handle, target_time="2020-01-03T00:00:00+00:00", **self.scope,
            )
        # Materialization is a bounded selection API: invalid exact versions
        # are omitted and counted, while direct get remains diagnostic/raising.
        materialized = self.runtime.materialize(
            (handle,), token_budget=4096,
            target_time="2020-01-03T00:00:00+00:00", **self.scope,
        )
        self.assertEqual(materialized.items, [])
        self.assertEqual(materialized.handles, [])
        self.assertEqual(materialized.omitted_due_to_budget, 1)

    def test_search_passes_historical_target_time_to_final_get(self):
        handle = self.runtime.write(self.record("as-of-search", "target time anchor"))
        recorded_at = self.runtime.get(handle, **self.scope)["recorded_at"]
        observed = []
        original_get = self.runtime.get
        def recording_get(candidate, **kwargs):
            observed.append(kwargs.get("target_time"))
            return original_get(candidate, **kwargs)
        self.runtime.get = recording_get
        # The requested knowledge time must not precede the record's creation.
        target_time = recorded_at
        result = self.runtime.search(
            "target time anchor", **self.scope, token_budget=4096,
            target_time=target_time,
        )
        self.assertIn(handle, result.handles)
        self.assertTrue(observed)
        self.assertTrue(all(value == target_time for value in observed))



    def test_fallback_token_budget_is_conservative_for_repetition_chinese_and_relations(self):
        cases = [
            self.record("repeat-budget", "repeated " * 1000),
            self.record("chinese-budget", "汉字无空格重复" * 1000),
            self.record("json-budget", '{"nested":[1,2,3],"code":"x += 1;"}' * 100),
        ]
        for record in cases:
            projected = model_visible_memory_item(asdict(record))
            serialized = json.dumps({"items": [projected]}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            self.assertEqual(self.runtime._count_model_tokens([asdict(record)]), len(serialized))
            self.assertGreaterEqual(
                self.runtime._count_model_tokens([asdict(record)]),
                len(record.content.encode("utf-8")),
            )
        base = asdict(self.record("relation-budget", "anchor"))
        with_relation = dict(base)
        with_relation["causal_relations"] = [{
            "edge_type": "SUPPORTS", "epistemic_status": "DECLARED",
            "confidence": 0.8, "source": {"memory_id": "a", "version": 1},
            "target": {"memory_id": "b", "version": 1},
            "evidence_refs": ["source:one", "source:two"],
        }]
        self.assertGreater(
            self.runtime._count_model_tokens([with_relation]),
            self.runtime._count_model_tokens([base]),
        )


    def test_write_is_idempotency_keyed_and_versioned(self):
        first = self.runtime.write(self.record("fact-1", "the sky is blue"))
        retry = self.runtime.write(self.record("fact-1", "the sky is blue"))
        self.assertEqual(retry, first)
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
        with self.assertRaises(CausalMemoryError):
            self.runtime.link(a, b, "CAUSES", tenant_id="t1", domain_id="d1",
                              evidence_refs=("experiment:42",),
                              epistemic_status="SUPPORTED", confidence=0.8)
        verified_runtime = CausalMemoryRuntime(
            self.path.with_name("verified.sqlite"),
            evidence_validator=lambda refs, tenant, domain: refs == ("experiment:42",)
            and tenant == "t1" and domain == "d1",
        )
        try:
            va = verified_runtime.write(self.record("verified-a", "heater enabled"))
            vb = verified_runtime.write(self.record("verified-b", "room temperature increased"))
            edge = verified_runtime.link(
                va, vb, "CAUSES", tenant_id="t1", domain_id="d1",
                evidence_refs=("experiment:42",), epistemic_status="SUPPORTED", confidence=0.8)
            self.assertTrue(edge)
        finally:
            verified_runtime.close()

    def test_direct_retrieval_ranking_includes_memory_confidence(self):
        runtime = CausalMemoryRuntime(
            self.path.with_name("confidence-ranking.sqlite"),
            token_counter=lambda serialized: serialized.count('"memory_id"'),
        )
        try:
            low = runtime.write(self.record(
                "low-confidence", "shared claim content", importance=0.8,
                causal_value=0.5, reliability=0.8, confidence=0.1))
            high = runtime.write(self.record(
                "high-confidence", "shared claim content", importance=0.8,
                causal_value=0.5, reliability=0.8, confidence=0.95))
            # Make the high-confidence record older so recorded_at tie-breaking
            # cannot accidentally satisfy this confidence-ranking regression.
            runtime._db.execute(
                "UPDATE memories SET recorded_at=? WHERE memory_id=? AND version=?",
                ("2026-01-01T00:00:00+00:00", high.memory_id, high.version),
            )
            runtime._db.execute(
                "UPDATE memories SET recorded_at=? WHERE memory_id=? AND version=?",
                ("2026-01-02T00:00:00+00:00", low.memory_id, low.version),
            )
            runtime._db.commit()
            # Count selected records with an injected deterministic counter so
            # this remains a ranking test, not a byte-budget test.
            runtime.token_counter = lambda serialized: serialized.count('"memory_id"')
            result = runtime.search("shared claim", **self.scope, token_budget=1)
            self.assertEqual(result.handles, [high])
            self.assertNotIn(low, result.handles)
            components = result.items[0]["score_components"]
            self.assertAlmostEqual(components["confidence"], 0.095)
            self.assertAlmostEqual(result.items[0]["priority"], sum(components.values()))
        finally:
            runtime.close()

    def test_graph_fanout_ranks_nodes_by_value_not_identifier_order(self):
        # Make UUID order deliberately oppose node value: the old lexical-ID
        # fanout cap would select the low-value node.
        ids = iter([
            "00000000-0000-0000-0000-000000000001",  # seed memory
            "10000000-0000-0000-0000-000000000001",  # seed audit
            "00000000-0000-0000-0000-000000000002",  # low-value memory
            "10000000-0000-0000-0000-000000000002",  # low audit
            "00000000-0000-0000-0000-000000000003",  # high-value memory
            "10000000-0000-0000-0000-000000000003",  # high audit
            "20000000-0000-0000-0000-000000000001",  # first edge
            "30000000-0000-0000-0000-000000000001",  # first edge audit
            "20000000-0000-0000-0000-000000000002",  # second edge
            "30000000-0000-0000-0000-000000000002",  # second edge audit
        ])
        with patch("adgi.causal_memory.uuid.uuid4",
                   side_effect=lambda: uuid.UUID(next(ids))):
            seed = self.runtime.write(self.record("fanout-seed", "seed query anchor",
                                                  importance=0.5, causal_value=0.5))
            low = self.runtime.write(self.record("fanout-low", "low value connected note",
                                                 importance=0.1, causal_value=0.1,
                                                 reliability=0.2))
            high = self.runtime.write(self.record("fanout-high", "high value connected note",
                                                  importance=1.0, causal_value=1.0,
                                                  reliability=1.0))
            self.runtime.link(seed, low, "SUPPORTS", tenant_id="t1", domain_id="d1",
                              epistemic_status="DECLARED", confidence=0.9)
            self.runtime.link(seed, high, "SUPPORTS", tenant_id="t1", domain_id="d1",
                              epistemic_status="DECLARED", confidence=0.9)

        result = self.runtime.search("seed query", **self.scope, token_budget=10000,
                                     max_hops=1, max_fanout=1)
        result_ids = {handle.memory_id for handle in result.handles}
        self.assertIn(seed.memory_id, result_ids)
        self.assertIn(high.memory_id, result_ids)
        self.assertNotIn(low.memory_id, result_ids)

    def test_counterevidence_edges_receive_priority_under_tight_fanout(self):
        seed = self.runtime.write(self.record("counter-seed", "unique query anchor"))
        supporting = self.runtime.write(self.record(
            "supporting", "supporting detail", importance=0.8, causal_value=0.8, reliability=0.8))
        contradicting = self.runtime.write(self.record(
            "contradicting", "counterevidence detail", importance=0.8, causal_value=0.8,
            reliability=0.8))
        self.runtime.link(seed, supporting, "SUPPORTS", tenant_id="t1", domain_id="d1",
                          epistemic_status="DECLARED", confidence=0.8)
        self.runtime.link(seed, contradicting, "CONTRADICTS", tenant_id="t1", domain_id="d1",
                          epistemic_status="DECLARED", confidence=0.8)
        result = self.runtime.search("unique query", **self.scope, token_budget=10000,
                                     max_hops=1, max_fanout=1)
        result_ids = {handle.memory_id for handle in result.handles}
        self.assertIn(seed.memory_id, result_ids)
        self.assertIn(contradicting.memory_id, result_ids)
        self.assertNotIn(supporting.memory_id, result_ids)

    def test_search_does_not_return_edges_to_budget_omitted_nodes(self):
        seed = self.runtime.write(self.record("budget-seed", "unique seed query anchor"))
        neighbor = self.runtime.write(self.record("budget-neighbor", "unmatched causal neighbor"))
        self.runtime.link(
            seed, neighbor, "SUPPORTS", tenant_id="t1", domain_id="d1",
            evidence_refs=("source:budget-edge",), epistemic_status="DECLARED",
            confidence=0.9,
        )

        complete = self.runtime.search(
            "unique seed query", **self.scope, token_budget=10000, max_hops=1,
        )
        seed_payload = next(item for item in complete.items
                            if item["memory_id"] == seed.memory_id)
        base_seed_payload = dict(seed_payload)
        base_seed_payload["causal_relations"] = []
        seed_only_budget = self.runtime._count_model_tokens([base_seed_payload])

        limited = self.runtime.search(
            "unique seed query", **self.scope, token_budget=seed_only_budget, max_hops=1,
        )
        self.assertEqual([handle.memory_id for handle in limited.handles], [seed.memory_id])
        self.assertEqual(limited.items[0]["causal_relations"], [])
        self.assertNotIn(neighbor.memory_id, repr(limited.items))

    def test_graph_search_does_not_disclose_acl_hidden_edge_endpoint(self):
        visible = self.runtime.write(self.record("visible", "heater is enabled"))
        hidden = self.runtime.write(self.record(
            "hidden", "restricted temperature sensor reading",
            allowed_subjects=("bob",),
        ))
        self.runtime.link(
            visible, hidden, "SUPPORTS", tenant_id="t1", domain_id="d1",
            evidence_refs=("private-evidence:secret-42",),
            epistemic_status="DECLARED", confidence=0.9,
        )

        result = self.runtime.search("heater", **self.scope, token_budget=4096)
        self.assertEqual(len(result.items), 1)
        self.assertEqual(result.items[0]["memory_id"], visible.memory_id)
        self.assertEqual(result.items[0]["causal_relations"], [])
        serialized = repr(result.items)
        self.assertNotIn(hidden.memory_id, serialized)
        self.assertNotIn("private-evidence:secret-42", serialized)

    def test_graph_does_not_attach_old_version_edge_to_new_version(self):
        original = self.runtime.write(self.record("versioned", "legacy heater statement"))
        related = self.runtime.write(self.record("related", "temperature sensor statement"))
        self.runtime.link(
            original, related, "SUPPORTS", tenant_id="t1", domain_id="d1",
            evidence_refs=("source:edge-1",), epistemic_status="DECLARED",
        )
        replacement = self.runtime.write(self.record("versioned", "current heater statement"))
        result = self.runtime.search("current heater", **self.scope, token_budget=4096)
        current = next(item for item in result.items if item["memory_id"] == replacement.memory_id)
        self.assertEqual(current["version"], replacement.version)
        self.assertEqual(current["causal_relations"], [])
        self.assertNotIn(original.version, [h.version for h in result.handles
                                            if h.memory_id == replacement.memory_id])

    def test_search_uses_injected_token_counter(self):
        runtime = CausalMemoryRuntime(
            self.path.with_name("tokenizer.sqlite"),
            token_counter=lambda content: 7,
        )
        try:
            runtime.write(self.record("tokenized", "中文与代码 mixed payload"))
            result = runtime.search("中文与代码", **self.scope, token_budget=6)
            self.assertEqual(result.items, [])
            self.assertEqual(result.tokens_used, 0)
            self.assertEqual(result.omitted_due_to_budget, 1)
            accepted = runtime.search("中文与代码", **self.scope, token_budget=7)
            self.assertEqual(accepted.tokens_used, 7)
        finally:
            runtime.close()

    def test_hot_cache_admission_is_value_density_and_byte_bounded(self):
        runtime = CausalMemoryRuntime(
            self.path.with_name("value-density-cache.sqlite"),
            cache_capacity=8, cache_byte_capacity=1500,
        )
        try:
            large_low = runtime.write(self.record(
                "cache-large-low", "x" * 700, importance=0.1, causal_value=0.1,
                reliability=0.1, confidence=0.1, reuse_utility=0.0,
            ))
            compact_high = runtime.write(self.record(
                "cache-compact-high", "compact high-value memory",
                importance=1.0, causal_value=1.0, reliability=1.0,
                confidence=1.0, reuse_utility=1.0,
            ))
            runtime.get(large_low, **self.scope)
            self.assertIn(large_low.memory_id, [key[0] for key in runtime._cache])
            runtime.get(compact_high, **self.scope)
            cached_ids = [key[0] for key in runtime._cache]
            self.assertIn(compact_high.memory_id, cached_ids)
            self.assertNotIn(large_low.memory_id, cached_ids)
            stats = runtime.stats(tenant_id="t1", domain_id="d1")
            self.assertLessEqual(stats["hot_cache_bytes"], 1500)

            # A correction invalidates every cached version and byte accounting.
            runtime.write(self.record(
                "cache-compact-high", "corrected compact memory",
                importance=1.0, causal_value=1.0, reliability=1.0,
                confidence=1.0, reuse_utility=1.0,
            ))
            stats = runtime.stats(tenant_id="t1", domain_id="d1")
            self.assertEqual(stats["hot_cache_entries"], 0)
            self.assertEqual(stats["hot_cache_bytes"], 0)
        finally:
            runtime.close()

    def test_hot_cache_rejects_oversized_payload(self):
        runtime = CausalMemoryRuntime(
            self.path.with_name("oversized-cache.sqlite"),
            cache_capacity=8, cache_byte_capacity=100,
        )
        try:
            handle = runtime.write(self.record("oversized", "large payload " * 100))
            runtime.get(handle, **self.scope)
            self.assertEqual(runtime.stats(tenant_id="t1", domain_id="d1")["hot_cache_entries"], 0)
            self.assertEqual(runtime.stats(tenant_id="t1", domain_id="d1")["hot_cache_bytes"], 0)
        finally:
            runtime.close()

    def test_historical_retrieval_excludes_memory_recorded_after_target_time(self):
        item = {
            "decay_class": "STABLE",
            "status": "ACTIVE",
            "valid_from": None,
            "valid_to": None,
            "recorded_at": "2026-02-01T00:00:00+00:00",
        }
        self.assertEqual(
            CausalMemoryRuntime._freshness(
                item, "2026-01-31T23:59:59+00:00"),
            0.0,
        )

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
        result = self.runtime.search("causal memory", **self.scope, token_budget=4096)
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

    def test_correction_rolls_back_version_and_audit_on_failure(self):
        original = self.runtime.write(self.record("atomic-correction", "before"))
        original_audit = len(self.runtime.audit_events(tenant_id="t1", domain_id="d1"))
        audit = self.runtime._audit

        def fail_correction_audit(tenant, domain, action, memory_id, detail):
            if action == "memory_correct":
                raise RuntimeError("injected audit failure")
            return audit(tenant, domain, action, memory_id, detail)

        self.runtime._audit = fail_correction_audit
        try:
            with self.assertRaisesRegex(RuntimeError, "injected audit failure"):
                self.runtime.correct(
                    original, self.record("atomic-correction", "after"),
                    authority="owner", evidence_refs=("audit:atomic",),
                )
        finally:
            self.runtime._audit = audit
        # Read the audit count before calling get(), because get() correctly
        # appends its own memory_read event.
        after_failure_audit = len(self.runtime.audit_events(tenant_id="t1", domain_id="d1"))
        self.assertEqual(after_failure_audit, original_audit)
        self.assertEqual(self.runtime.get(original, **self.scope)["status"], "ACTIVE")
        rows = self.runtime._db.execute(
            "SELECT version FROM memories WHERE memory_id=? ORDER BY version",
            (original.memory_id,),
        ).fetchall()
        self.assertEqual([row["version"] for row in rows], [1])
    def test_materialize_uses_injected_token_counter(self):
        runtime = CausalMemoryRuntime(
            self.path.with_name("materialize-tokenizer.sqlite"),
            token_counter=lambda content: 9,
        )
        try:
            handle = runtime.write(self.record("tokenized-materialize", "短文本"))
            result = runtime.materialize((handle,), token_budget=8, **self.scope)
            self.assertEqual(result.items, [])
            self.assertEqual(result.tokens_used, 0)
            accepted = runtime.materialize((handle,), token_budget=9, **self.scope)
            self.assertEqual(accepted.tokens_used, 9)
        finally:
            runtime.close()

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

    def test_conflict_archive_and_training_export_gates(self):
        a = self.runtime.write(self.record("a", "candidate A"))
        b = self.runtime.write(self.record("b", "candidate B"))
        self.runtime.mark_conflict((a, b), tenant_id="t1", domain_id="d1",
                                   conflict_type="incompatible claims",
                                   evidence_refs=("review:1",))
        self.assertEqual(self.runtime.get(a, **self.scope)["status"], "CONFLICTED")
        approved = self.runtime.write(self.record(
            "approved", "approved corpus item",
            metadata={"approved_for_training": True, "training_approval_ref": "approval:7"}))
        unapproved = self.runtime.write(self.record("not-approved", "runtime-only memory"))
        exported = self.runtime.export_training_records(**self.scope)
        self.assertIn(approved.memory_id, [x["memory_id"] for x in exported])
        self.assertNotIn(unapproved.memory_id, [x["memory_id"] for x in exported])
        self.runtime.archive(approved, tenant_id="t1", domain_id="d1", reason="retention request")
        self.assertEqual(self.runtime.get(approved, **self.scope)["status"], "ARCHIVED")

    def test_materialize_respects_token_budget_and_acl(self):
        # Use a deterministic content-word counter to isolate aggregate packing
        # behavior from the UTF-8 byte fallback.
        self.runtime.token_counter = lambda serialized: sum(
            len(item["content"].split())
            for item in json.loads(serialized)["items"]
        )
        h1 = self.runtime.write(self.record("short", "tiny"))
        h2 = self.runtime.write(self.record("long", "a substantially longer memory payload"))
        result = self.runtime.materialize((h1, h2), token_budget=2, **self.scope)
        self.assertLessEqual(result.tokens_used, 2)
        self.assertEqual(len(result.items), 1)
        with self.assertRaises(PermissionError):
            self.runtime.materialize((h1,), token_budget=20, **{**self.scope, "subject": "mallory"})

    def test_supported_contradiction_relation_is_returned_with_evidence(self):
        left = self.runtime.write(self.record("left", "policy allows remote work"))
        right = self.runtime.write(self.record("right", "policy forbids remote work"))
        self.runtime.link(left, right, "CONTRADICTS", tenant_id="t1", domain_id="d1",
                          evidence_refs=("policy:rev2",), epistemic_status="DECLARED")
        result = self.runtime.search("remote work", **self.scope, token_budget=4096)
        relations = [rel for item in result.items for rel in item["causal_relations"]]
        self.assertTrue(any(rel["edge_type"] == "CONTRADICTS" and
                            rel["evidence_refs"] == ["policy:rev2"] for rel in relations))

    def test_conflict_marking_validates_all_handles_before_mutation(self):
        valid = self.runtime.write(self.record("valid", "first claim"))
        missing = MemoryHandle("missing-id", 1)
        with self.assertRaises(KeyError):
            self.runtime.mark_conflict((valid, missing), tenant_id="t1", domain_id="d1",
                                       conflict_type="test", evidence_refs=("e:1",))
        self.assertEqual(self.runtime.get(valid, **self.scope)["status"], "ACTIVE")

    def test_failed_version_insert_rolls_back_supersede(self):
        original = self.runtime.write(self.record("rollback", "original value"))
        self.runtime._db.execute("""
            CREATE TRIGGER reject_memory_insert BEFORE INSERT ON memories
            WHEN NEW.idempotency_key = 'rollback'
            BEGIN SELECT RAISE(ABORT, 'injected insert failure'); END
        """)
        with self.assertRaises(Exception):
            self.runtime.write(self.record("rollback", "replacement value"))
        self.assertEqual(self.runtime.get(original, **self.scope)["status"], "ACTIVE")

    def test_correction_audit_failure_rolls_back_new_version(self):
        original = self.runtime.write(self.record("atomic-correction", "original"))
        self.runtime._db.execute("""
            CREATE TRIGGER reject_correction_audit BEFORE INSERT ON audit
            WHEN NEW.action = 'memory_correct'
            BEGIN SELECT RAISE(ABORT, 'injected audit failure'); END
        """)
        with self.assertRaises(Exception):
            self.runtime.correct(original, self.record("atomic-correction", "corrected"),
                                 authority="owner", evidence_refs=("audit:atomic",))
        self.assertEqual(self.runtime.get(original, **self.scope)["status"], "ACTIVE")
        rows = self.runtime._db.execute(
            "SELECT COUNT(*) FROM memories WHERE memory_id=?", (original.memory_id,)
        ).fetchone()[0]
        self.assertEqual(rows, 1)

    def test_mutation_audit_failures_roll_back_all_side_effects(self):
        def fail_action(action):
            original_audit = self.runtime._audit

            def injected(tenant, domain, event, memory_id, detail):
                if event == action:
                    raise RuntimeError("injected audit failure: " + action)
                return original_audit(tenant, domain, event, memory_id, detail)

            self.runtime._audit = injected
            return original_audit

        # Link: neither the edge nor its audit event may survive a failed audit.
        left = self.runtime.write(self.record("atomic-link-left", "left endpoint"))
        right = self.runtime.write(self.record("atomic-link-right", "right endpoint"))
        before_edges = self.runtime.stats(tenant_id="t1", domain_id="d1")["edges"]
        audit = fail_action("memory_link")
        try:
            with self.assertRaisesRegex(RuntimeError, "memory_link"):
                self.runtime.link(left, right, "SUPPORTS", tenant_id="t1", domain_id="d1")
        finally:
            self.runtime._audit = audit
        self.assertEqual(self.runtime.stats(tenant_id="t1", domain_id="d1")["edges"], before_edges)

        # Feedback: row insertion and utility update must roll back together.
        feedback_handle = self.runtime.write(self.record("atomic-feedback", "feedback target",
                                                         reuse_utility=0.0))
        audit = fail_action("memory_feedback")
        try:
            with self.assertRaisesRegex(RuntimeError, "memory_feedback"):
                self.runtime.feedback(feedback_handle, "failed audit", 1.0)
        finally:
            self.runtime._audit = audit
        feedback_count = self.runtime._db.execute(
            "SELECT COUNT(*) FROM feedback WHERE memory_id=?", (feedback_handle.memory_id,)
        ).fetchone()[0]
        self.assertEqual(feedback_count, 0)
        self.assertEqual(self.runtime.get(feedback_handle, **self.scope)["reuse_utility"], 0.0)

        # Conflict: every status transition must roll back if the audit fails.
        conflict_a = self.runtime.write(self.record("atomic-conflict-a", "claim A"))
        conflict_b = self.runtime.write(self.record("atomic-conflict-b", "claim B"))
        audit = fail_action("memory_conflict_mark")
        try:
            with self.assertRaisesRegex(RuntimeError, "memory_conflict_mark"):
                self.runtime.mark_conflict((conflict_a, conflict_b), tenant_id="t1",
                                           domain_id="d1", conflict_type="test",
                                           evidence_refs=("test:evidence",))
        finally:
            self.runtime._audit = audit
        self.assertEqual(self.runtime.get(conflict_a, **self.scope)["status"], "ACTIVE")
        self.assertEqual(self.runtime.get(conflict_b, **self.scope)["status"], "ACTIVE")

        # Archive: status change and audit record must be atomic.
        archive_handle = self.runtime.write(self.record("atomic-archive", "archive me"))
        audit = fail_action("memory_archive")
        try:
            with self.assertRaisesRegex(RuntimeError, "memory_archive"):
                self.runtime.archive(archive_handle, tenant_id="t1", domain_id="d1",
                                     reason="test rollback")
        finally:
            self.runtime._audit = audit
        self.assertEqual(self.runtime.get(archive_handle, **self.scope)["status"], "ACTIVE")

    def test_idempotent_write_retry_preserves_derived_feedback_utility(self):
        record = self.record("feedback-retry", "stable reusable fact")
        handle = self.runtime.write(record)
        self.runtime.feedback(handle, "helped", 1.0, "eval:retry")
        retry = self.runtime.write(record)
        self.assertEqual(retry, handle)
        stored = self.runtime.get(retry, **self.scope)
        self.assertEqual(stored["reuse_utility"], 1.0)

    def test_feedback_utility_is_scoped_to_exact_memory_version(self):
        first = self.runtime.write(self.record("version-feedback", "first version",
                                               reuse_utility=0.0))
        self.runtime.feedback(first, "first helped", 1.0)
        second = self.runtime.write(self.record("version-feedback", "corrected version",
                                                reuse_utility=0.0))
        self.runtime.feedback(second, "second did not help", 0.0)
        self.assertEqual(self.runtime.get(first, **self.scope)["reuse_utility"], 1.0)
        self.assertEqual(self.runtime.get(second, **self.scope)["reuse_utility"], 0.0)

    def test_search_token_counter_receives_complete_result_envelope(self):
        seen = []
        runtime = CausalMemoryRuntime(
            self.path.with_name("complete-search-payload.sqlite"),
            token_counter=lambda serialized: seen.append(serialized) or len(serialized),
        )
        try:
            runtime.write(self.record("complete-payload", "causal memory payload",
                                      metadata={"scope_marker": "metadata-value"}))
            result = runtime.search("causal memory", **self.scope, token_budget=10000)
            self.assertEqual(len(result.items), 1)
            self.assertTrue(seen)
            self.assertIn('"items"', seen[-1])
            self.assertNotIn("metadata-value", seen[-1])
            self.assertNotIn('"tenant_id"', seen[-1])
            self.assertNotIn('"allowed_subjects"', seen[-1])
            self.assertNotIn('"idempotency_key"', seen[-1])
            self.assertIn("source:1", seen[-1])
            self.assertIn('"causal_relations"', seen[-1])
            self.assertEqual(result.tokens_used, len(seen[-1]))
        finally:
            runtime.close()

    def test_materialize_token_counter_receives_complete_result_envelope(self):
        seen = []
        runtime = CausalMemoryRuntime(
            self.path.with_name("complete-materialize-payload.sqlite"),
            token_counter=lambda serialized: seen.append(serialized) or len(serialized),
        )
        try:
            handle = runtime.write(self.record("complete-materialize", "materialized payload",
                                               metadata={"scope_marker": "materialize-metadata"}))
            result = runtime.materialize((handle,), token_budget=10000, **self.scope)
            self.assertEqual(len(result.items), 1)
            self.assertTrue(seen)
            self.assertIn('"items"', seen[-1])
            self.assertNotIn("materialize-metadata", seen[-1])
            self.assertNotIn('"tenant_id"', seen[-1])
            self.assertNotIn('"allowed_purposes"', seen[-1])
            self.assertNotIn('"idempotency_key"', seen[-1])
            self.assertIn("source:1", seen[-1])
            self.assertEqual(result.tokens_used, len(seen[-1]))
        finally:
            runtime.close()

    def test_supported_edge_evidence_is_revalidated_after_cache_warmup(self):
        evidence_valid = {"value": True}
        runtime = CausalMemoryRuntime(
            self.path.with_name("evidence-revocation.sqlite"),
            evidence_validator=lambda refs, tenant, domain: evidence_valid["value"],
        )
        try:
            cause = runtime.write(self.record("cause", "heater active"))
            effect = runtime.write(self.record("effect", "room temperature rising"))
            runtime.link(cause, effect, "CAUSES", tenant_id="t1", domain_id="d1",
                         evidence_refs=("experiment:revocable",),
                         epistemic_status="SUPPORTED", confidence=0.9)
            first = runtime.search("heater", **self.scope, token_budget=4096)
            self.assertTrue(any(item["causal_relations"] for item in first.items))
            evidence_valid["value"] = False
            second = runtime.search("heater", **self.scope, token_budget=4096)
            self.assertEqual(len(second.items), 1)
            self.assertEqual(second.items[0]["causal_relations"], [])
        finally:
            runtime.close()

    def test_pluggable_semantic_retrieval_adds_nonlexical_candidates_safely(self):
        runtime = CausalMemoryRuntime(
            self.path.with_name("semantic.sqlite"),
            semantic_retriever=lambda query, tenant, domain, limit: [
                (handle.memory_id, handle.version, 0.93)
            ],
        )
        try:
            handle = runtime.write(self.record("semantic", "specialized architecture invariant"))
            # Replace callback after the canonical handle is known.
            runtime.semantic_retriever = lambda query, tenant, domain, limit: [
                (handle.memory_id, handle.version, 0.93)
            ]
            result = runtime.search("unrelated wording", **self.scope, token_budget=4096)
            self.assertEqual(len(result.items), 1)
            self.assertEqual(result.items[0]["semantic_relevance"], 0.93)
            self.assertEqual(result.items[0]["memory_id"], handle.memory_id)
        finally:
            runtime.close()

    def test_semantic_candidates_cannot_bypass_acl_or_canonical_tenant_filter(self):
        allowed = {"value": True}
        runtime = CausalMemoryRuntime(
            self.path.with_name("semantic-acl.sqlite"),
            acl_checker=lambda item, subject, purpose: allowed["value"],
            semantic_retriever=lambda query, tenant, domain, limit: [
                ("nonexistent-or-cross-tenant-id", 1, 1.0)
            ],
        )
        try:
            handle = runtime.write(self.record("semantic-secret", "secret unrelated note"))
            runtime.semantic_retriever = lambda query, tenant, domain, limit: [
                (handle.memory_id, handle.version, 1.0)
            ]
            allowed["value"] = False
            result = runtime.search("unrelated wording", **self.scope, token_budget=4096)
            self.assertEqual(result.items, [])
        finally:
            runtime.close()

    def test_semantic_retriever_rejects_malformed_candidates(self):
        runtime = CausalMemoryRuntime(
            self.path.with_name("semantic-invalid.sqlite"),
            semantic_retriever=lambda query, tenant, domain, limit: [("id", 1, float("nan"))],
        )
        try:
            with self.assertRaises(CausalMemoryError):
                runtime.search("query", **self.scope, token_budget=100)
        finally:
            runtime.close()

    def test_hot_cache_admission_uses_value_density_and_observed_reuse(self):
        runtime = CausalMemoryRuntime(
            self.path.with_name("hot-admission.sqlite"),
            cache_capacity=1, cache_byte_capacity=10000,
        )
        try:
            high = runtime.write(self.record(
                "hot-high", "high value stable record", importance=1.0,
                causal_value=1.0, reliability=1.0, confidence=1.0))
            low = runtime.write(self.record(
                "hot-low", "low value stable record", importance=0.1,
                causal_value=0.1, reliability=0.1, confidence=0.1))
            for _ in range(3):
                runtime.get(high, **self.scope)
            high_key = (high.memory_id, high.version, "alice", "t1", "d1", "answer", "1")
            low_key = (low.memory_id, low.version, "alice", "t1", "d1", "answer", "1")
            runtime.get(low, **self.scope)
            self.assertIn(high_key, runtime._cache)
            self.assertNotIn(low_key, runtime._cache)
            self.assertEqual(runtime.stats(tenant_id="t1", domain_id="d1")["hot_cache_entries"], 1)
        finally:
            runtime.close()

    def test_graph_cache_is_invalidated_when_new_edge_is_linked(self):
        left = self.runtime.write(self.record("cache-left", "heater active"))
        right = self.runtime.write(self.record("cache-right", "room temperature rising"))
        first = self.runtime.search("heater", **self.scope, token_budget=4096)
        self.assertEqual(len(first.items), 1)
        self.assertGreaterEqual(
            self.runtime.stats(tenant_id="t1", domain_id="d1")["causal_cache_entries"], 1)
        self.runtime.link(left, right, "SUPPORTS", tenant_id="t1", domain_id="d1",
                          evidence_refs=("observation:1",), epistemic_status="DECLARED")
        second = self.runtime.search("heater", **self.scope, token_budget=4096)
        self.assertEqual(len(second.items), 2)
        self.assertTrue(any(item["causal_relations"] for item in second.items))

    def test_graph_cache_rechecks_dynamic_acl_before_returning_edges(self):
        allow_hidden = {"value": True}
        runtime = CausalMemoryRuntime(
            self.path.with_name("graph-acl.sqlite"),
            acl_checker=lambda item, subject, purpose:
                allow_hidden["value"] or item["content"] != "hidden sensor reading",
        )
        try:
            visible = runtime.write(self.record("visible", "heater is active"))
            hidden = runtime.write(self.record("hidden", "hidden sensor reading"))
            runtime.link(visible, hidden, "SUPPORTS", tenant_id="t1", domain_id="d1",
                         evidence_refs=("private:1",), epistemic_status="DECLARED")
            warm = runtime.search("heater", **self.scope, token_budget=4096)
            self.assertTrue(any(item["causal_relations"] for item in warm.items))
            allow_hidden["value"] = False
            denied = runtime.search("heater", **self.scope, token_budget=4096)
            self.assertEqual(len(denied.items), 1)
            self.assertEqual(denied.items[0]["causal_relations"], [])
            self.assertNotIn("private:1", repr(denied.items))
        finally:
            runtime.close()

    def test_timezone_offset_is_required_for_temporal_queries(self):
        handle = self.runtime.write(self.record("time", "time scoped memory",
                                                 valid_from="2026-01-01T00:00:00+00:00"))
        with self.assertRaises(CausalMemoryError):
            self.runtime.search("time scoped", **self.scope, token_budget=100,
                                target_time="2026-01-02T00:00:00")
        self.assertEqual(self.runtime.get(handle, **self.scope)["content"], "time scoped memory")

    def test_cache_keys_include_subject_purpose_and_policy_version(self):
        handle = self.runtime.write(self.record("cache", "cache value"))
        self.runtime.get(handle, **self.scope, policy_version="1")
        self.runtime.get(handle, **self.scope, policy_version="2")
        self.assertEqual(self.runtime.stats(tenant_id="t1", domain_id="d1")["cache_entries"], 2)


    def test_graph_only_node_is_removed_when_its_edge_exceeds_token_budget(self):
        runtime = CausalMemoryRuntime(
            self.path.with_name("edge-budget-orphan.sqlite"),
            token_counter=lambda serialized: len(serialized),
        )
        try:
            seed = runtime.write(self.record("edge-budget-seed", "heater is active"))
            neighbor = runtime.write(self.record(
                "edge-budget-neighbor", "room temperature is rising"))
            runtime.link(
                seed, neighbor, "SUPPORTS", tenant_id="t1", domain_id="d1",
                evidence_refs=("evidence:" + ("x" * 5000),),
                epistemic_status="DECLARED", confidence=0.8,
            )

            # Both node payloads fit, but the large evidence-bearing edge does not.
            result = runtime.search(
                "heater", **self.scope, token_budget=3000, max_hops=1, max_fanout=4)

            self.assertEqual(list(result.handles), [seed])
            self.assertEqual(len(result.items), 1)
            self.assertEqual(result.items[0]["memory_id"], seed.memory_id)
            self.assertEqual(result.items[0]["causal_relations"], [])
            self.assertEqual(result.tokens_used, runtime._count_model_tokens(result.items))
        finally:
            runtime.close()



    def test_graph_cycle_does_not_duplicate_same_edge_across_hops(self):
        seed = self.runtime.write(self.record("cycle-seed", "alpha anchor fact"))
        neighbor = self.runtime.write(self.record("cycle-neighbor", "beta connected fact"))
        self.runtime.link(
            seed, neighbor, "SUPPORTS", tenant_id="t1", domain_id="d1",
            evidence_refs=("cycle:evidence",),
            epistemic_status="DECLARED", confidence=0.8,
        )

        result = self.runtime.search(
            "alpha", **self.scope, token_budget=10000, max_hops=2, max_fanout=4)
        seed_payload = next(item for item in result.items if item["memory_id"] == seed.memory_id)
        neighbor_payload = next(item for item in result.items if item["memory_id"] == neighbor.memory_id)
        self.assertEqual(len(seed_payload["causal_relations"]), 1)
        self.assertEqual(len(neighbor_payload["causal_relations"]), 1)
        self.assertEqual(
            seed_payload["causal_relations"][0]["source"],
            neighbor_payload["causal_relations"][0]["source"],
        )



    def test_graph_fanout_prioritizes_counter_evidence_edge_type(self):
        seed = self.runtime.write(self.record("counter-seed", "anchor system state"))
        supporting = self.runtime.write(self.record(
            "counter-supporting", "supporting observation"))
        contradicting = self.runtime.write(self.record(
            "counter-contradicting", "contradicting observation"))
        self.runtime.link(
            seed, supporting, "SUPPORTS", tenant_id="t1", domain_id="d1",
            evidence_refs=("support:1",), epistemic_status="DECLARED", confidence=0.8,
        )
        self.runtime.link(
            seed, contradicting, "CONTRADICTS", tenant_id="t1", domain_id="d1",
            evidence_refs=("counter:1",), epistemic_status="DECLARED", confidence=0.8,
        )

        result = self.runtime.search(
            "anchor system", **self.scope, token_budget=10000, max_hops=1, max_fanout=1)
        result_ids = {handle.memory_id for handle in result.handles}
        self.assertIn(seed.memory_id, result_ids)
        self.assertIn(contradicting.memory_id, result_ids)
        self.assertNotIn(supporting.memory_id, result_ids)
        relation = next(
            rel for item in result.items if item["memory_id"] == seed.memory_id
            for rel in item["causal_relations"])
        self.assertEqual(relation["edge_type"], "CONTRADICTS")



    def test_graph_fanout_includes_memory_confidence(self):
        seed = self.runtime.write(self.record("confidence-seed", "confidence anchor"))
        low = self.runtime.write(self.record(
            "graph-low-confidence", "low neighbor", importance=0.8,
            causal_value=0.5, reliability=0.8, confidence=0.1))
        high = self.runtime.write(self.record(
            "graph-high-confidence", "high neighbor", importance=0.8,
            causal_value=0.5, reliability=0.8, confidence=0.95))
        self.runtime.link(
            seed, low, "SUPPORTS", tenant_id="t1", domain_id="d1",
            epistemic_status="DECLARED", confidence=0.8)
        self.runtime.link(
            seed, high, "SUPPORTS", tenant_id="t1", domain_id="d1",
            epistemic_status="DECLARED", confidence=0.8)
        self.runtime._db.execute(
            "UPDATE memories SET recorded_at=? WHERE memory_id=? AND version=?",
            ("2026-01-01T00:00:00+00:00", high.memory_id, high.version),
        )
        self.runtime._db.execute(
            "UPDATE memories SET recorded_at=? WHERE memory_id=? AND version=?",
            ("2026-01-02T00:00:00+00:00", low.memory_id, low.version),
        )
        self.runtime._db.commit()

        result = self.runtime.search(
            "confidence anchor", **self.scope, token_budget=10000,
            max_hops=1, max_fanout=1)
        result_ids = {handle.memory_id for handle in result.handles}
        self.assertIn(high.memory_id, result_ids)
        self.assertNotIn(low.memory_id, result_ids)
        high_payload = next(item for item in result.items if item["memory_id"] == high.memory_id)
        components = high_payload["score_components"]
        self.assertAlmostEqual(components["confidence"], 0.114)
        freshness = components["freshness_multiplier"]
        base_score = sum(value for key, value in components.items()
                         if key != "freshness_multiplier")
        self.assertAlmostEqual(high_payload["priority"], base_score * freshness)



    def test_search_rejects_unbounded_graph_and_invalid_numeric_budgets(self):
        for kwargs in (
            {"max_hops": 9},
            {"max_fanout": 65},
            {"max_hops": 1.5},
            {"max_fanout": True},
            {"token_budget": True},
        ):
            options = {"token_budget": 100, "max_hops": 1, "max_fanout": 8}
            options.update(kwargs)
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(CausalMemoryError):
                    self.runtime.search("bounded query", **self.scope, **options)

    def test_semantic_retriever_candidate_limit_is_enforced(self):
        runtime = CausalMemoryRuntime(
            self.path.with_name("semantic-candidate-limit.sqlite"),
            semantic_retriever=lambda query, tenant, domain, limit: [
                (f"candidate-{index}", 1, 0.5) for index in range(limit + 1)
            ],
        )
        try:
            with self.assertRaisesRegex(CausalMemoryError, "candidate limit"):
                runtime.search(
                    "semantic query", **self.scope, token_budget=100,
                    max_hops=1, max_fanout=8,
                )
        finally:
            runtime.close()



    def test_hot_cache_reuse_value_decays_after_inactivity(self):
        runtime = CausalMemoryRuntime(
            self.path.with_name("cache-reuse-decay.sqlite"),
            cache_capacity=1, cache_byte_capacity=10000,
        )
        try:
            old_large = runtime.write(self.record(
                "old-hot-large", "x" * 1000, importance=0.5,
                causal_value=0.5, reliability=0.5, confidence=0.5,
                reuse_utility=0.0,
            ))
            new_compact = runtime.write(self.record(
                "new-compact", "compact", importance=0.5,
                causal_value=0.5, reliability=0.5, confidence=0.5,
                reuse_utility=0.0,
            ))
            with patch("adgi.causal_memory._now",
                       return_value="2026-01-01T00:00:00+00:00"):
                runtime.get(old_large, **self.scope)
                for _ in range(100):
                    runtime.get(old_large, **self.scope)
            self.assertIn(old_large.memory_id, [key[0] for key in runtime._cache])

            # After inactivity, stale accumulated hits must decay; a more
            # compact equal-value payload should be admitted instead.
            with patch("adgi.causal_memory._now",
                       return_value="2026-01-20T00:00:00+00:00"):
                runtime.get(new_compact, **self.scope)
            cached_ids = [key[0] for key in runtime._cache]
            self.assertIn(new_compact.memory_id, cached_ids)
            self.assertNotIn(old_large.memory_id, cached_ids)
        finally:
            runtime.close()



    def test_hot_cache_admission_does_not_partially_evict_on_rejection(self):
        runtime = CausalMemoryRuntime(
            self.path.with_name("cache-atomic-admission.sqlite"),
            cache_capacity=4, cache_byte_capacity=10000,
        )
        try:
            handles = [
                runtime.write(self.record(f"cache-atomic-{i}", f"small-{i}"))
                for i in range(3)
            ]
            with patch("adgi.causal_memory._now",
                       return_value="2026-01-01T00:00:00+00:00"):
                for handle in handles:
                    runtime.get(handle, **self.scope)

            original_keys = set(runtime._cache)
            metas = list(runtime._cache_meta.values())
            metas[0]["base_density"] = 0.1
            metas[1]["base_density"] = 0.8
            metas[2]["base_density"] = 0.9
            for meta in metas:
                meta["reuse_score"] = 0.0
                meta["last_hit_at"] = "2026-01-01T00:00:00+00:00"

            candidate = runtime.write(self.record(
                "cache-atomic-candidate", "z" * 2000))
            row = runtime._db.execute(
                "SELECT * FROM memories WHERE memory_id=? AND version=?",
                (candidate.memory_id, candidate.version),
            ).fetchone()
            candidate_item = runtime._row_payload(row)
            candidate_size = len(json.dumps(
                candidate_item, ensure_ascii=False, sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8"))
            sizes = sorted(int(meta["size"]) for meta in metas)
            runtime.cache_byte_capacity = (
                runtime._cache_bytes + candidate_size - sizes[0] - sizes[1] + 1
            )
            # Candidate density beats the first victim but not the second. It
            # therefore cannot be admitted without evicting a higher-value item.
            runtime._cache_value_density = lambda item, size: 0.5

            with patch("adgi.causal_memory._now",
                       return_value="2026-01-01T00:00:00+00:00"):
                runtime.get(candidate, **self.scope)

            self.assertEqual(set(runtime._cache), original_keys)
            self.assertNotIn(candidate.memory_id, [key[0] for key in runtime._cache])
        finally:
            runtime.close()



    def test_warm_cache_rechecks_current_lifecycle_across_runtime_instances(self):
        handle = self.runtime.write(self.record("cross-runtime-archive", "current fact"))
        # Warm Runtime A's cache before Runtime B changes canonical lifecycle state.
        first = self.runtime.get(handle, **self.scope)
        self.assertEqual(first["status"], "ACTIVE")
        other = CausalMemoryRuntime(self.path)
        try:
            other.archive(handle, tenant_id="t1", domain_id="d1", reason="superseded by policy")
            # Exact-version historical access remains explicit/default behavior.
            self.assertEqual(self.runtime.get(handle, **self.scope)["status"], "ARCHIVED")
            # Retrieval/materialization must not serve the now-archived cached item.
            with self.assertRaisesRegex(CausalMemoryError, "no longer current"):
                self.runtime.get(handle, **self.scope, current_only=True)
            result = self.runtime.materialize(
                [handle], token_budget=10000, **self.scope,
            )
            self.assertEqual(result.items, [])
            self.assertEqual(result.omitted_due_to_budget, 1)
        finally:
            other.close()


    def test_fallback_budget_is_conservative_for_repetition_and_multilingual_text(self):
        cases = (
            "repeat " * 1000,
            "中文连续文本" * 1000,
            '{"payload":[' + ','.join('"value"' for _ in range(500)) + ']}',
            "def f(x):\n    return x * 2\n" * 300,
        )
        for index, content in enumerate(cases):
            with self.subTest(index=index):
                handle = self.runtime.write(self.record(f"budget-adversarial-{index}", content))
                payload = self.runtime.get(handle, **self.scope)
                estimate = self.runtime._count_model_tokens([payload])
                self.assertGreaterEqual(estimate, len(content.encode("utf-8")))
                self.assertEqual(self.runtime.token_count_mode, "utf8_bytes_upper_bound")
                result = self.runtime.materialize(
                    [handle], token_budget=max(1, len(content.encode("utf-8")) // 2),
                    **self.scope,
                )
                self.assertEqual(result.items, [])


    def test_graph_cache_observes_edges_added_by_another_runtime_instance(self):
        source = self.runtime.write(self.record("cross-runtime-graph-source", "source node"))
        target = self.runtime.write(self.record("cross-runtime-graph-target", "target node"))
        frontier = {(source.memory_id, source.version)}
        # Runtime A caches an empty edge set for this exact version-pinned frontier.
        self.assertEqual(self.runtime._edges_for(frontier, "t1", "d1"), [])
        other = CausalMemoryRuntime(self.path)
        try:
            edge_id = other.link(
                source, target, "PRECEDES", tenant_id="t1", domain_id="d1",
                epistemic_status="OBSERVED", confidence=0.8,
            )
            # Runtime A must observe Runtime B's committed graph revision.
            edges = self.runtime._edges_for(frontier, "t1", "d1")
            self.assertEqual([edge["edge_id"] for edge in edges], [edge_id])
        finally:
            other.close()


if __name__ == "__main__":
    unittest.main()
