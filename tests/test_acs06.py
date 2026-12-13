"""Tests for alpha.82: identity provenance, entity resolution, and the coding-sensitivity audit."""
from __future__ import annotations

import copy
import unittest

from adgi.acs import adversarial, coding_audit, identity_mdl, identity_gates, machine
from adgi.acs.identity import (DIFFERENT_FROM, POSSIBLY_SAME, SAME_AS, UNKNOWN, EntityClaim, Ledger,
                               ObservationIdentity, RecordIdentity, TrustStore, content_digest, sign)
from adgi.acs.resolution import Partition, Resolver


def _world():
    trust = TrustStore()
    trust.register("src-a", "key-a")
    trust.register("src-b", "key-b")

    def record(rid, source, content, *, tamper=None, key=None):
        payload = {"kind": "record", "record_id": rid, "source_id": source, "issuer_id": source,
                   "issued_at": "2026-12-13T00:00:00", "content": content}
        return RecordIdentity(rid, source, source, "2026-12-13T00:00:00",
                              content if tamper is None else tamper,
                              sign(payload, key or f"key-{source[-1]}"))

    def observation(oid, rid, source, seq, *, key=None):
        payload = {"kind": "observation", "observation_id": oid, "record_id": rid,
                   "observed_at": "2026-12-13T00:00:00", "sequence_number": seq,
                   "issuer_id": source}
        return ObservationIdentity(oid, rid, "2026-12-13T00:00:00", seq, source,
                                   sign(payload, key or f"key-{source[-1]}"))

    def claim(cid, a, b, relation, evidence=(), source="src-a", confidence=None):
        payload = {"kind": "entity_claim", "claim_id": cid, "subject": a, "object": b,
                   "relation": relation, "evidence_refs": list(evidence),
                   "confidence": confidence, "issuer_id": source}
        return EntityClaim(cid, a, b, relation, tuple(evidence), confidence, source,
                           sign(payload, f"key-{source[-1]}"))
    return trust, record, observation, claim


class SignatureTests(unittest.TestCase):
    def test_altered_content_breaks_verification(self):
        trust, record, _, _ = _world()
        altered = record("r1", "src-a", {"color": "red"}, tamper={"color": "black"})
        self.assertFalse(trust.verify(altered, altered.signature))

    def test_unknown_issuer_cannot_sign(self):
        _, record, _, _ = _world()
        stranger = record("r1", "src-z", {"color": "red"}, key="key-z")
        resolver = Resolver(_world()[0])
        self.assertFalse(resolver.ingest_record(stranger)["accepted"])

    def test_kind_scope_is_enforced(self):
        trust, record, _, _ = _world()
        trust.register("src-c", "key-c", scopes=("record",))
        payload = {"kind": "entity_claim", "claim_id": "c1", "subject": "o1", "object": "o2",
                   "relation": SAME_AS, "evidence_refs": [], "confidence": None, "issuer_id": "src-c"}
        claim = EntityClaim("c1", "o1", "o2", SAME_AS, (), None, "src-c", sign(payload, "key-c"))
        self.assertFalse(trust.verify(claim, claim.signature))

    def test_ledger_detects_tampering(self):
        ledger = Ledger()
        ledger.append("record_accepted", {"record_id": "r1"})
        ledger.append("record_accepted", {"record_id": "r2"})
        self.assertTrue(ledger.audit()["ok"])
        ledger.entries[1]["payload"]["record_id"] = "r9"
        self.assertFalse(ledger.audit()["ok"])


class ClaimJudgementTests(unittest.TestCase):
    def _resolver(self):
        trust, record, observation, claim = _world()
        resolver = Resolver(trust)
        resolver.ingest_record(record("r1", "src-a", {"color": "red"}))
        resolver.ingest_record(record("r2", "src-a", {"color": "blue"}))
        resolver.ingest_observation(observation("o1", "r1", "src-a", 1))
        resolver.ingest_observation(observation("o2", "r2", "src-a", 2))
        return resolver, claim

    def test_a_signed_claim_that_contradicts_content_is_withheld(self):
        resolver, claim = self._resolver()
        verdict = resolver.add_claim(claim("c1", "o1", "o2", SAME_AS, ("r1", "r2"), confidence=0.99))
        self.assertEqual(verdict.status, "unsupported")
        self.assertFalse(resolver.resolve()["groups"] == 1)

    def test_matching_content_supports_a_merge(self):
        trust, record, observation, claim = _world()
        resolver = Resolver(trust)
        resolver.ingest_record(record("r1", "src-a", {"color": "red"}))
        resolver.ingest_record(record("r2", "src-a", {"color": "red"}))
        resolver.ingest_observation(observation("o1", "r1", "src-a", 1))
        resolver.ingest_observation(observation("o2", "r2", "src-a", 2))
        resolver.add_claim(claim("c1", "o1", "o2", SAME_AS, ("r1", "r2")))
        self.assertEqual(resolver.resolve()["groups"], 1)

    def test_unknown_stays_unknown(self):
        resolver, claim = self._resolver()
        resolver.add_claim(claim("c1", "o1", "o2", UNKNOWN))
        resolver.add_claim(claim("c2", "o1", "o2", POSSIBLY_SAME))
        resolved = resolver.resolve()
        self.assertEqual(resolved["groups"], 2)
        self.assertEqual(len(resolved["needs"]), 2)

    def test_different_from_blocks_a_supported_merge(self):
        trust, record, observation, claim = _world()
        resolver = Resolver(trust)
        resolver.ingest_record(record("r1", "src-a", {"color": "red"}))
        resolver.ingest_record(record("r2", "src-a", {"color": "red"}))
        resolver.ingest_observation(observation("o1", "r1", "src-a", 1))
        resolver.ingest_observation(observation("o2", "r2", "src-a", 2))
        resolver.add_claim(claim("c1", "o1", "o2", DIFFERENT_FROM, ("r1", "r2")))
        resolver.add_claim(claim("c2", "o1", "o2", SAME_AS, ("r1", "r2")))
        resolved = resolver.resolve()
        self.assertIn(("blocked_by_different_from"),
                      [q[1] for q in resolved["needs"]])

    def test_revocation_appends_and_reverts(self):
        resolver, claim = self._resolver()
        trust, record, observation, _ = _world()
        resolver2 = Resolver(trust)
        resolver2.ingest_record(record("r1", "src-a", {"color": "red"}))
        resolver2.ingest_record(record("r2", "src-a", {"color": "red"}))
        resolver2.ingest_observation(observation("o1", "r1", "src-a", 1))
        resolver2.ingest_observation(observation("o2", "r2", "src-a", 2))
        resolver2.add_claim(claim("c1", "o1", "o2", SAME_AS, ("r1", "r2")))
        self.assertEqual(resolver2.resolve()["groups"], 1)
        resolver2.revoke("c1", "counterexample")
        self.assertEqual(resolver2.resolve()["groups"], 2)
        self.assertTrue(resolver2.ledger.audit()["ok"])
        self.assertEqual(len(resolver2.ledger.of_kind("claim_revoked")), 1)


class PartitionTests(unittest.TestCase):
    def test_forbidden_pairs_never_merge(self):
        obs = [ObservationIdentity("o1", "r1", "t", 1, "src-a", "x"),
               ObservationIdentity("o2", "r2", "t", 2, "src-a", "x")]
        partition = Partition(obs)
        partition.forbid("o1", "o2")
        self.assertFalse(partition.union("o1", "o2"))
        self.assertEqual(len(partition.groups()), 2)


class IdentityCodeTests(unittest.TestCase):
    def test_wrong_merge_buys_exactly_nothing(self):
        self.assertLessEqual(identity_mdl.contamination_gain()["gain_bits"], 1e-9)

    def test_verified_merge_buys_bits(self):
        self.assertGreater(identity_mdl.evidence_gain()["gain_bits"], 0)

    def test_dispute_costs_more_than_either_branch(self):
        disputed = identity_mdl.disputed(identity_mdl.corrupted_merge())
        separate = identity_mdl.encode(identity_mdl.distinct_pair())["total_bits"]
        self.assertGreater(disputed["total_bits"], separate)

    def test_unverified_link_is_counted(self):
        self.assertEqual(identity_mdl.encode(identity_mdl.corrupted_merge())["unverified_links"], 1)


class CodingAuditTests(unittest.TestCase):
    def test_mirror_matches_the_shipped_encoder(self):
        self.assertTrue(coding_audit.default_matches_reference()["matches"])

    def test_g1_separation_shrinks_linearly_in_the_flag_price(self):
        margins = []
        for flag in coding_audit.REUSE_FLAG_COSTS:
            from adgi.acs.structure import synthetic_pair
            a, b = synthetic_pair()
            margins.append(coding_audit.separation(a, b, param_scheme="one_bit_per_label",
                                                   reuse_flag_bits=flag)["separation_bits"])
        steps = [round(margins[i] - margins[i + 1], 6) for i in range(len(margins) - 1)]
        self.assertTrue(all(abs(s - 1.0) < 1e-6 for s in steps))

    def test_the_boundary_is_computed_not_assumed(self):
        report = coding_audit.sweep()
        self.assertGreater(report["critical_reuse_flag_bits"], 4.0)
        self.assertLess(report["critical_label_price_bits"], 3.0)

    def test_g2_really_is_encoding_sensitive(self):
        report = coding_audit.sweep()
        self.assertFalse(report["g2_holds_under_all_param_schemes"])


class AdversarialTests(unittest.TestCase):
    def test_all_eight_scenarios_are_caught(self):
        results = adversarial.run_all()
        missed = [r["id"] for r in results if not r["detected"]]
        self.assertEqual(missed, [])

    def test_p6_keeps_the_signature_and_refuses_the_claim(self):
        result = adversarial.p6_trusted_source_wrong()
        self.assertTrue(result["evidence"]["signature_valid"])
        self.assertNotEqual(result["evidence"]["claim_status"], "accepted")


class GateTests(unittest.TestCase):
    def test_five_gates_pass(self):
        gates = identity_gates.run_gates()
        self.assertEqual([g["name"].split("_")[0] for g in gates], ["G1", "G2", "G3", "G4", "G5"])
        self.assertTrue(all(g["passed"] for g in gates))

    def test_identity_failure_blocks_rather_than_softens(self):
        gates = identity_gates.run_gates()
        broken = copy.deepcopy(gates)
        broken[0]["passed"] = False
        self.assertEqual(machine.decide_acs06(gates=broken)["state"], "IDENTITY_UNVERIFIED")

    def test_a_missing_gate_is_not_a_pass(self):
        gates = identity_gates.run_gates()[:-1]
        result = machine.decide_acs06(gates=gates)
        self.assertEqual(result["state"], "BLOCKED")
        self.assertTrue(result["later_stages_may_not_be_cited"])

    def test_passing_identity_does_not_upgrade_the_payoff(self):
        gates = identity_gates.run_gates()
        result = machine.decide_acs06(gates=gates, alpha81_state="GAIN_NOT_CONFIRMED")
        self.assertEqual(result["state"], "IDENTITY_PROVENANCE_ESTABLISHED")
        self.assertEqual(result["alpha81_state_carried"], "GAIN_NOT_CONFIRMED")
        self.assertIn("not", result["scope"])


if __name__ == "__main__":
    unittest.main()