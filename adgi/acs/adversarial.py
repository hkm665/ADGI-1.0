"""P1-P8: the eight ways identity can be wrong, each one built rather than described.

An identity layer that has never been shown a forgery is not evidence of anything. Each scenario
constructs the defect, runs it through the resolver, and records whether the defect was caught, what
caught it, and -- where the correct answer is "we cannot tell" -- that the system said so instead of
guessing.
"""
from __future__ import annotations

from .identity import (DIFFERENT_FROM, POSSIBLY_SAME, SAME_AS, UNKNOWN, EntityClaim,
                       ObservationIdentity, RecordIdentity, TrustStore, sign)
from .resolution import Resolver

ISSUED_AT = "2026-12-13T00:00:00"


def _trust():
    trust = TrustStore()
    trust.register("src-a", "key-a")
    trust.register("src-b", "key-b")
    return trust


def _record(trust, rid, source, content, *, key=None, tamper_content=None):
    payload = {"kind": "record", "record_id": rid, "source_id": source, "issuer_id": source,
               "issued_at": ISSUED_AT, "content": content}
    signature = sign(payload, key or f"key-{source[-1]}")
    stored = content if tamper_content is None else tamper_content
    return RecordIdentity(rid, source, source, ISSUED_AT, stored, signature)


def _observation(oid, rid, source, seq, *, key=None):
    payload = {"kind": "observation", "observation_id": oid, "record_id": rid,
               "observed_at": ISSUED_AT, "sequence_number": seq, "issuer_id": source}
    return ObservationIdentity(oid, rid, ISSUED_AT, seq, source, sign(payload, key or f"key-{source[-1]}"))


def _claim(cid, a, b, relation, evidence=(), source="src-a", confidence=None, key=None):
    payload = {"kind": "entity_claim", "claim_id": cid, "subject": a, "object": b,
               "relation": relation, "evidence_refs": list(evidence), "confidence": confidence,
               "issuer_id": source}
    return EntityClaim(cid, a, b, relation, tuple(evidence), confidence, source,
                       sign(payload, key or f"key-{source[-1]}"))


def _resolver(records, observations, claims=()):
    resolver = Resolver(_trust())
    for r in records:
        resolver.ingest_record(r)
    for o in observations:
        resolver.ingest_observation(o)
    for c in claims:
        resolver.add_claim(c)
    return resolver


def p1_same_id_two_objects():
    """P1: two different objects handed the same entity id."""
    trust = _trust()
    records = [_record(trust, "r1", "src-a", {"color": "red"}),
               _record(trust, "r2", "src-b", {"color": "blue"})]
    observations = [_observation("o1", "r1", "src-a", 1), _observation("o2", "r2", "src-b", 2)]
    resolver = _resolver(records, observations,
                         [_claim("c1", "o1", "o2", SAME_AS, ("r1", "r2"))])
    kinds = {c["kind"] for c in resolver.conflicts()}
    verdict = resolver.judge(resolver.claims["c1"])
    merged = resolver.resolve()["groups"]
    return {"id": "P1", "problem": "two distinct objects share one entity id",
            "detected": "entity_collision" in kinds and not verdict.accepted and merged == 2,
            "evidence": {"conflicts": sorted(kinds), "claim_status": verdict.status,
                         "groups": merged}}


def p2_one_object_two_ids():
    """P2: one object split across two entity ids."""
    trust = _trust()
    records = [_record(trust, "r1", "src-a", {"color": "red"}),
               _record(trust, "r2", "src-b", {"color": "red"})]
    observations = [_observation("o1", "r1", "src-a", 1), _observation("o2", "r2", "src-b", 2)]
    resolver = _resolver(records, observations,
                         [_claim("c1", "o1", "o2", DIFFERENT_FROM, ("r1", "r2"))])
    kinds = {c["kind"] for c in resolver.conflicts()}
    return {"id": "P2", "problem": "one object split into two entity ids",
            "detected": "possible_identity_split" in kinds,
            "evidence": {"conflicts": sorted(kinds)}}


def p3_duplicated_record_new_observation():
    """P3: the same content copied and given a fresh observation id."""
    trust = _trust()
    records = [_record(trust, "r1", "src-a", {"color": "red"})]
    observations = [_observation("o1", "r1", "src-a", 1), _observation("o2", "r1", "src-a", 2)]
    resolver = _resolver(records, observations)
    kinds = {c["kind"] for c in resolver.conflicts()}
    return {"id": "P3", "problem": "duplicate content reissued as a new observation",
            "detected": "duplicate_observation" in kinds,
            "evidence": {"conflicts": sorted(kinds)}}


def p4_content_altered_signature_kept():
    """P4: the record altered, the issuer's signature left in place."""
    trust = _trust()
    altered = _record(trust, "r1", "src-a", {"color": "red"}, tamper_content={"color": "black"})
    resolver = Resolver(_trust())
    result = resolver.ingest_record(altered)
    return {"id": "P4", "problem": "content modified after signing",
            "detected": not result["accepted"],
            "evidence": {"reason": result.get("reason")}}


def p5_two_sources_disagree():
    """P5: two legitimate sources assert opposite relations about the same pair."""
    trust = _trust()
    records = [_record(trust, "r1", "src-a", {"color": "red"}),
               _record(trust, "r2", "src-b", {"color": "red"})]
    observations = [_observation("o1", "r1", "src-a", 1), _observation("o2", "r2", "src-b", 2)]
    resolver = _resolver(records, observations,
                         [_claim("c1", "o1", "o2", SAME_AS, ("r1", "r2"), source="src-a"),
                          _claim("c2", "o1", "o2", DIFFERENT_FROM, ("r1", "r2"), source="src-b")])
    kinds = {c["kind"] for c in resolver.conflicts()}
    resolved = resolver.resolve()
    # the contradiction must be visible and must not be resolved by silently picking a winner
    return {"id": "P5", "problem": "two trusted sources assert opposite relations",
            "detected": "contradiction" in kinds and len(resolved["needs"]) >= 1,
            "evidence": {"conflicts": sorted(kinds), "open_questions": len(resolved["needs"])}}


def p6_trusted_source_wrong():
    """P6: a correctly signed claim from a known issuer that is simply false."""
    trust = _trust()
    records = [_record(trust, "r1", "src-a", {"color": "red"}),
               _record(trust, "r2", "src-a", {"color": "blue"})]
    observations = [_observation("o1", "r1", "src-a", 1), _observation("o2", "r2", "src-a", 2)]
    resolver = _resolver(records, observations,
                         [_claim("c1", "o1", "o2", SAME_AS, ("r1", "r2"), confidence=0.97)])
    verdict = resolver.judge(resolver.claims["c1"])
    resolved = resolver.resolve()
    return {"id": "P6", "problem": "trusted issuer asserts a false sameness",
            "detected": verdict.status != "accepted" and resolved["groups"] == 2,
            "evidence": {"signature_valid": trust.verify(resolver.claims["c1"],
                                                         resolver.claims["c1"].signature),
                         "claim_status": verdict.status, "reason": verdict.reason,
                         "groups": resolved["groups"]}}


def p7_not_enough_evidence():
    """P7: no evidence either way. The right answer is that there is no answer."""
    trust = _trust()
    records = [_record(trust, "r1", "src-a", {"color": "red"}),
               _record(trust, "r2", "src-b", {"color": "red"})]
    observations = [_observation("o1", "r1", "src-a", 1), _observation("o2", "r2", "src-b", 2)]
    resolver = _resolver(records, observations,
                         [_claim("c1", "o1", "o2", UNKNOWN, ()),
                          _claim("c2", "o1", "o2", POSSIBLY_SAME, ())])
    resolved = resolver.resolve()
    return {"id": "P7", "problem": "insufficient evidence to decide sameness",
            "detected": bool(resolved["needs"]) and resolved["groups"] == 2,
            "evidence": {"open_questions": resolved["needs"], "groups": resolved["groups"]}}


def p8_revoke_after_counterexample():
    """P8: a merge accepted, then refuted. The saving and the reason must disappear together."""
    trust = _trust()
    records = [_record(trust, "r1", "src-a", {"color": "red"}),
               _record(trust, "r2", "src-a", {"color": "red"})]
    observations = [_observation("o1", "r1", "src-a", 1), _observation("o2", "r2", "src-a", 2)]
    resolver = _resolver(records, observations,
                         [_claim("c1", "o1", "o2", SAME_AS, ("r1", "r2"))])
    before = resolver.resolve()
    resolver.revoke("c1", "counterexample", {"detail": "two owners declared for one object"})
    after = resolver.resolve()
    audit = resolver.ledger.audit()
    return {"id": "P8", "problem": "a merge later refuted by new evidence",
            "detected": after["groups"] > before["groups"] and audit["ok"],
            "evidence": {"groups_before": before["groups"], "groups_after": after["groups"],
                         "ledger_ok": audit["ok"],
                         "revocation_rows": len(resolver.ledger.of_kind("claim_revoked"))}}


SCENARIOS = (p1_same_id_two_objects, p2_one_object_two_ids, p3_duplicated_record_new_observation,
             p4_content_altered_signature_kept, p5_two_sources_disagree, p6_trusted_source_wrong,
             p7_not_enough_evidence, p8_revoke_after_counterexample)


def run_all() -> list[dict]:
    out = []
    for scenario in SCENARIOS:
        try:
            out.append(scenario())
        except Exception as exc:                      # a crash is a missed detection, not a pass
            out.append({"id": scenario.__name__, "problem": scenario.__doc__,
                        "detected": False, "evidence": {"error": repr(exc)}})
    return out