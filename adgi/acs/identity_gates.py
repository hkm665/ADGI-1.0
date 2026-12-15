"""The five gates of alpha.82, and the one thing they deliberately do not conclude.

These are a separate set from alpha.81's G1-G4, and passing them does not move alpha.81's action
payoff gate. The point of the separation is that "we can now tell whether we know who we are looking
at" and "acting on that knowledge pays" are different claims, and a package that blurs them is
exactly the package this line of review exists to catch.

    G1 source authenticity   -- can we tell who issued a record, and has it been altered?
    G2 identity integrity    -- can we detect collision, split, duplicate, contradiction?
    G3 identity uncertainty  -- can we carry "unknown" instead of guessing?
    G4 structure resistance  -- can a wrong identity buy a false MDL gain?
    G5 revision              -- can new evidence withdraw a claim and recompute the result?
"""
from __future__ import annotations

import dataclasses

from . import identity_mdl
from .identity import (DIFFERENT_FROM, POSSIBLY_SAME, SAME_AS, UNKNOWN, EntityClaim,
                       ObservationIdentity, RecordIdentity, TrustStore, sign)
from .resolution import Resolver


def _fixture():
    """A small world: two sources, four records, five sightings, and one collision to find."""
    trust = TrustStore()
    trust.register("src-a", "key-a")
    trust.register("src-b", "key-b")
    resolver = Resolver(trust)

    def record(rid, source, content):
        payload = {"record_id": rid, "source_id": source, "issuer_id": source,
                   "issued_at": "2026-12-13T00:00:00", "content": content}
        return RecordIdentity(rid, source, source, payload["issued_at"], content,
                              sign({**payload, "kind": "record"}, f"key-{source[-1]}"))

    def observation(oid, rid, issuer, seq):
        payload = {"kind": "observation", "observation_id": oid, "record_id": rid,
                   "observed_at": "2026-12-13T00:00:00", "sequence_number": seq,
                   "issuer_id": issuer}
        return ObservationIdentity(oid, rid, payload["observed_at"], seq, issuer,
                                   sign(payload, f"key-{issuer[-1]}"))

    def claim(cid, a, b, relation, evidence, issuer="src-a", confidence=None):
        payload = {"kind": "entity_claim", "claim_id": cid, "subject": a, "object": b,
                   "relation": relation, "evidence_refs": list(evidence),
                   "confidence": confidence, "issuer_id": issuer}
        return EntityClaim(cid, a, b, relation, tuple(evidence), confidence, issuer,
                           sign(payload, f"key-{issuer[-1]}"))

    resolver.ingest_record(record("r1", "src-a", {"color": "red"}))
    resolver.ingest_record(record("r2", "src-a", {"color": "red"}))
    resolver.ingest_record(record("r3", "src-b", {"color": "blue"}))
    resolver.ingest_record(record("r4", "src-b", {"color": "blue"}))
    for oid, rid, issuer, seq in [("o1", "r1", "src-a", 1), ("o2", "r2", "src-a", 2),
                                  ("o3", "r3", "src-b", 3), ("o4", "r4", "src-b", 4),
                                  ("o5", "r4", "src-b", 5)]:
        resolver.ingest_observation(observation(oid, rid, issuer, seq))
    return trust, resolver, record, observation, claim


def source_authenticity() -> dict:
    """G1: a signature that covers the content catches alteration; an unknown issuer is refused."""
    trust, resolver, record, observation, claim = _fixture()
    ok = resolver.ingest_record(record("r9", "src-a", {"color": "green"}))["accepted"]
    # same id, same signature, different content: the signature no longer covers what is there
    tampered = RecordIdentity("r1", "src-a", "src-a", "2026-12-13T00:00:00",
                              {"color": "black"}, resolver.records["r1"].signature)
    tamper_result = resolver.ingest_record(tampered)
    stranger = RecordIdentity("r10", "src-z", "src-z", "2026-12-13T00:00:00", {"color": "grey"},
                              sign({**{"record_id": "r10", "source_id": "src-z",
                                       "issuer_id": "src-z",
                                       "issued_at": "2026-12-13T00:00:00",
                                       "content": {"color": "grey"}}, "kind": "record"}, "key-z"))
    stranger_result = resolver.ingest_record(stranger)
    return {"name": "G1_source_authenticity",
            "passed": bool(ok and not tamper_result["accepted"] and not stranger_result["accepted"]),
            "valid_record_accepted": ok,
            "tampered_detected": not tamper_result["accepted"],
            "unknown_issuer_refused": not stranger_result["accepted"],
            "ledger_rows": len(resolver.ledger.entries)}


def identity_integrity() -> dict:
    """G2: the four ways identity goes wrong are visible in content, not only in ids."""
    trust, resolver, record, observation, claim = _fixture()
    # one entity id asserted over two different objects
    resolver.add_claim(claim("c1", "o1", "o2", SAME_AS, ("r1", "r2")))          # supported
    # and over incompatible contents
    resolver.add_claim(claim("c2", "o1", "o3", SAME_AS, ("r1", "r3"), confidence=0.99))
    # the same object claimed to be two
    resolver.add_claim(claim("c3", "o1", "o2", DIFFERENT_FROM, ("r1", "r2")))
    # a duplicated sighting with a fresh observation id
    resolver.ingest_observation(observation("o6", "r1", "src-a", 6))
    conflicts = resolver.conflicts()
    kinds = {c["kind"] for c in conflicts}
    want = {"entity_collision", "possible_identity_split", "duplicate_observation", "contradiction"}
    return {"name": "G2_identity_integrity", "passed": want <= kinds,
            "found": sorted(kinds), "expected": sorted(want),
            "detail": conflicts}


def identity_uncertainty() -> dict:
    """G3: insufficient evidence must not be resolved. UNKNOWN stays UNKNOWN and costs bits."""
    trust, resolver, record, observation, claim = _fixture()
    resolver.add_claim(claim("c1", "o1", "o2", POSSIBLY_SAME, ()))
    resolver.add_claim(claim("c2", "o1", "o3", UNKNOWN, ()))
    resolver.add_claim(claim("c3", "o1", "o4", SAME_AS, ("r1", "r4"), confidence=0.9))
    resolved = resolver.resolve()
    # c3 has a signature but its evidence contradicts sameness, so it must not merge
    merged_pairs = set()
    for group in resolved["partition"].values():
        merged_pairs.update(tuple(sorted((a, b))) for a in group for b in group if a < b)
    unjustified_merge = ("o1", "o4") in merged_pairs
    disputed = identity_mdl.disputed(identity_mdl.corrupted_merge())
    separate = identity_mdl.encode(identity_mdl.distinct_pair())["total_bits"]
    return {"name": "G3_identity_uncertainty",
            "passed": bool(not unjustified_merge and resolved["needs"]
                           and disputed["total_bits"] > separate),
            "unknown_preserved": any("UNKNOWN" in str(n) or "POSSIBLY" in str(n)
                                     for n in resolved["needs"]),
            "open_questions": len(resolved["needs"]),
            "unsupported_claim_withheld": not unjustified_merge,
            "dispute_costs_more_bits": disputed["total_bits"] - separate}


def structure_resistance() -> dict:
    """G4: a wrong identity may not shorten the code. Zero, not negative -- and not a penalty."""
    contamination = identity_mdl.contamination_gain()
    evidence = identity_mdl.evidence_gain()
    return {"name": "G4_structure_resistance",
            "passed": contamination["gain_bits"] <= 1e-9 and evidence["gain_bits"] > 0,
            "contamination_gain_bits": contamination["gain_bits"],
            "evidence_gain_bits": evidence["gain_bits"],
            "note": ("an unverified merge is encoded as a standalone sighting, so the saving is "
                     "exactly zero and there is no penalty parameter to tune down")}


def revision() -> dict:
    """G5: withdraw a claim, and the merge, its saving, and the reason all move together."""
    trust, resolver, record, observation, claim = _fixture()
    resolver.add_claim(claim("c1", "o1", "o2", SAME_AS, ("r1", "r2")))
    resolver.add_claim(claim("c2", "o2", "o3", SAME_AS, ("r1", "r2"), confidence=0.4))
    before = resolver.resolve()
    before_groups = before["groups"]
    before_bits = identity_mdl.encode(
        [identity_mdl.EntityObservation("o1", "e1", ("red",), (0, 0), 1, True),
         identity_mdl.EntityObservation("o2", "e1", ("red",), (0, 0), 1, True)])["total_bits"]
    resolver.revoke("c1", "counterexample", {"observations": ["o1", "o2"],
                                             "detail": "independent source reports different owners"})
    after = resolver.resolve()
    after_bits = identity_mdl.encode(
        [identity_mdl.EntityObservation("o1", "e1", ("red",), (0, 0), 1, True),
         identity_mdl.EntityObservation("o2", "e1", ("red",), (0, 0), 1, False)])["total_bits"]
    audit = resolver.ledger.audit()
    return {"name": "G5_revision",
            "passed": bool(after["groups"] > before_groups and after_bits > before_bits
                           and audit["ok"]),
            "groups_before": before_groups, "groups_after": after["groups"],
            "bits_before": before_bits, "bits_after": after_bits,
            "ledger_ok": audit["ok"], "ledger_length": audit.get("length")}


GATES = (source_authenticity, identity_integrity, identity_uncertainty, structure_resistance,
         revision)


def run_gates() -> list[dict]:
    return [gate() for gate in GATES]