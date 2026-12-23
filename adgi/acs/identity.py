"""Identity provenance: proving *who issued a claim* is not proving *that the claim is true*.

The distinction this module is built around, in the review's words: a signed id can show who created
it and that it was not altered. It cannot show that the id refers to a real, distinct object. Those
are two different questions with two different failure modes, and collapsing them is how a system
ends up treating its own guess about sameness as a fact, then earning a compression "benefit" from
that guess.

Four kinds of identity are kept apart, because they answer four different questions:

===============  ===========================================  =================================
kind             question                                     failure if conflated
===============  ===========================================  =================================
``record_id``    is this the same record?                     duplicates counted as two objects
``observation``  is this a fresh look at the world?           one observation reused as two
``entity_id``    is this the same object?                     merge/split errors become "facts"
``source_id``    who told us?                                 a trusted source's mistake becomes
                                                              an unappealable truth
===============  ===========================================  =================================

An ``EntityClaim`` is therefore never a fact. It is a *claim*: subject, relation, the evidence it
rests on, who asserted it, and a signature. A verified signature makes the claim *attributable*;
it does not make it *correct*. The system must be able to hold a signed claim from a trusted issuer
and still refuse it, and it must be able to answer ``UNKNOWN`` instead of guessing.
"""
from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
from typing import Iterable

# Same / different is not enough. Forcing a choice when the evidence does not exist is how a guess
# becomes a "fact", and then how a structure gets a discount for believing it.
SAME_AS = "SAME_AS"
DIFFERENT_FROM = "DIFFERENT_FROM"
POSSIBLY_SAME = "POSSIBLY_SAME"
POSSIBLY_DIFFERENT = "POSSIBLY_DIFFERENT"
UNKNOWN = "UNKNOWN"

RELATIONS = (SAME_AS, DIFFERENT_FROM, POSSIBLY_SAME, POSSIBLY_DIFFERENT, UNKNOWN)
# The relations that would let a downstream encoder merge two records into one object.
MERGE_RELATIONS = (SAME_AS,)


def canonical(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def content_digest(content: dict) -> str:
    """What a record actually says, independent of any id attached to it."""
    return hashlib.sha256(canonical(content)).hexdigest()


def sign(payload: dict, key: str) -> str:
    return hmac.new(key.encode("utf-8"), canonical(payload), hashlib.sha256).hexdigest()


@dataclasses.dataclass(frozen=True)
class RecordIdentity:
    record_id: str
    source_id: str
    issuer_id: str
    issued_at: str
    content: dict            # the payload the signature covers
    signature: str

    @property
    def content_hash(self) -> str:
        return content_digest(self.content)

    def payload(self) -> dict:
        return {"kind": "record", "record_id": self.record_id, "source_id": self.source_id,
                "issuer_id": self.issuer_id, "issued_at": self.issued_at,
                "content": self.content}


@dataclasses.dataclass(frozen=True)
class ObservationIdentity:
    observation_id: str
    record_id: str
    observed_at: str
    sequence_number: int
    issuer_id: str
    signature: str

    def payload(self) -> dict:
        return {"kind": "observation", "observation_id": self.observation_id,
                "record_id": self.record_id, "observed_at": self.observed_at,
                "sequence_number": self.sequence_number, "issuer_id": self.issuer_id}


@dataclasses.dataclass(frozen=True)
class EntityClaim:
    """Not a fact. A relation asserted by somebody, resting on something, signed by someone."""

    claim_id: str
    subject_observation_id: str
    object_observation_id: str
    relation: str
    evidence_refs: tuple = ()
    confidence: float | None = None
    issuer_id: str = ""
    signature: str = ""

    def __post_init__(self):
        if self.relation not in RELATIONS:
            raise ValueError(f"unknown relation {self.relation!r}")
        if self.relation == SAME_AS and not self.evidence_refs:
            # A sameness claim with no evidence is an assertion, not an observation. Allowed to
            # exist, not allowed to merge on its own.
            object.__setattr__(self, "evidence_refs", ())

    def payload(self) -> dict:
        return {"kind": "entity_claim", "claim_id": self.claim_id,
                "subject": self.subject_observation_id, "object": self.object_observation_id,
                "relation": self.relation, "evidence_refs": list(self.evidence_refs),
                "confidence": self.confidence, "issuer_id": self.issuer_id}

    @property
    def pair(self) -> tuple:
        return tuple(sorted((self.subject_observation_id, self.object_observation_id)))

    @property
    def has_evidence(self) -> bool:
        return bool(self.evidence_refs)


class TrustStore:
    """Who is allowed to sign what. Registering a key says nothing about being right."""

    def __init__(self):
        self._keys: dict[str, str] = {}
        self._scopes: dict[str, set] = {}

    def register(self, issuer_id: str, key: str, scopes: Iterable[str] = ("record", "observation",
                                                                          "entity_claim")):
        self._keys[issuer_id] = key
        self._scopes[issuer_id] = set(scopes)

    def issuer_for(self, key: str) -> str | None:
        for issuer_id, known in self._keys.items():
            if hmac.compare_digest(known, key):
                return issuer_id
        return None

    def verify(self, obj, signature: str) -> bool:
        key = self._keys.get(getattr(obj, "issuer_id", ""))
        if key is None:
            return False
        if getattr(obj, "payload")() and obj.payload().get("kind") not in self._scopes[obj.issuer_id]:
            return False
        return hmac.compare_digest(sign(obj.payload(), key), signature)

    def can(self, issuer_id: str, kind: str) -> bool:
        return kind in self._scopes.get(issuer_id, set())


class Ledger:
    """Append-only, hash-chained. Every identity decision leaves a row; rows cannot be rewritten.

    The chain is what makes revocation meaningful: a withdrawn claim is not deleted, it is answered
    by a later entry, so the history of *why* the system believed something survives the belief.
    """

    def __init__(self):
        self.entries: list[dict] = []

    def append(self, kind: str, payload: dict) -> dict:
        prev = self.entries[-1]["hash"] if self.entries else "0" * 64
        body = {"index": len(self.entries), "kind": kind, "payload": payload, "prev": prev}
        body["hash"] = hashlib.sha256(canonical({"prev": prev, "kind": kind,
                                                 "payload": payload})).hexdigest()
        self.entries.append(body)
        return body

    def audit(self) -> dict:
        prev = "0" * 64
        for i, entry in enumerate(self.entries):
            if entry["prev"] != prev:
                return {"ok": False, "broken_at": i, "reason": "prev hash mismatch"}
            expected = hashlib.sha256(canonical({"prev": prev, "kind": entry["kind"],
                                                 "payload": entry["payload"]})).hexdigest()
            if entry["hash"] != expected:
                return {"ok": False, "broken_at": i, "reason": "entry hash mismatch"}
            prev = entry["hash"]
        return {"ok": True, "length": len(self.entries)}

    def of_kind(self, kind: str) -> list[dict]:
        return [e for e in self.entries if e["kind"] == kind]