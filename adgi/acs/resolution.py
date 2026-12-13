"""Entity resolution as a *decision under evidence*, not as reading an id field.

Three things this module refuses to do, each because it is how a guess silently becomes a fact:

1. Merge on a signed claim alone. A signature proves attribution. If a trusted issuer says two
   observations are the same object and the content disagrees, the claim is kept, marked
   *unsupported*, and the merge is withheld. A trusted source is allowed to be wrong.
2. Answer a binary question when the evidence supports neither answer. ``UNKNOWN`` and
   ``POSSIBLY_*`` are first-class outcomes and stay in the record.
3. Erase a mistake. Revocation appends; the old belief and the reason it was held remain legible.

What a successful merge has to be paid for is in ``identity_mdl``: an unverified link must name
which entity it joins, which is expensive, so merging two objects cannot make the code shorter
unless the objects really were one. That is the mechanism, not a penalty switch.
"""
from __future__ import annotations

import dataclasses

from .identity import (DIFFERENT_FROM, MERGE_RELATIONS, POSSIBLY_DIFFERENT, POSSIBLY_SAME,
                       RELATIONS, SAME_AS, UNKNOWN, EntityClaim, Ledger, ObservationIdentity,
                       RecordIdentity, TrustStore, content_digest)

REJECT_SIGNATURE = "signature_invalid"
REJECT_ISSUER = "issuer_not_permitted"
REJECT_UNSUPPORTED = "signed_but_unsupported"
REJECT_CONTRADICTED = "contradicted_by_verified_different"


@dataclasses.dataclass
class ClaimVerdict:
    claim: EntityClaim
    status: str            # accepted | unsupported | rejected | contested
    reason: str = ""

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"


class Partition:
    """Union-find over observation ids, plus everything it is *not* allowed to merge."""

    def __init__(self, observations):
        self._parent = {o.observation_id: o.observation_id for o in observations}
        self.forbidden: set = set()
        self.open_questions: list[tuple] = []
        self.merged_pairs: list[tuple] = []

    def find(self, item):
        while self._parent[item] != item:
            self._parent[item] = self._parent[self._parent[item]]
            item = self._parent[item]
        return item

    def union(self, a, b) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self._blocked(ra, rb):
            return False
        self._parent[ra] = rb
        self.merged_pairs.append((a, b))
        return True

    def _blocked(self, ra, rb) -> bool:
        members_a = {k for k in self._parent if self.find(k) == ra}
        members_b = {k for k in self._parent if self.find(k) == rb}
        return any((a, b) in self.forbidden or (b, a) in self.forbidden
                   for a in members_a for b in members_b)

    def forbid(self, a, b):
        self.forbidden.add(tuple(sorted((a, b))))

    def groups(self) -> dict:
        out: dict[str, list] = {}
        for item in self._parent:
            out.setdefault(self.find(item), []).append(item)
        return {k: sorted(v) for k, v in out.items()}

    def group_of(self, item) -> str:
        return self.find(item)

    def needs(self) -> list:
        return list(self.open_questions)


class Resolver:
    """Ingest, verify, resolve, and keep the whole chain of why."""

    def __init__(self, trust: TrustStore | None = None, ledger: Ledger | None = None):
        self.trust = trust or TrustStore()
        self.ledger = ledger or Ledger()
        self.records: dict[str, RecordIdentity] = {}
        self.observations: dict[str, ObservationIdentity] = {}
        self.claims: dict[str, EntityClaim] = {}
        self.revoked: set = set()

    # -- ingest ---------------------------------------------------------------------------------
    def ingest_record(self, record: RecordIdentity) -> dict:
        ok_signature = self.trust.verify(record, record.signature)
        permitted = self.trust.can(record.issuer_id, "record")
        if not (ok_signature and permitted):
            reason = REJECT_SIGNATURE if not ok_signature else REJECT_ISSUER
            self.ledger.append("record_rejected", {"record_id": record.record_id,
                                                   "reason": reason})
            return {"accepted": False, "reason": reason}
        self.records[record.record_id] = record
        self.ledger.append("record_accepted", {"record_id": record.record_id,
                                               "content_hash": record.content_hash,
                                               "source_id": record.source_id})
        return {"accepted": True, "content_hash": record.content_hash}

    def ingest_observation(self, observation: ObservationIdentity) -> dict:
        if observation.record_id not in self.records:
            self.ledger.append("observation_rejected", {"observation_id": observation.observation_id,
                                                        "reason": "unknown_record"})
            return {"accepted": False, "reason": "unknown_record"}
        ok = self.trust.verify(observation, observation.signature) and \
            self.trust.can(observation.issuer_id, "observation")
        if not ok:
            self.ledger.append("observation_rejected", {"observation_id": observation.observation_id,
                                                        "reason": REJECT_SIGNATURE})
            return {"accepted": False, "reason": REJECT_SIGNATURE}
        self.observations[observation.observation_id] = observation
        self.ledger.append("observation_accepted", {"observation_id": observation.observation_id,
                                                    "record_id": observation.record_id})
        return {"accepted": True}

    # -- claims ---------------------------------------------------------------------------------
    def add_claim(self, claim: EntityClaim, verdict: ClaimVerdict | None = None) -> ClaimVerdict:
        self.claims[claim.claim_id] = claim
        verdict = verdict or self.judge(claim)
        self.ledger.append("claim_recorded", {"claim_id": claim.claim_id,
                                              "relation": claim.relation,
                                              "status": verdict.status,
                                              "reason": verdict.reason})
        return verdict

    def judge(self, claim: EntityClaim) -> ClaimVerdict:
        """Signature first, then evidence. Passing the first is not passing the second."""
        if not self.trust.verify(claim, claim.signature):
            return ClaimVerdict(claim, "rejected", REJECT_SIGNATURE)
        sub = self.observations.get(claim.subject_observation_id)
        obj = self.observations.get(claim.object_observation_id)
        if sub is None or obj is None:
            return ClaimVerdict(claim, "rejected", "observation_unknown")

        if claim.relation == SAME_AS:
            if self._supported(claim, sub, obj):
                return ClaimVerdict(claim, "accepted")
            # signed by a trusted issuer, still not enough: this is P6. The claim is kept and
            # recorded, but it is not allowed to merge.
            return ClaimVerdict(claim, "unsupported", REJECT_UNSUPPORTED)
        if claim.relation == DIFFERENT_FROM:
            return ClaimVerdict(claim, "accepted")
        return ClaimVerdict(claim, "open", claim.relation)

    def _supported(self, claim: EntityClaim, sub, obj) -> bool:
        """Evidence has to *support* sameness, not merely exist.

        This is where a signed claim from a trusted issuer is still allowed to be wrong (P6). A
        plausible-looking evidence list attached to a claim whose records say otherwise is exactly
        the case that must not merge: resolvable references are necessary, not sufficient.
        """
        refs = list(claim.evidence_refs)
        if any(r not in self.records and r not in self.observations for r in refs):
            return False
        content_a = self.records.get(sub.record_id)
        content_b = self.records.get(obj.record_id)
        if content_a is None or content_b is None:
            return False
        if content_a.content_hash == content_b.content_hash:
            return True
        # an independent attestation can carry a merge the content alone cannot
        for ref in refs:
            record = self.records.get(ref)
            if record is not None and record.content.get("attests_identity") is True:
                return True
        return False

    def revoke(self, claim_id: str, reason: str, counterexample: dict | None = None) -> dict:
        if claim_id not in self.claims:
            raise KeyError(claim_id)
        self.revoked.add(claim_id)
        entry = self.ledger.append("claim_revoked", {"claim_id": claim_id, "reason": reason,
                                                     "counterexample": counterexample or {}})
        return {"revoked": claim_id, "reason": reason, "ledger_index": entry["index"]}

    # -- resolution -----------------------------------------------------------------------------
    def resolve(self) -> dict:
        """Build the partition, and keep every question the evidence cannot close."""
        partition = Partition([self.observations[k] for k in sorted(self.observations)])
        verdicts = {}
        for claim_id in sorted(self.claims):
            if claim_id in self.revoked:
                continue
            claim = self.claims[claim_id]
            verdict = self.judge(claim)
            verdicts[claim_id] = verdict
            if claim.relation == DIFFERENT_FROM and verdict.accepted:
                partition.forbid(claim.subject_observation_id, claim.object_observation_id)
        for claim_id, verdict in verdicts.items():
            claim = verdict.claim
            if claim.relation not in MERGE_RELATIONS:
                if claim.relation in (UNKNOWN, POSSIBLY_SAME, POSSIBLY_DIFFERENT):
                    partition.open_questions.append((claim.pair, claim.relation))
                continue
            if verdict.accepted:
                if not partition.union(claim.subject_observation_id, claim.object_observation_id):
                    # the merge was supported but contradicted by a verified difference: keep both
                    # the claim and the reason it could not be applied
                    partition.open_questions.append((claim.pair, "blocked_by_different_from"))
            else:
                # signed but unsupported, or rejected: never merged, and the reason survives
                partition.open_questions.append((claim.pair, f"{verdict.status}:{verdict.reason}"))
        return {"partition": partition.groups(), "needs": partition.needs(),
                "verdicts": {k: v.status for k, v in verdicts.items()},
                "groups": len(partition.groups())}

    # -- integrity ------------------------------------------------------------------------------
    def conflicts(self) -> list[dict]:
        """Every way the identity layer can be wrong, checked against content rather than ids."""
        found: list[dict] = []
        by_hash: dict[str, list[str]] = {}
        for obs_id in sorted(self.observations):
            record = self.records.get(self.observations[obs_id].record_id)
            if record is None:
                continue
            by_hash.setdefault(record.content_hash, []).append(obs_id)

        stated: dict[str, set] = {}
        for claim_id in sorted(self.claims):
            if claim_id in self.revoked:
                continue
            claim = self.claims[claim_id]
            if claim.relation != SAME_AS:
                continue
            for obs_id in (claim.subject_observation_id, claim.object_observation_id):
                stated.setdefault(obs_id, set()).add(claim.claim_id)

        # an entity id claimed for observations whose content cannot be the same object
        for group in self._claimed_groups():
            hashes = {self.records[self.observations[o].record_id].content_hash
                      for o in group if o in self.observations
                      and self.observations[o].record_id in self.records}
            if len(hashes) > 1:
                found.append({"kind": "entity_collision", "observations": sorted(group),
                              "detail": "one entity asserted over incompatible record contents"})

        # identical content under two different claimed entities: a possible erroneous split
        claimed = self._entity_of_observation()
        for digest, obs_ids in by_hash.items():
            entities = {claimed.get(o) for o in obs_ids if claimed.get(o)}
            if len(entities) > 1:
                found.append({"kind": "possible_identity_split", "observations": sorted(obs_ids),
                              "detail": "identical content asserted to be different objects"})

        # the same content observed twice under one record: a duplicate, not two sightings
        for digest, obs_ids in by_hash.items():
            records = {self.observations[o].record_id for o in obs_ids}
            if len(obs_ids) > len(records):
                found.append({"kind": "duplicate_observation", "observations": sorted(obs_ids),
                              "detail": "identical content reused as a second observation"})

        # same pair asserted both same and different
        relations: dict[tuple, set] = {}
        for claim_id in sorted(self.claims):
            if claim_id in self.revoked:
                continue
            claim = self.claims[claim_id]
            relations.setdefault(claim.pair, set()).add(claim.relation)
        for pair, rels in relations.items():
            if SAME_AS in rels and DIFFERENT_FROM in rels:
                found.append({"kind": "contradiction", "observations": list(pair),
                              "detail": "same and different asserted for one pair"})
        return found

    def _entity_of_observation(self) -> dict:
        partition = Partition([self.observations[k] for k in sorted(self.observations)])
        for claim_id in sorted(self.claims):
            if claim_id in self.revoked:
                continue
            claim = self.claims[claim_id]
            if claim.relation == SAME_AS and self.judge(claim).accepted:
                partition.union(claim.subject_observation_id, claim.object_observation_id)
        return {o: partition.find(o) for o in self.observations}

    def _claimed_groups(self) -> list[set]:
        groups: dict[str, set] = {}
        for claim_id in sorted(self.claims):
            claim = self.claims[claim_id]
            if claim.relation != SAME_AS:
                continue
            key = claim.pair
            groups.setdefault(claim.subject_observation_id, set()).update(key)
            groups.setdefault(claim.object_observation_id, set()).update(key)
        seen, out = set(), []
        for members in groups.values():
            key = tuple(sorted(members))
            if key in seen:
                continue
            seen.add(key)
            out.append(set(members))
        return out