# Cross-Generation Revocation, Late Evidence and Lineage Continuity Contract v1

**Status:** Research-only normative proposal; not implemented or security-certified.
**Purpose:** Safely process late compromise evidence, corrections, revocations and deletion obligations across retired and replacement trust generations without reviving old authority or indiscriminately invalidating independent evidence.

## 1. Invariants

1. **No authority resurrection:** retired generations may supply historical evidence candidates only. They cannot grant current permission, clear current EFA barriers, appoint roles or authorize dispatch.
2. **No retroactive rewrite:** historical events and Claim Revisions remain immutable. Corrections create linked events and new revisions.
3. **No indiscriminate cascade:** propagate through typed, verified dependencies. Incomplete closure yields bounded UNKNOWN/QUARANTINED, not a fabricated narrow blast radius.
4. **No false independence:** a new-generation artifact remains affected if it depends on an affected old source, build, validator, time anchor, operator, storage or specification.
5. **No event-time shortcut:** issuer sequence, generation, effective-time interval, observation time and ingestion time are separate.
6. **No deletion-as-scientific-falsity:** privacy erasure, scientific correction, trust revocation and revision supersession are distinct.
7. **No cached permission:** historical ALLOW, approval, Admission or Dispatch records never renew current authorization.

## 2. Typed event families

Every event binds event ID, schema version, issuer/generation/key, stream/sequence/checkpoint, exact subject and revision digests, effective interval, observation/ingestion time, clock uncertainty, scope/purpose, evidence and dependency closure, impact completeness, correction/revocation references, target generation and signature metadata.

Event families are separate:
- TRUST_COMPROMISE: key, issuer, IdP, builder, validator or time-root compromise.
- AUTHORITY_REVOCATION: role, grant, signer capability or route permission withdrawn.
- SCIENTIFIC_CORRECTION: source data, label, mapping, graph, assumption or estimand corrected.
- SOURCE_RETRACTION: source issuer withdraws an assertion/dataset.
- PRIVACY_ERASURE: lawful deletion/minimization obligation.
- REVISION_SUPERSESSION: a newer revision replaces/narrows the current reference; does not prove the old claim false.
- POLICY_SUPERSESSION: current policy changes; historical decisions remain pinned to their old policy.
- PROVIDER_ROUTE_REVOCATION: future route use blocked; historical receipts remain.
- BARRIER_RESOLUTION: exact committed barrier resolved through current BRD.
- RETENTION_EXPIRY: retention disposition, not scientific invalidation.

Misclassified events are corrected by a new signed event referencing the original; consumers never mutate an event's type.

## 3. Cross-generation bridge

A current-generation Cross-Generation Event Bridge Manifest (CGBM) specifies:
- source/destination generations and accepted historical issuer classes;
- historical key/role/scope/time validation rules;
- schema/canonicalization versions and allowed event families/effects;
- tenant/domain scope mapping and isolation;
- chronology/compromise-interval rules;
- sequence, checkpoint and impact-completeness requirements;
- replay horizon and tombstone retention;
- current-generation approvers, policy version and unsupported event behavior.

CGBM is a current policy for considering historical assertions, not a delegation of old authority. Approval-bound changes invalidate prior bridge approval.

Retired-generation event ingress proceeds through distinct milestones:
`RECEIVED_UNVERIFIED → HISTORICAL_SIGNATURE_VERIFIED → HISTORICAL_AUTHORITY_VERIFIED → CHRONOLOGY_BOUNDED → IMPACT_CLOSURE_VERIFIED → BRIDGE_TRANSLATED → CURRENT_REVIEW_REQUIRED`

Where appropriate, current enforcement then follows existing PA→TED/ICP→EFA FENCE COMMIT→SOURCE ACTIVATE protocol. Other terminal outcomes include HISTORICAL_ONLY, REJECTED, EVENT_CONFLICT, EVENT_GAP_UNKNOWN and REPLAY_DETECTED. These are not a single linear state machine; cryptographic verification does not imply authority or truth.

## 4. Ordering, late arrival and replay

Ordering keys are tuples `(issuer, generation, stream, sequence, checkpoint_digest)`. Never compare raw sequence numbers across authorities or generations. EFA sequence/receipt remains a separate namespace.

Effective time is an uncertainty interval `[t_min,t_max]` with source and uncertainty. If it overlaps a compromise interval, event ordering is UNKNOWN unless independent causal/sequence evidence establishes order.

Late events are classified as effective-before-recovery/received-after, effective-after-recovery/received-late, boundary-overlapping, or unbounded. A late event may invalidate recovery assumptions; it does not automatically taint every post-recovery artifact. Follow the dependency graph, including old inputs embedded in new-generation builds.

Same event ID and digest is idempotent. Same ID with different digest, or same sequence with incompatible digest, yields EVENT_CONFLICT/EQUIVOCATION and quarantine. Missing sequence/checkpoint continuity yields EVENT_GAP_UNKNOWN; a higher sequence alone does not close a gap. Replay protection cannot be claimed beyond the retained checkpoint/tombstone horizon.

## 5. Typed impact propagation

For each event, bind the dependency graph snapshot/version, traversal algorithm/query, affected node set/count/partition coverage/root, exclusions, unresolved edges, validator build and independent verification.

Impact classes are independent and may coexist:
- AUTHORITY_ONLY: issuer/role/approval reliance changes; scientific content may remain valid.
- ORIGIN_ONLY: provenance uncertain; independent acquisition may survive.
- BYTE_INTEGRITY: payload integrity suspect; reconstruct independently or reject.
- EPISTEMIC: data/labels/mapping/graph/assumptions/estimand change; re-identify/re-estimate.
- CHRONOLOGY: event order/freshness changes; content may remain intact.
- PRIVACY: deletion/restriction obligations apply; scientific validity is assessed separately.
- OPERATIONAL: ACL, route, admission or dispatch permission changes.

Descendant outcomes include REVALIDATE, RE_DERIVE, REIDENTIFICATION_REQUIRED, PARTIAL_IDENTIFICATION_ONLY, HISTORICAL_ONLY, HARD_BLOCK, SCOPE_NARROW, PRIVACY_ACTION_REQUIRED and UNKNOWN. Reachability alone is not enough: assess which property depends on the affected node.

A Claim Revision is never edited in place. Authority-only change may preserve historical scientific validity but block current consequential use. Data/label/mapping/assumption change creates a new revision and recomputation. Provider route revocation does not invalidate science. Erasure may make a claim non-reproducible without proving its historical result false. Incomplete closure prevents a precise blast-radius claim.

## 6. Four separate planes

### 6.1 Scientific correction
Creates a corrected source revision and typed impact evidence; may require re-identification, re-estimation, scope narrowing or historical-only status. It does not itself revoke user access or erase payloads.

### 6.2 Trust and authority revocation
Changes reliance on a key/issuer/validator or current capability. Consequential actions require current-generation PA semantics and EFA barriers. Old-generation assertions cannot create current ALLOW or clear a barrier.

### 6.3 Privacy erasure and retention
Verify requester/authority and legal/policy basis; enumerate replicas, indexes, caches, exports, backups and derived artifacts; apply erase, cryptographic erasure, irreversible anonymization or lawful retention exception; propagate to processors; collect completion receipts and unresolved replicas. A hash/pseudonymous identifier may remain personal data if linkable. Legal hold requires restricted isolation, not silent deletion or broad exposure.

Deletion tombstones bind request/basis, subject/data scope, exact object/replica/index/cache selectors, required action, effective time/deadline, minimal anti-resurrection token, completion evidence and hold/exception. Restore pipelines MUST replay authenticated tombstones before indexing/materialization. If tombstone history is incomplete, restored content remains quarantined. Deletion traversal and scientific impact traversal are separate DAGs.

### 6.4 Revision and policy supersession
Supersession changes the current reference, not historical truth. Decisions retain pinned old revision/policy; new actions resolve current revision/policy under current scope and epoch.

## 7. Current enforcement and barrier resolution

A consequential late event is validated by current PA, persisted as immutable TED, bounded by ICP, committed by EFA in the same partition ordering as Dispatch, and activated at source only after EFA receipt. Descendants are then re-evaluated. BRD may resolve only the exact referenced barrier after current-generation revalidation.

Incomplete multi-partition coverage is PARTIALLY_FENCED; use a protective parent barrier or UNKNOWN/deny for uncovered scope. If Dispatch was committed or Provider handoff occurred, record the irreversibility boundary. Do not claim later revocation recalls a request already received by a Provider.

## 8. Required artifacts

- CGBM: Cross-Generation Event Bridge Manifest.
- HEVR: Historical Event Verification Report.
- LEICC: Late Event Impact Closure Certificate.
- DRM: Descendant Re-evaluation Manifest.
- PEPM: Privacy Erasure Propagation Manifest.
- DCR: Deletion Completion Receipt.
- CGER: Current-Generation Enforcement Receipt.
- CRRR: Claim Revision Revalidation Report.
- RTRR: Restore Tombstone Reconciliation Receipt.

Each binds digest, generation, issuer, scope, policy, dependency closure, validator, time interval, evidence references and limitations. None is a bearer permission.

## 9. Adversarial acceptance scenarios (not executed)

1. Old IdP compromise discovered after recovery: affected role assertions are re-adjudicated; unrelated scientific data are not globally invalidated.
2. Validator compromise interval expands: descendants in new generations are found through lineage.
3. Late event has sequence gap: EVENT_GAP_UNKNOWN.
4. Same event ID arrives with different digest: conflict and quarantine.
5. Retired authority signs current ALLOW: reject as unauthorized.
6. Valid signature overlaps compromise interval: chronology/authority remains uncertain.
7. New claim depends on old dataset: taint propagates despite new revision timestamp.
8. New validator uses compromised specification: source/spec taint remains.
9. One label partition is corrected: only dependent descendants are recomputed if closure is complete.
10. Impact graph omits a partition: no narrow blast-radius claim.
11. Provider route revoked: science remains; future route dispatch blocked.
12. Old revision superseded: historical decisions retain pinned revision.
13. Erasure applies to replica and embedding index: deletion DAG reaches both; claim impact is assessed separately.
14. Backup restored after deletion: tombstones replay before activation or restore remains quarantined.
15. Retained digest remains linkable: treat as potentially personal.
16. Legal hold applies to one object: isolate that object; process unrelated copies normally.
17. EFA fence commits but source activation fails: barrier remains.
18. One partition unreachable: PARTIALLY_FENCED, never global success.
19. Erasure arrives after decision use: delete/restrict payload and separately review ongoing decision use.
20. Cached ALLOW survives: cannot authorize current action.
21. BRD references event but not exact barrier digest: reject.
22. New root signs old event without issuer-authority verification: no bridge admission.
23. Replay tombstone expired: status UNKNOWN absent independent proof.
24. Source retracts assertion but independent evidence remains: re-evaluate, do not mechanically erase all evidence.
25. Correction mislabeled as revocation: reject semantic mismatch.
26. Claim has affected and independent inputs: recompute contributions; do not discard independent inputs without analysis.

## 10. Owner decisions

Owners must determine accepted retired issuer classes, replay/tombstone horizon, mandatory checkpoint evidence, automatic HARD_BLOCK event types, impact assurance by use tier/data class, jurisdictional retention and erasure rules, lawful minimal tombstone fields, source correction policy, bridge policy ownership/re-approval and EFA outage escalation. No jurisdictional retention rule or replay duration is selected here.

## 11. Normative relationship

- Evidence Lineage/Migration Quarantine governs initial migration; this contract governs later events.
- Clean-Room Reconstitution governs trust generations; retired assertions remain evidence candidates only.
- Typed Authority Event Enforcement and Enforcement Completeness govern TED/ICP/EFA/ABR/BRD; this document adds cross-generation semantics, not replacement ordering.
- Evidence Lifecycle/OGM governs Claim/Revision/Run/Handle identity; revisions remain immutable.
- Snapshot Closure governs scientific compatibility; corrections may require a new SCC.
- Decision Risk Policy governs use-tier sufficiency.
- Privacy deletion is orthogonal to scientific falsity and authority revocation.
- Certificates are evidence records, not bearer permissions or dispatch permits.

## 12. References and limits

- GDPR Articles 5, 17 and 19 address storage limitation, erasure and communication to recipients subject to applicable exceptions and legal basis: https://eur-lex.europa.eu/eli/reg/2016/679/oj
- RFC 9162 Certificate Transparency v2 provides append-only Merkle audit structures and consistency proofs; it does not establish completeness of all event sources or current authorization: https://www.rfc-editor.org/rfc/rfc9162.html
- TUF version/expiration/snapshot metadata helps resist rollback, freeze and mix-and-match attacks; it does not replace issuer authority or impact closure: https://github.com/theupdateframework/specification/blob/master/tuf-spec.md

These references motivate component-level constraints only. They do not certify ADGI's future event bridge, privacy workflow or implementation.

---
**Freeze:** Research-only. No code, tests, CI, PR, merge or deployment.


Cross-generation event admission and typed impact are complemented by the [Cross-Authority Conflict Resolution and Evidence Reconciliation Contract v1](causal-transportability-cross-authority-conflict-resolution-and-evidence-reconciliation-v1.md). It defines partial-order event relations, authority-specific precedence after scope partitioning, immutable conflict ledger entries, source-independence checks, scientific reconciliation and erasure/legal-hold interlock. It does not replace the current-generation bridge, TED/ICP/EFA enforcement or jurisdiction-specific legal review.


## 16. Long-term validation of cross-generation evidence

The [Long-Term Proof Preservation, Cryptographic Agility and Erasure Contract v1](causal-transportability-long-term-proof-preservation-crypto-agility-and-erasure-v1.md) defines how historical signatures, timestamp/witness chains, schemas and archive envelopes are renewed and adjudicated across trust generations. Late compromise, correction, erasure and retention events remain typed; archive renewal does not suppress later events or resurrect retired authority.


## Related research update — vulnerability intelligence and revocation feeds

The new [Vulnerability Intelligence and Revocation Feed Independence](causal-transportability-vulnerability-intelligence-revocation-feed-independence-and-late-evidence-v1.md) contract specializes late-arriving advisory, corrected affected-version, exploit observation, TCB status and revocation evidence. Effective time, publication time, observation time and ingestion time remain distinct; HIRA never overwrites original appraisals.


## Related research update — evidence-chain incident recovery

See [Evidence Chain Incident Containment, Reconstruction and Historical Re-Appraisal](causal-transportability-evidence-chain-incident-containment-reconstruction-and-historical-reappraisal-v1.md). Recovery records are generation-bound. Retired generations may submit historical candidates but cannot issue current ALLOW, clear EFA barriers or self-declare incident resolution. Late evidence appends new impact/re-appraisal records and may reopen the incident.