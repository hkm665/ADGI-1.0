# Typed Authority Events and Enforcement Barrier Protocol v1

**Status:** Research-only normative proposal for owner review. Not implemented or security-certified.
**Branch:** `chatgpt/causal-transportability-spec-20261219`
**Purpose:** Define how changes in scientific dependency, SCC trust, decision policy, governance and ACL authorities affect queued and future consequential requests without allowing EFA to reinterpret source facts or leaving an unsafe propagation gap.

## 1. The unresolved gap

The P0 authority contract correctly separates policy/source authorities from the Execution Fence Authority (EFA), but the phrase "source authority event is not effective at egress until EFA applies its barrier" leaves a dangerous ambiguity:

- If a source authority first commits a hard invalidation and only then asynchronously notifies EFA, an already queued request may pass Dispatch during the propagation gap.
- If EFA is unavailable, the source may report its own state as invalid while old dispatch permits remain accepted by a stale EFA projection.
- Conversely, if EFA independently infers the meaning of source events, it becomes a second scientific or policy authority.

The protocol must therefore separate **prepare**, **fence**, and **source activation**, and make the event's enforcement semantics explicit before either side commits.

## 2. Normative ownership split

- The source authority owns the meaning and validity of its domain fact: Evidence/Revision Registry owns dependency status; Trust Registry owns attestation/key/validator trust status; Decision Policy Registry owns policy versions; Governance Authority owns approval rules; Policy Authority owns ACL/purpose semantics.
- The source authority emits a typed, signed **Enforcement Directive** as part of a durable prepared mutation. It specifies the exact objects, scope, impact class, temporal semantics and required enforcement effect. It does not merely emit a generic "changed" event.
- EFA validates issuer authority, signature, schema, sequence, scope binding and directive integrity. EFA applies the directive's explicit barrier effect to its enforcement projection. It does not decide whether a causal assumption is scientifically true or whether a policy is normatively appropriate.
- Snapshot Coordinator proves version/cut relationships only. It cannot activate a directive or grant permission.
- Controlled Egress enforces the latest EFA barrier at the actual protected handoff.

EFA's projection is a derived enforcement index, never a source of truth for science, trust, policy meaning or approval.

## 3. Typed Enforcement Directive (TED)

Every change that may affect a consequential request carries an immutable directive:

| Field | Meaning |
|---|---|
| directive_id | Globally unique idempotency identity |
| issuer_authority_id + generation | Exact source authority and trust generation |
| issuer_sequence + prior_sequence | Monotonic source order; gaps are detectable |
| event_type + schema_version | Typed source event |
| subject_set_digest | Exact claims, revisions, SCCs, policies, approvals, keys, validators or scopes affected |
| scope_selector | Tenant/domain/claim/revision/use-class/action/resource/subject constraints |
| source_object_digest | Immutable source mutation/attestation digest |
| enforcement_effect | One of the typed effects in §4 |
| temporal_semantics | PROSPECTIVE / RETROACTIVE_FROM / COMPROMISE_INTERVAL / DISCOVERED_AT_ONLY |
| effective_interval | Explicit bounded interval where applicable; never inferred from ingestion time |
| required_action | Block, re-evaluate, narrow scope, historical-only, or diagnostic-only |
| reason_code + evidence_ref | Typed reason and immutable evidence pointer |
| policy_mapping_version | Version of the approved source-event-to-effect mapping |
| issuer_signature | Signature over the canonical directive payload |

Unknown event types, unsupported schema major versions, ambiguous selectors, missing temporal semantics for retroactive events, or missing policy mapping are not downgraded to harmless notifications. They become QUARANTINED/UNKNOWN and block consequential use for the affected unresolved scope.

## 4. Enforcement effect algebra

Effects are not interchangeable. The source authority must select an allowed effect according to an owner-approved mapping; EFA only applies it.

| Effect | Meaning | Existing queued request | New evaluation/use |
|---|---|---|---|
| HARD_BLOCK | Exact object/scope cannot be used for consequential execution | Cancel/quarantine before Dispatch; Dispatch rejects | Reject use of affected object/scope |
| REEVALUATE_REQUIRED | Existing result may be stale; evidence/policy must be recomputed | Hold before Dispatch | Recompute against new versions |
| SCOPE_NARROW | Only a smaller explicitly named scope remains usable | Rebind and reapprove exact scope or cancel | Enforce narrowed scope |
| HISTORICAL_ONLY | Object remains valid as historical record but cannot support current action | Cancel current-use request | Historical audit only |
| REVIEW_REQUIRED | Authorized human/scientific/governance review is required | Hold; no consequential Dispatch | Review before current use |
| DIAGNOSTIC_ONLY | Change does not affect a bound hard dependency or action authorization | Preserve only if directive proves non-impact | May be shown with explicit diagnostic label |

No directive may silently widen scope. No event may turn a failed/unknown hard predicate into PASS. EFA cannot convert REVIEW_REQUIRED into ALLOW. A hard block is monotonic for the exact affected binding until a new authorized source directive explicitly supersedes it; a later unrelated event cannot clear it.

## 5. Source event to enforcement mapping

The following are proposed default mappings, subject to explicit source-owner approval:

### 5.1 Evidence / Revision Registry

| Source event | Default effect | Notes |
|---|---|---|
| HARD dependency content changed or withdrawn | HARD_BLOCK old revision for current consequential use; new revision/re-identification required | Historical evidence remains retained |
| Conditional dependency changed | REEVALUATE_REQUIRED | Recompute only the affected dependency closure |
| Diagnostic-only dependency changed | DIAGNOSTIC_ONLY | Only if dependency graph proves no hard/conditional path to the claim |
| Revision superseded | HISTORICAL_ONLY for current-use by default | Supersession does not mean prior evidence was false; explicit concurrent-use policy may define a narrower exception |
| Claim/revision invalidated | HARD_BLOCK | Requires reason, affected scope and temporal semantics |
| Claim/revision suspended | REVIEW_REQUIRED or HARD_BLOCK per predeclared suspension policy | No ad hoc downgrade |

### 5.2 SCC Trust / Revocation Registry

| Source event | Default effect | Notes |
|---|---|---|
| Signing key compromised | HARD_BLOCK affected attestations within declared compromise interval; scope by key, issuer, role and attestation time | Do not revoke unrelated roles or keys |
| Attestor authority withdrawn prospectively | HARD_BLOCK new/current uses covered by withdrawal effective time | Historical signatures may remain authentic but no longer authorized for current use |
| Validator defect | REEVALUATE_REQUIRED or HARD_BLOCK for affected validator build/config/input classes | Must identify affected population; unknown impact set means quarantine |
| Trust root revoked | HARD_BLOCK dependent attestations/claims until re-rooted and reverified | Trust status unavailable is not CLEAR |
| Scientific assumption rejected | REVIEW_REQUIRED / HARD_BLOCK according to assumption criticality | This is epistemic invalidation, not a cryptographic key revocation |
| Certificate superseded | HISTORICAL_ONLY for current-use only if replacement policy says exclusive; otherwise retain explicit competing/alternative relation | Superseded does not mean false |

### 5.3 Decision Policy Registry

| Source event | Default effect | Notes |
|---|---|---|
| Policy version superseded | REEVALUATE_REQUIRED for not-yet-dispatched requests | Old decision remains historical; it cannot be silently upgraded |
| Policy revoked for scope/use class | HARD_BLOCK old policy-bound requests | New policy required |
| Loss/threshold/ambiguity-set definition corrected | REEVALUATE_REQUIRED; approval invalidated | Recompute risks and approvals |
| Policy merely annotated | DIAGNOSTIC_ONLY | Only if executable semantics/digest unchanged |

### 5.4 Governance / Approval Authority

| Source event | Default effect | Notes |
|---|---|---|
| Reviewer/approver role revoked | HARD_BLOCK approvals whose required quorum depends on that role, according to temporal/compromise scope | Re-evaluate quorum and independence |
| Approval policy changed | REEVALUATE_REQUIRED for pending requests | Do not rewrite completed historical approval |
| One-time approval withdrawn before Dispatch | HARD_BLOCK that exact request/nonce | Already handed-off external effects are not recalled |
| Approval expired | HARD_BLOCK pending request | Expiry uses trusted clock uncertainty rules |

### 5.5 Policy / Purpose Authority

ACL, purpose, subject relation, resource scope and tenant-root changes use the P0 Authority Scope Contract. Any affected request must carry the exact applicable ancestor barrier set. Unknown group membership, purpose mapping or scope ancestry is a hard deny for consequential use.

## 6. The three-phase mutation protocol

For every directive that can block, narrow or require reevaluation of consequential use, use this order:

### Phase 1 — PREPARE at source authority

1. Validate actor/issuer authority, source preconditions and exact affected object set.
2. Persist an immutable `MUTATION_PREPARED` record and signed TED with idempotency key, expected prior sequence and payload digest.
3. The source mutation is **not yet activated** for consequential-use semantics; API reports `CHANGE_PENDING_ENFORCEMENT`.
4. The source authority must prevent a new ASC/Evaluation/Admission from treating the prepared mutation as absent. It does so by exposing the pending directive in its authoritative read barrier; any read that cannot establish whether a relevant directive is pending returns UNKNOWN.
5. The source authority durably retains the prepared directive until EFA receipt or explicit governed abort.

### Phase 2 — COMMIT at EFA

1. EFA validates signature, issuer generation, event schema, sequence continuity, source digest, policy mapping version, exact scope and effect.
2. EFA serializes the directive against Dispatch commits in the same consistency partition.
3. EFA appends the directive and advances its monotonic partition sequence atomically.
4. It returns a signed `FENCE_RECEIPT` binding directive ID/digest, affected scope, applied effect, partition generation/sequence and commit result.
5. If EFA cannot commit, the directive remains pending; no success response is permitted.

### Phase 3 — ACTIVATE at source authority

1. Source authority verifies the EFA receipt and exact directive digest.
2. Source authority activates the source mutation and advances its own domain epoch/sequence in its authoritative transaction, recording the fence receipt.
3. It returns `CHANGE_EFFECTIVE_FOR_CONSEQUENTIAL_USE` only after activation.
4. If source activation fails after EFA commit, EFA's barrier remains in force. Reconciliation completes source activation; no rollback of the EFA barrier is allowed.
5. If a prepared directive is explicitly aborted before EFA commit, the abort is signed, sequenced and auditable. A committed EFA barrier cannot be silently aborted; clearing it requires a new compensating directive with a higher sequence and explicit owner authorization.

This order deliberately prefers temporary overblocking over a window in which a source fact has changed but stale queued requests can still dispatch.

## 7. Evaluation and dispatch read barriers

Every consequential evaluation and Dispatch Gate must establish:
- no unresolved PREPARED directive applies to the exact request scope;
- all required source authority sequences are at least the request's minimum causal tokens;
- EFA has applied every required blocking directive through the source sequence referenced by the request;
- no later applicable EFA barrier invalidates the request binding;
- the request's Claim/Revision/SCC/DecisionPolicy/Approval/payload/route digests remain exact;
- current trust, authorization, purpose and kill-switch state are available and fresh.

If a source authority cannot prove there is no relevant pending directive, it returns UNKNOWN. A cached projection or asynchronously delivered event cannot satisfy this read barrier.

A directive's impact selector must be evaluated against the immutable request binding, not a mutable display name or broad string prefix. If the affected population cannot be determined, use a conservative quarantine scope and require manual reconciliation.

## 8. Supersession, invalidation and revocation are distinct

- **Supersession:** a newer object is preferred or replaces current use; it does not assert that the old object was false.
- **Invalidation:** evidence/assumption/validator analysis shows a prior claim or artifact cannot support the stated use.
- **Revocation:** an authorized issuer withdraws authority or trust within a defined scope/time.
- **Suspension:** temporary hold pending review or incident response.
- **Scope narrowing:** only a strict subset remains eligible.
- **Policy supersession:** future/pending decisions must use a newer policy; completed historical decisions remain historical records.

Each event has a distinct event type, reason, authority, temporal semantics and effect. They cannot be collapsed into a generic `REVOKED` status.

A new revision does not automatically invalidate its predecessor. A key compromise does not automatically invalidate attestations outside the compromise interval. A validator bug does not automatically revoke every certificate from the organization. A scientific assumption rejection is not a signature failure.

## 9. Request impact and approval binding

Each request records a dependency index from every bound object to request ID and lifecycle state. A new directive computes impact by exact typed identifiers and dependency edges.

- Before `ADMISSION_COMMITTED`: invalidate evaluation and restart from the affected gate.
- After `ADMISSION_COMMITTED` but before `DISPATCH_COMMITTED`: hold/cancel/quarantine; no worker may dispatch from old admission.
- After `DISPATCH_COMMITTED` but before confirmed handoff: controlled egress applies the already-defined fencing/handoff semantics; no false recall guarantee.
- After handoff/Provider receipt: preserve the historical disclosure boundary; attempt provider cancellation/deletion only under explicit ProviderContract and record its receipt.
- Human approval binds exact Claim/Revision/SCC/DecisionPolicy/target scope/action/parameters/payload digest/risk report/request nonce and expiry. Any directive that changes one of these bindings invalidates approval; a reviewer cannot approve a different object by reusing the old signature.

## 10. Ordering, replay and recovery

- Source sequence is strictly monotonic per authority generation and stream; EFA stores last applied sequence and digest.
- Duplicate event ID + same digest is idempotent and returns the same receipt.
- Duplicate event ID + different digest is equivocation and quarantines the stream/partition.
- Sequence gap blocks application of later events until a verified checkpoint/replay closes it.
- Reordered events are buffered; EFA may apply only when the required predecessor sequence and causal dependencies are present.
- EFA receipt is durable and queryable; source retries use the same directive ID/digest.
- Source activation must be idempotent against the exact EFA receipt.
- Restore/recovery requires external monotonic checkpoint and authority-generation verification; no sequence rollback.
- Outbox delivery is for notification/reconciliation, not the safety boundary. Read barriers and EFA serialization must protect against delayed delivery.

## 11. Proposed acceptance scenarios (future; not executed)

1. A hard dependency is prepared while an old request waits in queue; the request cannot pass Dispatch until the directive is resolved.
2. EFA quorum is unavailable after source prepare; source reports pending and old current-use reads return UNKNOWN for affected scope.
3. EFA commits a hard block but source activation crashes; old requests remain blocked and source reconciliation completes idempotently.
4. A duplicate directive with same digest returns same receipt; same ID/different digest quarantines.
5. A sequence gap prevents a later trust revocation from being applied out of order.
6. A validator defect affects only one build/config/input class; unrelated attestations remain usable.
7. A key compromise interval invalidates only attestations within the declared affected interval/scope.
8. Attestor authority is withdrawn prospectively; historical authenticity is preserved but new current-use authority is denied.
9. Scientific assumption rejection triggers epistemic review/block, not a fake cryptographic revocation.
10. A revision is superseded but not invalidated; historical audit remains and any current-use exception is explicit.
11. Decision policy is superseded while a request awaits Dispatch; risk is recomputed and old approval cannot be reused.
12. A reviewer role is revoked; affected quorum is recalculated according to temporal semantics.
13. A tenant-root barrier races a child request; EFA's partition order decides the result.
14. A directive's impact set is unknown; affected scope is quarantined rather than under-blocked.
15. A request changes payload after approval; digest mismatch blocks.
16. A directive is delayed in the event bus after EFA commit; Dispatch still observes the barrier.
17. EFA restore attempts to roll back applied sequence; external checkpoint prevents it.
18. Provider handoff occurred before a later directive; system records non-recallable boundary and does not claim remote deletion.
19. An unsupported event schema arrives; it is quarantined and cannot be treated as diagnostic.
20. A pending mutation is aborted before EFA commit; signed abort is auditable and no effective barrier is claimed.

## 12. Owner decisions still required

The following are proposed defaults, not approved decisions:
- whether every blocking source mutation uses PREPARE → EFA COMMIT → SOURCE ACTIVATE;
- exact event-to-effect mapping and which effects are mandatory vs owner-configurable;
- source-specific retroactive/compromise interval policy;
- conservative quarantine scope when impact cannot be determined;
- whether superseded revisions may be used concurrently under any U-class;
- retention of directives, EFA receipts and request impact indexes;
- maximum pending-enforcement duration and operator escalation;
- exact consistency partition topology and availability/SLO trade-offs.

Until named owners approve these decisions and implementation proves the read barriers, the overall readiness remains NOT READY.

## 13. Research references and evidence boundary

- in-toto separates Predicate (typed assertion content), Statement (subject binding), Envelope (authentication/serialization) and Bundle (grouping). This is a useful format boundary for typed signed directives, but in-toto does not define ADGI's authority semantics, revocation ordering or scientific validity. https://github.com/in-toto/attestation/blob/main/spec/README.md
- The in-toto validation model verifies signatures and subject digest binding before handing authenticated predicate data to a policy engine. This supports keeping cryptographic verification distinct from policy interpretation. https://github.com/in-toto/attestation/blob/main/docs/validation.md
- Zanzibar's causal consistency tokens and Spanner's transaction semantics remain relevant to the underlying snapshot and serialization boundaries, but neither makes unrelated authority stores and external Providers one atomic domain.

These references support typed attestation and separation of authentication from policy interpretation. They do not prove this protocol is implemented or sufficient for all threat models.

---

## 16. Completeness, release and recovery dependency

This contract defines the TED's completeness and boundedness requirements, AppliedBarrierRecord, source-to-EFA sequence mapping, freshness/replay controls, non-generic barrier resolution, and multi-partition PARTIALLY_FENCED semantics. See [Enforcement Directive Completeness, Recovery and Blast-Radius Contract v1](causal-transportability-enforcement-completeness-recovery-blast-radius-v1.md). A TED is not complete merely because it is signed; it must carry the required ICP assurance level. A block is not cleared by a later ALLOW; it requires a BRD referencing the exact barrier. Multi-partition effectiveness requires complete partition coverage or a protective parent barrier.

**Freeze:** Research-only protocol proposal. No code, tests, CI, merge or deployment changes.

## 17. Cross-generation late-event semantics

TED ordering remains the enforcement mechanism for consequential late events, but it does not define the semantic bridge from retired generations. See [Cross-Generation Revocation, Late Evidence and Lineage Continuity Contract v1](causal-transportability-cross-generation-revocation-late-evidence-lineage-v1.md) for event-family separation, historical issuer verification, generation bridge manifests, late-arrival/replay/equivocation handling, typed descendant impact, privacy deletion separation and current-generation reauthorization. A retired issuer cannot directly emit current ALLOW or clear a current barrier. Current PA must translate and authorize the event; ICP and EFA ordering remain mandatory.


## Related research update — evidence custody versus authority enforcement

The [End-to-End Evidence Custody, Receipts, Cross-System Consistency and Audit](causal-transportability-end-to-end-evidence-custody-receipts-cross-system-consistency-and-audit-v1.md) specification explicitly separates evidence movement receipts (ETM/ESR/EHR/ECCP) from typed authority events, ICP completeness proofs, EFA barrier receipts and source activation. A complete custody chain cannot grant permission, authorize dispatch or clear an enforcement barrier; an EFA receipt cannot prove the underlying source evidence was complete.

## Related research update — post-recovery continuous assurance

See [Post-Recovery Continuous Assurance, Drift Detection and Re-Quarantine](causal-transportability-post-recovery-continuous-assurance-drift-detection-and-requarantine-v1.md). RAC is only a scoped activation-time decision; ongoing eligibility requires AP-bound PRAP/CAO/AER, drift classification, freshness/freeze detection, fleet adoption and monitor independence. Re-quarantine must use typed authority and EFA ordering; monitoring alerts and SLOs are not enforcement proofs.


## Related research update — incident orchestration and partial enforcement

See [Continuous Assurance Incident Response, Orchestration and Degraded-Mode Control Contract v1](causal-transportability-continuous-assurance-incident-response-orchestration-and-degraded-mode-control-v1.md). Response orchestration must preserve the source PREPARE → EFA FENCE COMMIT → source ACTIVATE ordering. It adds per-partition FENCE_COMMITTED/PENDING/UNKNOWN/FAILED/UNREACHABLE outcomes, aggregate PARTIALLY_FENCED and SCOPE_INCOMPLETE states, stable idempotency domains, timeout reconciliation and explicit cross-partition atomicity unavailability. Alert, ticket, operator ACK, audit finding or queue ACK is not a barrier receipt; a fence receipt does not prove source evidence truth. Partial EFA availability must not be reported as global containment.
