# P0 Authority Ownership, Scope, and Revocation Decision Contract v1

**Status:** Research recommendation for owner review. No option in this document is a user-approved product/security decision. No production guarantee is claimed.
**Branch:** `chatgpt/causal-transportability-spec-20261219`
**Purpose:** Resolve the most dangerous remaining ambiguity across Epoch/Revocation, ASC/Dispatch, Unified State, and Epoch Snapshot Protocol: who owns policy meaning, who owns effective execution ordering, and how ancestor revocation reaches every descendant request without a split-brain authorization path.

## 1. Executive conclusion

The architecture must have **one policy authority per policy domain** and **one effective fence authority per execution consistency partition**, with deliberately different responsibilities:

- **Policy Authority (PA)** owns the authoritative policy meaning: grants, denies, purpose constraints, scope changes, policy digest, actor authorization and signed mutation intent.
- **Execution Fence Authority (EFA)** owns the single monotonic ordering of effective revocation barriers and dispatch commits for its partition. It does not invent policy meaning; it accepts only authenticated, authorized PA intents and applies them to the enforcement state.
- **Snapshot Coordinator (SC)** proves a read/snapshot relationship among authority versions. It does not write policy, decide grants, or authorize egress.
- **Epoch source authorities** own their own domain facts and versions (dependency, trust, decision policy, governance, etc.). EFA maintains a version-pinned enforcement projection/barrier for the subset that can block a dispatch, but that projection never becomes the source of truth for the underlying scientific or governance fact.
- **Controlled Egress** is the only component allowed to present a dispatch fence to the protected network route. It must not be bypassable by application workers.

This avoids both extremes:
1. one global service becoming the source of every policy/scientific fact; and
2. multiple services independently claiming the final right to decide whether the same request may leave the system.

**Normative rule:** only EFA's committed fence sequence decides the local order between an effective revocation barrier and a dispatch handoff for a given partition. PA remains the authority for whether the policy mutation was valid and what it means.

## 2. Authority ownership matrix

| Concern | Sole authoritative owner | May publish/provide | Must not claim |
|---|---|---|---|
| ACL/purpose/scope policy meaning | Policy Authority | Signed mutation intent, policy digest, scope and actor proof | That an external egress fence has committed |
| Scientific dependency validity | Evidence/Revision Registry | Dependency epoch event and immutable revision state | That ACL access is granted |
| SCC trust/revocation meaning | Trust/Revocation Registry | Signed trust/revocation event, trust epoch | That provider egress is blocked before EFA applies its barrier |
| Decision policy meaning | Decision Policy Registry | Immutable policy version and digest | That a decision record authorizes dispatch |
| Governance/approval rules | Governance/Approval Authority | Signed approval/quorum and policy event | That approval bypasses current execution fence |
| Snapshot consistency proof | Snapshot Coordinator | ASC and consistent-cut evidence | Policy ownership, grant/deny decision, or bearer permission |
| Effective dispatch ordering | Execution Fence Authority | Partition sequence, barrier receipts, one-use dispatch fence | Scientific truth, policy interpretation, provider receipt |
| Network handoff | Controlled Egress | Handoff evidence and provider adapter result | That local commit proves remote receipt |

A source authority's event is not effective at egress merely because it was committed in its own database. For each blocking change, the enforcement barrier must be committed by EFA before the system reports that the change blocks new dispatches in that partition.

## 3. No dual-writer and no circular dependency

### 3.1 Mutation direction

The only allowed direction for a blocking or consequential-use-affecting policy change is:

`Authorized actor → PA PREPARE (durable signed intent) → EFA barrier commit → PA ACTIVATE/finalize`

The PA validates the actor and delegation before preparing the directive. Preparation durably records the exact proposed policy digest, expected prior version, affected scope, idempotency key and signed Enforcement Directive; it does not yet activate the changed policy for consequential use. During the pending interval, relevant reads/evaluations must surface the pending directive or return UNKNOWN, never silently read the old state as current.

The EFA must verify:
- PA identity and signing key are trusted and not revoked;
- actor and delegation were authorized at preparation time;
- policy schema/version and directive mapping are supported;
- exact tenant, scope, purpose, action, mutation type and policy digest;
- expected prior policy version/epoch and idempotency key;
- monotonic source sequence, event digest and explicit enforcement effect.

The PA must not wait for EFA to decide whether the actor was allowed to change policy. EFA must not independently reinterpret policy language or scientific meaning. It validates the signed directive's authority and applies only its explicit enforcement effect. The source authority activates the change only after verifying the EFA receipt.

### 3.2 State transitions

`MUTATION_PREPARED → FENCE_PENDING → FENCE_EFFECTIVE → SOURCE_ACTIVATED`

- `MUTATION_PREPARED`: PA has validated the actor and durably stored the signed immutable intent; policy change is not yet activated for consequential use.
- `FENCE_PENDING`: EFA is validating/serializing the exact directive against dispatch.
- `FENCE_EFFECTIVE`: EFA has committed the barrier/effect and returned a signed receipt. Covered old permits are rejected.
- `SOURCE_ACTIVATED`: PA has verified the receipt and atomically activated its source policy/version with the receipt reference.

Failure rules:
- PA prepared, EFA unavailable: report `REVOCATION_PENDING` / `CHANGE_PENDING_ENFORCEMENT`; relevant current-use reads return UNKNOWN and no new ASC may omit the pending directive.
- EFA commits, PA activation fails: the barrier remains effective; reconcile source activation from the receipt. Never roll back the barrier.
- duplicate intent with same ID/digest: return the same receipt/state.
- same intent ID with different digest: quarantine as equivocation/security incident.
- source sequence gap: EFA pauses application for that authority stream and obtains a verified checkpoint/replay; it must not skip the gap.
- EFA cannot prove PA key/authority freshness: fail closed and quarantine the affected stream.

### 3.3 EFA must not become a second policy database

EFA stores only the minimal enforcement projection needed to decide whether a dispatch fence is current:
- authority ID and generation;
- source policy/dependency/trust/governance sequence and digest;
- canonical affected scope/barrier;
- effective EFA partition sequence;
- source event ID/digest and application status.

It does not store editable grants as an independent policy authoring surface. Every policy mutation originates at PA; EFA projection is append-only and rebuildable only from authenticated source events plus a trusted checkpoint.

### 3.4 ASC's role

ASC is built from authority-issued immutable snapshot tokens and a validated dependency cut. It may attest that a collection of versions was mutually compatible under the declared snapshot protocol. It does not:
- commit a revocation barrier;
- serialize a dispatch;
- make a stale permission current;
- replace the final EFA compare-and-commit;
- grant the coordinator authority to edit policy.

SC may be operated separately from EFA. If one implementation hosts both, the logical roles, keys, write APIs, audit streams and failure domains must remain separated.

## 4. Recommended partition topology

### 4.1 Safe baseline

**Recommended baseline:** one EFA serialization partition per `(tenant_id, authorization_consistency_domain_id)`, with every policy ancestor, applicable subject/group relation barrier, and controlled egress route that can affect that tenant/domain included in the partition's effective sequence.

- Different tenants may be assigned to different physical shards.
- Within one tenant/domain, all relevant ancestor revocations and dispatch commits share one logical sequence.
- Resource-level revocations may be narrower in effect, but initially still serialize through the same tenant/domain partition.
- Cross-tenant authorization inheritance is prohibited.
- A request spanning multiple tenants or independent consistency domains cannot claim atomic authorization/dispatch under this baseline.

This is intentionally a correctness-first baseline. It may create a hot partition for a very large tenant. Do not solve that performance concern by silently splitting the tenant into independent resource partitions.

### 4.2 Later scale-out

A tenant may be split into subpartitions only after a formally specified hierarchical barrier protocol exists:
- a tenant-root barrier is checked by every child partition at dispatch;
- child barrier commits are monotonic and tied to a root generation;
- tenant-wide revocation either advances a common root barrier that every child dispatch atomically observes, or waits until all child barriers are installed and acknowledged;
- the root barrier cannot be bypassed by stale child leaders or cached projections;
- recovery proves the root/child generation and sequence relationship.

If any child partition cannot prove it has observed the current root barrier, it must fail closed. An asynchronous fan-out alone is not a tenant-wide revocation guarantee.

### 4.3 Cross-partition requests

Default:
- Read-only research/evaluation may aggregate independently signed snapshots if the ASC proves required causal dependencies and explicitly marks independent components.
- Consequential dispatch spanning partitions is rejected/deferred unless a true multi-partition atomic fence or a coordinator protocol with a proved consistent cut and all-partition commit semantics is implemented.
- Do not use a saga and label it `ALL_OR_NOTHING`. A saga can compensate later side effects; it cannot erase an already completed external disclosure.

## 5. Scope algebra and deny semantics

Represent a request as a typed authorization tuple:

`(tenant, domain, resource/claim, subject, relation-path, purpose, data-class/view, action, target, route)`

The effective permission is the intersection of all applicable constraints, not a union of grants:

`ALLOW = all_required_constraints_pass AND no_applicable_deny AND all_required_authorities_current`

Rules:
1. **Deny-overrides:** any applicable explicit deny, suspension, legal hold, privacy restriction, kill switch or non-waivable governance stop defeats a grant.
2. **Ancestor restriction:** tenant/domain/resource/purpose ancestor restrictions flow to descendants.
3. **No upward or sibling inheritance:** child grants do not widen parent permission; sibling grants do not imply one another.
4. **No scope widening by composition:** combining two narrower grants cannot create a broader grant unless a policy explicitly defines that composition and its authority.
5. **Subject relation is separate:** group/role membership is a typed dependency path; missing or stale membership proof is UNKNOWN, not implicit membership.
6. **Purpose is mandatory:** read permission does not imply use for a new purpose, export, model disclosure, recommendation or execution.
7. **Re-parent/move:** resource moves are old-scope revoke plus new-scope grant; there is no transient union window.
8. **Unknown policy semantics:** deny consequential use. Never fall back to permissive string-prefix matching or default tenant inheritance.

### 5.1 Partial revocation

A narrow revocation changes only the relevant scope barrier, but the complete request must still compare all applicable ancestor barriers. A tenant-wide revoke advances the tenant-root barrier and therefore blocks every descendant dispatch even if child projections have not yet received fan-out events.

For a batch or a request touching multiple resources, the required barrier set is derived from every item; caller-supplied omission is invalid.

## 6. Revocation response contract

Do not return one ambiguous `revoked=true`. The API returns one of:
- `POLICY_MUTATION_COMMITTED`: source policy accepted; effective egress barrier may still be pending.
- `REVOCATION_PENDING`: EFA has not committed all required barriers.
- `REVOCATION_FENCE_COMMITTED`: all barriers required by the declared scope have committed; old permits are blocked for future local dispatch commits.
- `REVOCATION_DRAINED`: additionally, all in-scope pre-fence local handoff critical sections have exited, if the implementation supports reliable drain accounting.
- `PROVIDER_CANCELLATION_CONFIRMED`: provider-specific cancellation receipt is verified.
- `REVOCATION_UNAVAILABLE`: current effective status cannot be established.

A successful fence receipt does not prove that previously handed-off bytes were not received, that an external provider deleted them, or that a model can forget already consumed content.

## 7. Batch and multi-item execution defaults

Batch is a transport envelope, not an authorization scope.

### 7.1 ALL_OR_NOTHING

Allowed only when:
- all items belong to the same tenant/domain EFA partition;
- the complete item set and payload digests are sealed before authorization;
- all item scopes, revisions, policies, approvals, epochs and dispatch nonces are fixed in the batch manifest;
- the EFA can atomically compare all required barriers and reserve/consume the batch dispatch nonce under one transaction;
- the egress route can preserve the batch's declared semantics.

If any item fails before the atomic fence commit, no item is dispatched. If external handoff later partially succeeds, the system must report partial external outcome; local atomic commit cannot make a multi-request provider API atomic.

### 7.2 INDEPENDENT_ITEMS

Each item gets an independent decision, approval, admission and dispatch fence. Partial success is expected and reported per item. A revocation affects only items whose scopes intersect the revoked scope, but no item may bypass its own current barrier check.

### 7.3 Cross-partition batch

No `ALL_OR_NOTHING` claim without real multi-partition atomic commit. Default is reject/defer or explicitly choose `INDEPENDENT_ITEMS` with item-level outcomes. Never silently downgrade.

## 8. Break-glass boundary

Break-glass is not a second authority hierarchy.

It may relax only named operational restrictions that the owning policy explicitly marks relaxable (for example, an approval workflow delay during a declared incident). It must never bypass:
- tenant isolation or cross-tenant boundaries;
- invalid signatures, manifest integrity or missing hard dependencies;
- unknown/revoked trust root where current trust is required;
- undefined/mismatched estimand or unsupported scientific claim;
- binding legal, privacy, safety or contractual prohibition;
- current EFA revocation barrier, dispatch nonce replay protection or kill switch;
- inability to establish which payload/recipient/route is being authorized.

Required controls:
- incident ID and emergency class;
- requester distinct from approvers;
- threshold approval by independent roles;
- exact scope, purpose, action, payload digest and recipient;
- short expiry and strict use count;
- named monitoring and post-incident reviewer;
- immutable audit event and notification;
- no silent extension or retroactive approval.

If EFA quorum is unavailable, break-glass must not create a local bypass around the fence. The emergency alternative is a separately designed, independently controlled channel with its own explicit risk and governance contract—not an undocumented direct provider credential.

## 9. Clock, epoch, and disaster-recovery rules

- Authority sequence/generation, not wall-clock time, orders policy and dispatch events within a partition.
- Trusted wall clock is used for not-before/expiry only. The clock source, maximum uncertainty and rollback detection must be specified per deployment.
- If the clock uncertainty interval overlaps an expiry boundary, consequential use fails closed.
- Leases do not fence a paused stale worker. The protected EFA/egress resource must validate a monotonically increasing fencing term at the actual dispatch operation.
- Authority restore must not reduce generation, sequence or effective barrier. Recovery requires a monotonic checkpoint outside the rollback domain or a separately protected quorum/transparency anchor.
- If the anchor is unavailable or conflicts with restored state, the partition remains unavailable for consequential dispatch until reconciled.
- A compromised PA key, EFA quorum or checkpoint root triggers explicit partition quarantine and key/authority rotation; no automatic recovery from the same untrusted snapshot.

## 10. Provider contract minimum

Every provider route must have a versioned `ProviderContractV1` describing:

| Field | Required declaration |
|---|---|
| Route identity | provider, account/tenant boundary, endpoint class and credential owner |
| Idempotency | supported/unsupported, key scope, retention duration, payload mismatch behavior |
| Request identity | stable client request ID and provider request ID mapping |
| Payload binding | canonical payload digest and immutable request envelope |
| Status lookup | authoritative lookup support, consistency/freshness and query retention |
| Receipt | exact evidence that means transport write, provider acceptance or completion |
| Cancellation | whether supported, cutoff semantics and verifiable cancellation receipt |
| Deletion/retention | whether provider can delete received data and how deletion is evidenced |
| Timeout ambiguity | which failures may mean request was received |
| Retry policy | allowed retry classes and proof required before repeating a side effect |

Rules:
- Idempotency key is stable across retries of the same logical operation and bound to the exact payload digest; changed payload requires a new logical request.
- Provider idempotency retention must exceed the maximum retry/reconciliation horizon. If not, retries after that horizon are forbidden without fresh approval.
- A status lookup returning NOT_FOUND is safe evidence only if the provider documents a consistency guarantee strong enough to rule out delayed visibility.
- If provider status is unavailable and handoff may have occurred, preserve `SEND_UNKNOWN`; do not blind retry.
- Exactly-once external side effects may be claimed only when the provider contract documents durable idempotency semantics covering the complete retry horizon.
- Provider cancellation/deletion must be recorded as a separate verified external receipt, never inferred from local cancellation.

## 11. Proposed P0 defaults and explicit owner decisions

| Topic | Recommended default | Why | Required owner approval |
|---|---|---|---|
| Policy writer | One PA per policy domain | Prevent competing policy truth | Security/product owner |
| Effective dispatch writer | One EFA logical sequence per tenant/domain partition | One revoke-vs-dispatch order | Security/platform owner |
| ASC | Snapshot proof only; no policy or egress authority | Avoid capability confusion | Architecture/security owner |
| Baseline partition | Tenant + authorization consistency domain | Ancestor revoke is visible to every descendant dispatch | Platform owner |
| In-partition ordering | One monotonic sequence for barrier commits and dispatch fences | Explicit linearization | Distributed-systems owner |
| Tenant-wide revoke | Root barrier checked synchronously by every descendant dispatch | Fan-out cannot be safety boundary | Security owner |
| Cross-partition consequential action | Reject/defer until true atomic protocol exists | Avoid partial authorization | Product/security owner |
| Scope combination | Intersection + deny-overrides | No accidental privilege widening | Policy owner |
| Batch default | INDEPENDENT_ITEMS; ALL_OR_NOTHING only in one atomic partition | Honest partial outcomes | Product/platform owner |
| Break-glass | Narrow operational exceptions only; no fence bypass | Preserve hard stops | Governance/security owner |
| Clock uncertainty | Fail closed if uncertainty overlaps expiry | Avoid expiry race | SRE/security owner |
| Provider ambiguity | SEND_UNKNOWN; provider-specific reconciliation | Prevent duplicate disclosure | Provider integration owner |
| Recovery anchor | External monotonic checkpoint; no rollback acceptance | Prevent resurrection of old grants | Platform/security owner |

These defaults are engineering recommendations, not approvals. Until each owner is named and accepts the corresponding risk/availability trade-off, implementation readiness remains `NOT READY`.

## 12. Acceptance contract (future implementation; not executed)

1. PA cannot directly send to a provider or mint an EFA dispatch permit.
2. EFA rejects unsigned, wrong-scope, stale-generation, duplicate-with-different-digest and unauthorized policy intents.
3. A PA mutation committed while EFA is unavailable returns PENDING and does not claim effective egress revocation.
4. EFA commits a barrier but PA finalization fails; all descendant dispatches remain denied and reconciliation finalizes PA without rolling back the barrier.
5. A tenant-root revoke races a child-resource dispatch; the EFA sequence determines one outcome and no child cache/fan-out lag bypasses the root barrier.
6. A child revoke does not disable unrelated siblings unless policy declares a broader ancestor scope.
7. A stale group-membership proof, missing purpose edge or unknown scope parent cannot produce ALLOW.
8. A child grant cannot override an ancestor deny; a sibling grant cannot authorize the target.
9. A resource move cannot create a temporary old+new scope union.
10. A cross-partition consequential request is rejected without a verified multi-partition fence.
11. ALL_OR_NOTHING batch with one invalid item commits no item; external partial provider outcome is still represented honestly.
12. Break-glass cannot override tenant isolation, trust/integrity failure, scientific hard stop, legal/privacy prohibition, EFA barrier or kill switch.
13. A paused stale worker cannot dispatch after a newer fencing term is committed.
14. Clock uncertainty overlapping expiry denies dispatch.
15. Restoring a backup with a lower epoch/sequence is quarantined pending external checkpoint reconciliation.
16. Provider timeout after possible handoff becomes SEND_UNKNOWN; retries require provider idempotency or explicit duplicate-disclosure approval.
17. Provider NOT_FOUND with eventual consistency is not treated as proof of non-receipt.
18. Provider cancellation/deletion is only reported after a verifiable provider receipt.
19. Duplicate outbox event with identical ID/digest is idempotent; same ID/different digest is quarantined.
20. A sequence gap blocks applying later policy changes until checkpoint/replay closes the gap.

## 13. Normative relationship to existing documents

This document resolves the following ambiguity:
- Epoch/Revocation v1 §4.1's single-authority transaction recipe applies only when policy mutation, effective epoch, and outbox share one authority transaction domain.
- For multi-authority deployments, the typed PREPARE → EFA FENCE COMMIT → SOURCE ACTIVATE protocol in `causal-transportability-typed-authority-event-enforcement-v1.md` is normative for all blocking source events, including ACL/purpose, dependency, SCC trust/revocation, DecisionPolicy and governance changes. The Epoch Snapshot Protocol §5.2 describes the same ordering for revocation.
- ASC/Dispatch Runtime Boundary defines the coordinator topology and controlled egress; this document assigns distinct policy, fence, snapshot and egress ownership.
- The Typed Authority Event Enforcement contract defines source-event impact classes and the mandatory read barrier; this document defines PA/EFA ownership and scope defaults.
- Unified State/Transaction remains the cross-object/request lifecycle authority. Its epoch/snapshot language must be interpreted using this ownership split.
- Scientific evidence, SCC epistemic validity and DecisionPolicy semantics remain owned by their existing specifications; EFA cannot override them.

If two documents conflict, the more specific rule in this document governs authority ownership and revocation enforcement; scientific and governance hard stops remain non-waivable.

## 14. Research references and evidence boundary

- Zanzibar's published design explains causal ordering between ACL changes and content changes and uses consistency tokens to require checks at least as fresh as a causally prior update. This supports causal freshness tokens; it does not imply ADGI's independent authorities share Zanzibar's Spanner-backed consistency domain. https://research.google/pubs/zanzibar-googles-consistent-global-authorization-system/ https://www.usenix.org/conference/atc19/presentation/pang
- Spanner's serializable/external consistency is a database-domain guarantee, not a cross-provider distributed transaction. https://docs.cloud.google.com/spanner/docs/transactions https://docs.cloud.google.com/spanner/docs/true-time-external-consistency
- TUF's role-scoped threshold signatures, monotonic versions and expiry checks inform key/metadata rollback protection, not policy semantics or scientific validity. https://theupdateframework.github.io/specification/latest/
- Transactional outbox is a local atomicity pattern followed by asynchronous delivery; it does not replace the EFA synchronous enforcement barrier. https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html

These sources support the named infrastructure design patterns only. They do not certify this proposal, prove ADGI implementation, or validate causal transportability.

---

## 16. Enforcement completeness and recovery dependency

P0 authority ownership, scope algebra and source mutation ordering are complemented by [Enforcement Directive Completeness, Recovery and Blast-Radius Contract v1](causal-transportability-enforcement-completeness-recovery-blast-radius-v1.md), which defines bounded signer capabilities, impact completeness proof, source-to-EFA AppliedBarrierRecord mapping, partial multi-partition fencing, freshness, and barrier resolution. EFA remains an enforcement projection and cannot become the scientific, trust or policy source of truth.

**Freeze:** Research-only P0 decision contract. No code, tests, CI, merge, or deployment changes.


## 17. Cross-authority conflict and scope-partitioned precedence

The [Cross-Authority Conflict Resolution and Evidence Reconciliation Contract v1](causal-transportability-cross-authority-conflict-resolution-and-evidence-reconciliation-v1.md) complements this P0 authority/scope contract. It requires authority-specific precedence only after canonical scope partitioning, prohibits global timestamp/last-write-wins resolution, and records unresolved per-partition conflicts in an immutable Conflict Ledger. It does not create a second Policy Authority, alter deny semantics inside a single authorization scope, or allow the ledger/reviewer to clear EFA barriers directly.
