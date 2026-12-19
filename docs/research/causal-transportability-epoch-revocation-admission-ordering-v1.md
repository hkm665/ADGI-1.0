# Causal Transportability Epoch, Revocation, and Admission Ordering v1

Status: research-only normative proposal. This document refines the cross-layer state interlock audit. It does not claim that distributed epochs, policy enforcement, break-glass, or provider dispatch fencing are implemented.

## 1. Executive decision

The system must not use one global version counter, wall-clock timestamp, cache TTL, or asynchronous event stream as a substitute for authorization ordering.

Use a **typed epoch vector** whose components have distinct authoritative owners and scopes. Consequential actions must be admitted only by a strongly consistent authority that atomically compares the complete required epoch vector and consumes a one-time request nonce. A revocation event must synchronously advance the relevant authoritative epoch before it is reported as effective for new admissions. Asynchronous fan-out is for propagation, cache eviction, and impact analysis; it is not the security boundary.

There is one unavoidable external boundary: a local database transaction cannot atomically commit with an unrelated model provider's receipt of an HTTP request. The system can strictly order authorization against its own irreversible egress handoff, but after that handoff it must record possible disclosure and must not promise remote recall unless the provider supplies a verifiable cancellation protocol.

## 2. Typed epoch authorities

Do not define a universal `epoch` owned by a generic event bus. Each epoch namespace has one authoritative writer and a documented transaction boundary.

| Epoch namespace | Authority / source of truth | Scope key | Increment trigger | Admission consequence |
|---|---|---|---|---|
| `ACL_EPOCH` | Authorization Policy Authority (APA) | tenant + domain + resource/scope node + subject/relation policy | grant/revoke, role/group membership change, policy change | re-evaluate subject, purpose, action and inherited scopes |
| `PURPOSE_EPOCH` | Data-use Governance Authority | tenant + domain + purpose + data class | purpose permission, retention/use restriction, sensitivity policy change | block if requested purpose is no longer permitted |
| `DEPENDENCY_EPOCH` | Evidence/Revision Registry | claim + revision or dependency-root identity | hard invalidation, dependency replacement, supersession, manifest correction | block decisions using stale evidence dependencies |
| `TRUST_EPOCH` | Trust Registry / Revocation Authority | trust root, issuer, key, attestor, validator identity | key/issuer/validator revocation, trust-root rotation, authority withdrawal | verify exact attestation and current revocation status |
| `DECISION_POLICY_EPOCH` | Decision Policy Registry | tenant + domain + policy identity + use class | policy version supersession, loss/risk limit change, eligibility change | re-evaluate under exact current policy |
| `GOVERNANCE_EPOCH` | Governance Registry | tenant + domain + governance scope | reviewer authority, approval quorum, emergency policy change | re-check approvals and permitted exception class |
| `EXECUTION_EPOCH` | Execution Gateway / dispatch authority | provider route + tenant/domain egress partition | route suspension, provider policy change, kill switch, egress credential rotation | block or quarantine dispatch |

An authority may be implemented by a single database or a properly coordinated replicated service. A service name, event topic, cache, or replica is not an authority merely because it stores a copy.

### 2.1 Epoch semantics

- Epochs are monotonically increasing integers (or another formally monotonic opaque revision with a total order); never derive ordering from wall-clock timestamps.
- Each mutation is committed with its new epoch and immutable event/outbox record in the same authority transaction.
- An epoch must never be reused, decremented, or reset when an object is deleted/recreated. Identity includes a generation/incarnation so an old object cannot be confused with a new one.
- Each event has `event_id`, `authority_id`, `scope_key`, `aggregate_id`, `aggregate_sequence`, `previous_epoch`, `new_epoch`, `effective_at`, `recorded_at`, actor, reason, and canonical payload digest.
- `effective_at` is business/legal semantics; `aggregate_sequence` is ordering authority. Wall-clock order is not a substitute for sequence order.
- Duplicate event IDs are idempotent. A sequence gap, same sequence with a different digest, or event from an unknown authority causes the consumer to stop applying that aggregate and mark it stale/quarantined until reconciled from the source of truth.
- A delayed older event may not roll back a newer epoch. A newer event may not be applied if its predecessor gap is unresolved unless the authority provides a verifiable checkpoint/snapshot that closes the gap.

## 3. Scope hierarchy and epoch-vector construction

### 3.1 Explicit scope tree

Represent authorization scope as a typed path, not a string-prefix convention:

`Tenant → BusinessDomain → Resource/Claim → Purpose → DataClass/View → Action`

Subject identity and subject relations are evaluated alongside this path; they are not appended as untrusted path text.

A request's effective scope includes:
- tenant and domain;
- exact claim/revision and target estimand scope;
- data class and requested view/materialization;
- purpose;
- action type (read, explain, recommend, write, execute, export);
- subject and relevant group/role relations;
- provider/egress route when external disclosure is involved.

### 3.2 Inheritance rules

1. Parent restrictions flow downward: a tenant/domain/purpose deny or suspension constrains all descendants.
2. A child grant cannot override an ancestor deny or a non-waivable governance restriction.
3. Child-specific grants are explicit and cannot be inferred from sibling grants.
4. Subject membership changes invalidate all authorization decisions whose evaluated relation path depends on that membership.
5. Cross-tenant inheritance is prohibited. Shared computation does not imply shared read permission.
6. Purpose is an independent axis: permission to read for research does not imply permission to use for recommendation, training, or external provider disclosure.
7. A scope move, resource re-parenting, or identity-generation change is treated as revoke-old plus create-new, not a silent path edit.

### 3.3 Required epoch vector

For each request, construct a complete vector containing the current epochs for every applicable ancestor and exact-scope authority:

```text
EpochVectorV1 = {
  acl: [(scope_node_id, generation, epoch), ...],
  purpose: [(purpose_scope_id, epoch), ...],
  dependency: [(claim_id, revision_id, dependency_root, epoch), ...],
  trust: [(trust_root_id, issuer_or_key_id, epoch), ...],
  decision_policy: (policy_id, policy_version, epoch),
  governance: [(governance_scope_id, epoch), ...],
  execution: (egress_partition_id, epoch)
}
```

The vector must be canonicalized and hashed. Missing required entries are not treated as zero or as inherited ALLOW. The admission authority must compare every relevant entry against its authoritative current value. If the vector is too large, a signed checkpoint may compress it only if the checkpoint proves the complete ancestor/dependency closure and carries a monotonic checkpoint sequence; an opaque cache token is not sufficient.

## 4. Revocation protocol and ordering

### 4.1 Synchronous security boundary

The effective revocation boundary depends on the authority topology; do not describe a multi-store workflow as one atomic transaction.

**Single-authority mode:** the recipe below applies only when policy mutation, effective epoch, and outbox record share the same authoritative transaction domain:
1. validate the actor's authority and scope;
2. write the revocation/policy mutation;
3. increment each affected authoritative epoch in that transaction;
4. append the immutable event/outbox record;
5. commit;
6. return a receipt containing authority ID, affected scopes, new epochs, sequence and effective semantics.

**Multi-authority mode:** policy meaning and effective dispatch ordering are separate. The Policy Authority commits a signed immutable revocation intent; the Execution Fence Authority validates it and commits the effective barrier in the affected execution partition; only then may the caller be told that new dispatches under the old barrier are blocked. The Policy Authority subsequently finalizes its source record using the fence receipt. If the fence is unavailable, the result is `REVOCATION_PENDING`, not success. If source finalization fails after the fence commit, the barrier remains effective and reconciliation must complete the source projection; never roll back the barrier.

The detailed ownership, state transitions, scope/partition rules and acceptance contract are normative in `causal-transportability-p0-authority-scope-revocation-contract-v1.md` §2–§6 and Epoch Snapshot Protocol §5.2.

If the authority cannot establish the affected scope set or the effective fence cannot commit, it must not report effective revocation. A UI message saying "revoked" before the applicable linearization point is incorrect.

### 4.2 Fan-out is asynchronous, enforcement is not

After commit, relays may notify caches, queues, workers, materialized views, analytics, and dependent services. They may be delayed or duplicated. Every high-consequence admission still compares against the authoritative current epoch vector, so a delayed cache eviction cannot preserve an old ALLOW.

Consumers maintain per-authority/per-aggregate applied sequence. They must:
- deduplicate by event ID;
- reject stale sequence;
- detect gaps;
- apply state changes idempotently;
- reconcile from an authoritative snapshot after a gap;
- expose propagation lag as telemetry, not as permission.

### 4.3 Partial revocation

A revocation must declare its exact scope and effect:
- `SUBJECT_ONLY`: remove one subject's relation;
- `GROUP_RELATION`: remove a group/role path and invalidate affected membership-derived decisions;
- `RESOURCE_SUBTREE`: suspend a resource and its descendants;
- `PURPOSE_ONLY`: block one purpose while leaving other separately authorized purposes unaffected;
- `REVISION_ONLY`: invalidate one evidence revision or dependency root;
- `ISSUER_OR_KEY`: revoke all attestations within the affected issuer/key scope according to compromise interval;
- `POLICY_CLASS`: suspend a use class or action class in a defined tenant/domain scope.

A broad ancestor revocation may advance the ancestor epoch and invalidate descendants. A narrow child revocation must not unnecessarily disable unrelated siblings, but the vector must include the child epoch so no stale child decision survives. If the system cannot reliably enumerate a dependency or scope closure, it must choose the broader safe invalidation and report the scope impact.

## 5. Admission and dispatch: two separate fences

The historical generic `ADMITTED` label is deprecated and MUST NOT appear in new schemas or APIs: it conflates queue admission with permission to send. A worker may wait in a queue and later send under stale authorization. The canonical lifecycle is split as follows:

```text
PREPARED
  -> EVALUATED
  -> HUMAN_PENDING (if required)
  -> ADMISSION_COMMITTED
  -> DISPATCH_COMMITTED
  -> SENT / SEND_UNKNOWN
  -> COMPLETED

Any pre-dispatch state -> CANCELLED / EXPIRED / QUARANTINED
ADMISSION_COMMITTED -> CANCELLED if a relevant epoch changes before dispatch
DISPATCH_COMMITTED -> SENT or SEND_UNKNOWN; remote recall is not assumed
```

### 5.1 Admission commit

The authoritative Admission Gate atomically:
- verifies the request's one-time nonce is unused;
- verifies exact subject, tenant, domain, purpose, action, claim/revision, SCC, DecisionPolicy, target scope and payload digest;
- compares the complete presented EpochVectorV1 with authoritative current epochs;
- verifies approval is unexpired and bound to the exact request;
- records `ADMISSION_COMMITTED` and consumes the nonce.

No queue worker may treat this record as a perpetual bearer capability.

### 5.2 Dispatch commit

Immediately before external egress, the controlled dispatcher must obtain a one-time dispatch commit:
- re-check current relevant epochs and execution kill-switch state;
- verify request has not been cancelled, expired, superseded or already dispatched;
- atomically transition to `DISPATCH_COMMITTED` and consume the dispatch nonce;
- record the exact provider route, payload digest, policy vector and dispatch attempt ID;
- only the controlled egress component may perform the network handoff.

If revocation commits before `DISPATCH_COMMITTED`, dispatch is denied. If dispatch commit linearizes first, the request may be sent even if revocation commits before the provider receipt becomes observable. This is the explicit non-atomic external boundary. The system must report that a request crossed its irreversible egress boundary; it must not claim that provider receipt definitely occurred until confirmed.

If the provider supports a verifiable cancellation/idempotency protocol, use it as an additional mechanism. Do not assume it exists.

### 5.3 Why a second ordinary ACL check is not enough

A check followed by a network call still has a race. The meaningful local ordering point is the atomic dispatch commit/controlled egress handoff. No design can guarantee that an unrelated provider has not received bytes after a local revoke unless both sides participate in a verifiable protocol.

## 6. Expiry, leases, clocks and freshness

Expiry is a bound on how long an approval or prepared request may wait; it is not a revocation mechanism.

Every approval, admission preparation, and dispatch permit includes:
- `not_before`;
- `expires_at`;
- maximum permitted queue residence;
- issuance authority and sequence;
- exact epoch-vector digest;
- one-time nonce;
- policy-defined maximum clock uncertainty.

Rules:
1. Use an authoritative time service with documented uncertainty for expiry evaluation; do not compare timestamps from unsynchronized worker clocks.
2. If current-time uncertainty overlaps the expiry boundary, fail closed for consequential dispatch.
3. Re-check expiry at both Admission Gate and Dispatch Gate.
4. Epoch mismatch invalidates a permit immediately, even if its expiry is in the future.
5. Expiry invalidates a permit even if no epoch changed.
6. TTL/cache freshness alone never authorizes a request.
7. A lease is not a lock on future authorization; it is a bounded permit whose epoch binding must still match.
8. Clock rollback, time service outage, or unbounded uncertainty blocks high-consequence dispatch; historical audit may display the last known state with a stale marker.

## 7. Batch operations and partial revocation

### 7.1 Batch is a container, not an authorization scope

A batch may contain multiple targets, subjects, purposes, or revisions. It must not receive one broad authorization merely because the items were submitted together.

Each item has an immutable item ID and its own:
- target scope and action;
- claim/revision/SCC;
- DecisionPolicy and risk result;
- human approval (where required);
- epoch vector;
- payload digest;
- admission and dispatch state.

### 7.2 Atomicity modes

Declare one of two modes in the batch manifest:

**ALL_OR_NOTHING**
- All items are evaluated and admitted in one authoritative transaction only if the transaction can atomically compare all relevant epochs and reserve all one-time nonces.
- If any item fails, no item is admitted.
- If the underlying authority cannot provide this atomic boundary, this mode is unavailable; do not simulate it with sequential per-item calls.

**INDEPENDENT_ITEMS**
- Each item receives its own admission and dispatch fence.
- Results are per-item; aggregate status is `PARTIALLY_COMPLETED`, `COMPLETED`, `FAILED`, or `CANCELLED`.
- A failure or revocation for one item does not silently authorize or cancel unrelated items; explicit batch policy determines whether to stop future items.
- The batch summary must never hide an item that crossed `DISPATCH_COMMITTED`.

### 7.3 Partial revocation during batch execution

On partial revocation:
1. advance the relevant scope epoch at the authority;
2. identify affected not-yet-dispatched items by their epoch vector and scope;
3. cancel/quarantine those items;
4. allow unaffected items to continue only if their own vectors remain current and batch policy permits continuation;
5. mark already dispatch-committed items as crossed-egress and report possible disclosure;
6. never re-label a partial batch as wholly cancelled if some items were dispatched.

## 8. Emergency break-glass

Break-glass is a separately governed, auditable exception path, not an undocumented superuser bypass.

A `BreakGlassGrantV1` must include:
- incident ID and declared emergency class;
- requester and independent approver identities;
- threshold/quorum rule, with no self-approval;
- exact tenant/domain, subject, purpose, resource/revision, action and target population;
- explicitly relaxable policy predicates;
- non-relaxable hard stops;
- data minimization and payload limits;
- one-time or tightly bounded use count;
- `not_before`, short `expires_at`, and maximum duration;
- monitoring owner, post-incident reviewer, notification and appeal requirements;
- immutable reason, evidence and decision record digests.

Break-glass may relax only explicitly designated operational restrictions, such as a temporary approval workflow delay or a narrowly defined availability control, if the domain policy permits. It must never waive:
- invalid integrity/signature or missing manifest dependency;
- wrong tenant or cross-tenant access;
- undefined or mismatched estimand/scope;
- scientific identification failure represented as a proven causal claim;
- a binding legal, safety, privacy or contractual prohibition;
- an expired/revoked trust root where current trust is mandatory;
- a failed dispatch fence or current execution kill switch.

For an emergency where data access itself is legally permitted but normal workflow is unavailable, the exception must still use the authoritative Admission/Dispatch Gate and produce a full audit record. Break-glass does not make an old cached ALLOW current. Emergency use is not silently promoted into reusable standing permission.

## 9. Authority outage and degraded modes

| Condition | Historical U0 audit | U1 explanation | U2 advisory | U3 human consequential | U4 automated consequential |
|---|---|---|---|---|---|
| ACL authority unavailable | permitted only from separately authorized historical snapshot, marked stale | only non-sensitive historical explanation if policy permits | block current recommendation | block | block |
| Trust/revocation authority unavailable | historical verification with stale marker | no current-validity assertion | block if freshness required | block | block |
| Dependency registry unavailable | inspect pinned historic artifact if ACL permits | explain as historical/unverified | block current decision | block | block |
| Decision policy registry unavailable | historical record only | explain policy version used historically | block | block | block |
| Admission/dispatch authority unavailable | no execution | no execution | no execution | no execution | no execution |
| Event relay unavailable but authority reachable | historical/read-only views may continue | use authoritative current checks | only if all synchronous checks succeed | same | same |

Degraded mode is explicitly selected per use class. Never convert timeout, null, empty policy response, unknown epoch, or sequence gap into ALLOW.

## 10. Required concurrency and recovery invariants

1. If revocation epoch commit linearizes before Admission Gate, admission fails.
2. If revocation epoch commit linearizes before Dispatch Gate, dispatch fails.
3. If Dispatch Gate linearizes first, the record states that egress may proceed; later revocation cannot imply remote recall.
4. No worker sends based only on `ADMISSION_COMMITTED`.
5. A duplicate request nonce cannot create a second admission.
6. A duplicate dispatch nonce cannot create a second dispatch attempt.
7. A stale worker holding an old queue snapshot cannot bypass the current Dispatch Gate.
8. Epoch increments and their outbox records are atomic within each authority.
9. Out-of-order/duplicate events cannot decrement epochs or resurrect permissions.
10. A batch's item-level scopes and outcomes remain individually auditable.
11. Break-glass is time-bounded, scope-bound, quorum-approved and non-replayable.
12. If any mandatory authority is unknown, the applicable consequential use fails closed.
13. A clock rollback or expiry uncertainty cannot extend an authorization.
14. A new revision, policy, trust root or target scope cannot inherit old approvals implicitly.
15. An event gap forces reconciliation before a consumer claims current state.

## 11. Failure-injection acceptance matrix (future implementation)

These are proposed acceptance cases, not tests run in this research phase.

| # | Injected fault/race | Required result |
|---:|---|---|
| 1 | Revoke parent domain while child action admission races | Authority establishes one order; parent revoke first denies child |
| 2 | Revoke one child resource only | Sibling scope remains usable only with its own current epoch |
| 3 | Purpose removed while data-read permission remains | Purpose-specific action denied |
| 4 | Group membership revoked while cached relation path exists | New consequential check observes current relation state |
| 5 | Authority commits revoke but relay is offline | New admission denied immediately; relay lag only delays projections |
| 6 | Relay duplicates event | Consumer applies once |
| 7 | Relay delivers sequence N+2 before N+1 | Consumer marks gap and reconciles; no stale allow |
| 8 | Same sequence arrives with different digest | Aggregate quarantined and security alert raised |
| 9 | Recreated resource reuses old identifier | Generation mismatch rejects old token/approval |
| 10 | Approval expires while queued | Dispatch denied |
| 11 | Clock uncertainty straddles expiry | Consequential dispatch fails closed |
| 12 | Revoke races with Admission Gate | Unique authoritative order determines result |
| 13 | Revoke after admission but before Dispatch Gate | Dispatch denied |
| 14 | Revoke after Dispatch Gate but before provider receipt | Mark possible disclosure; no false recall claim |
| 15 | Stale worker sends from old queue snapshot | Current Dispatch Gate rejects stale epoch/nonce |
| 16 | Batch has one revoked item under INDEPENDENT_ITEMS | Only affected undispatched items cancelled; outcomes remain per-item |
| 17 | Batch uses ALL_OR_NOTHING but authority lacks multi-item atomicity | Reject mode as unsupported |
| 18 | Partial revoke after some batch items dispatched | Dispatched items remain marked egress-crossed; others handled individually |
| 19 | Break-glass requester attempts self-approval | Deny |
| 20 | Break-glass requests cross-tenant access | Deny |
| 21 | Break-glass attempts to override invalid SCC integrity | Deny |
| 22 | Break-glass expires before dispatch | Deny |
| 23 | Trust authority outage during U4 | Deny |
| 24 | Emergency grant replayed with same nonce | Second use denied |
| 25 | Kill switch advances EXECUTION_EPOCH during queue wait | Dispatch denied |
| 26 | Event authority restarts with a lower sequence | Reject rollback; reconcile from durable checkpoint |
| 27 | Policy service returns empty/undefined decision | Deny, never default allow |
| 28 | Cross-purpose cached decision reused | Epoch/scope mismatch denies |

## 12. Design choices that remain open

The following cannot be decided by architecture prose alone and require explicit system/product ownership before implementation:
- whether each epoch authority is one service or several independently authoritative stores;
- which scopes share a transaction boundary and which require coordinated commit;
- exact parent/child policy semantics for each business domain;
- maximum freshness/expiry windows by use class and risk category;
- allowed break-glass emergency classes and quorum thresholds;
- whether provider-side cancellation or idempotency is available for each route;
- batch atomicity support and maximum batch size;
- privacy, retention and access controls for immutable admission/audit records;
- the emergency behavior if the authoritative revocation store itself is compromised.

No universal numeric TTL, quorum count, or loss tolerance is prescribed here. These values require domain-specific threat modeling and governance approval.

## 13. Research basis and limitations

- Zanzibar's published design describes authorization checks that respect causal ordering of ACL changes and object updates, including checks against snapshots no older than a supplied consistency token. This supports causal freshness/ordering as a design requirement; it does not mean ADGI should copy Zanzibar's implementation wholesale. https://www.usenix.org/conference/atc19/presentation/pang
- OpenFGA documents a concrete trade-off: cache-oriented checks can lag permission writes, while a higher-consistency mode bypasses the cache and reads the database. This supports making consistency a per-request security decision rather than assuming cache invalidation is instantaneous. https://openfga.dev/docs/interacting/consistency
- Spanner documents external consistency and commit timestamps as mechanisms for ordering transactions according to real-time commit order. This is an example of a strong database guarantee, not a property available automatically in arbitrary databases or across a provider network. https://docs.cloud.google.com/spanner/docs/true-time-external-consistency
- TUF uses role-scoped threshold signatures, monotonically increasing metadata versions and expiry checks to defend against rollback/freeze attacks. These patterns inform trust metadata freshness and authority separation; TUF metadata does not prove causal evidence validity. https://theupdateframework.github.io/specification/latest/

---
Freeze: research-only normative proposal. No code, tests, CI, PR, merge, or deployment changes.
