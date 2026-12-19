# Enforcement Directive Completeness, Recovery and Blast-Radius Contract v1

**Status:** Research-only normative proposal for named-owner review. Not implemented, tested or security-certified.
**Branch:** chatgpt/causal-transportability-spec-20261219
**Depends on:** Typed Authority Event Enforcement v1; P0 Authority Scope/Revocation Contract v1; Epoch Snapshot Protocol v1; ASC/Dispatch Runtime Boundary v1.

## 1. Findings

A signed impact list is not proof that the list is complete. A digest proves integrity of the presented list, not that the issuer found every affected object. A valid signature does not prove current authority, scope appropriateness, or freshness. A timeout does not prove an event was not committed. A later ALLOW cannot safely erase an earlier block. A fan-out job does not prove every relevant EFA partition installed a barrier.

Four independent assurance questions must be reported:
1. Authenticity: who signed this directive, under which key/generation?
2. Authority and boundedness: was the signer authorized for this event type, effect and exact scope/cardinality?
3. Impact completeness: is the affected set complete relative to a fixed source snapshot and query semantics?
4. Enforcement coverage and freshness: which EFA partitions committed the barrier, and can current reads prove no newer relevant event is missing?

This contract does not prove causal assumptions or scientific truth. It does not create global atomicity across partitions without a real protocol.

## 2. Threat model

Assume delayed, duplicated, reordered or lost events; stale backup restore; signed-event replay; compromised authority keys or operators; overbroad selectors; stale impact indexes; unavailable EFA partitions; clock uncertainty; accidental barrier release; and high-cardinality directives intended to exhaust EFA capacity.

A fully compromised root quorum plus all independent recovery anchors is not automatically recoverable. Such a case requires quarantine and governed re-rooting.

## 3. Typed selector and signer capability

### 3.1 Canonical selector

A selector is a versioned typed predicate, not a free-form string, glob, SQL fragment or arbitrary code. It binds:
- tenant and authorization-consistency domain;
- authority namespace and source object type;
- exact object IDs or a typed predicate over immutable attributes;
- allowed relation traversal and maximum depth;
- exact use classes, purposes, actions, views and route classes;
- temporal predicate with explicit timestamp semantics;
- source snapshot/checkpoint at which membership is evaluated;
- maximum cardinality and partition fan-out;
- canonicalization/schema version and digest.

The selector must be deterministic, side-effect-free, bounded in cost and evaluated against an immutable source snapshot. It must not depend on mutable display names, implicit wall-clock filters, unversioned tags, external network calls or arbitrary code. Group membership, dependency edges and validator-build ranges must bind exact relation/index versions.

### 3.2 Signer capability

A signer credential binds issuer authority/generation, permitted event types and maximum effects, permitted tenant/domain/scope roots, selector classes, maximum cardinality/fan-out/rate, signature threshold, retroactive authority, and expiry/revocation checkpoint.

A valid key outside its capability is unauthorized. A signer cannot self-declare broader capability in the directive. Broad tenant-root, multi-tenant, trust-root or global-validator directives require a separately governed threshold, independent approvers and explicit blast-radius declaration. A two-role threshold for broad directives is a research recommendation, not an approved decision.

## 4. Impact Completeness Proof (ICP)

### 4.1 Why a list digest is insufficient

A Merkle inclusion proof can prove that a listed object belongs to a list. It cannot prove that no affected object was omitted. Completeness requires a closed query over a fixed authenticated source index.

### 4.2 ICP fields

Introduce an Impact Completeness Proof bound to the TED digest:
- selector digest and canonicalization version;
- source authority ID/generation/sequence and immutable snapshot/checkpoint token;
- query/index build digest and schema version;
- exact query predicate and relation traversal semantics;
- total match count and deterministic partitioning rule;
- ordered result-set root (Merkle or equivalent authenticated structure);
- per-partition count/root and range boundary;
- proof that enumeration reached the end of the declared snapshot/index range;
- exclusions, with explicit exclusion predicate and count;
- validator build/config/input/output digest;
- proof status COMPLETE / INCOMPLETE / UNKNOWN / INVALID;
- issuer attestation and independent verifier receipt.

A plain digest of an enumerated list is not a completeness proof. A range/ordered-set proof or trusted query attestation must bind the exact snapshot and deterministic query. If the underlying index cannot provide independently verifiable completeness, label it ATTESTED_DECLARATION, not MACHINE_VERIFIABLE.

### 4.3 Assurance levels

- CPL-MACHINE: fixed authenticated snapshot plus independently verifiable range/ordered-set proof, deterministic query and verified count/root.
- CPL-ATTESTED: trusted source attests its versioned query/index enumerated all matches; verifier can validate signer, snapshot and query digest but cannot independently prove database completeness.
- CPL-OPEN: query/index/snapshot/relationship semantics are missing or uncertain.

Only CPL-MACHINE supports automatic high-impact wide-scope barrier completion. CPL-ATTESTED may support narrow owner-approved scope with independent review. CPL-OPEN requires conservative quarantine or manual reconciliation; it must never be reported complete.

## 5. Bounded impact and denial-of-service controls

Every directive declares expected and maximum object count, request count, EFA partition count, bytes/CPU/query work, event rate and temporary-hold duration.

EFA rejects or quarantines directives exceeding signer capability, schema limits or safety budgets. It never silently truncates the impact set. Truncation creates an under-blocking false success.

If an emergency event exceeds limits, use a separately governed coarse parent barrier at a known ancestor partition, then refine with child directives. Parent barriers may temporarily overblock but must be explicit, bounded by review policy and auditable. Never use asynchronous child fan-out while claiming a tenant-wide barrier is complete.

Prefer exact object/revision/key/build IDs; require typed reasons for broad scope; cap automated fan-out; rate-limit per issuer/partition; isolate malformed/high-cost directives; and retain a protected emergency path with independent quorum. If a directive is rejected, the source change remains pending/UNKNOWN; it cannot report itself safely effective.

## 6. AppliedBarrierRecord and source-to-EFA mapping

EFA stores an append-only AppliedBarrierRecord (ABR):
- directive ID and full TED digest;
- source authority ID, generation, stream, source sequence and source object digest;
- selector/ICP digest and completeness level;
- source checkpoint/snapshot token;
- effect and exact scope digest;
- EFA partition ID, partition generation, EFA sequence and quorum/commit proof;
- application result and timestamp with clock uncertainty;
- prior ABR/checkpoint reference;
- receipt signature and verifier version.

This maps source authority/generation/stream/sequence/digest to EFA partition/generation/sequence/receipt. Never compare source sequence numerically with EFA sequence. They are separate namespaces. EFA sequence orders execution events in its partition; it does not summarize source authority epochs.

EFA projection is a derived enforcement index, not proof that a scientific claim, certificate, policy or approval is true. Rebuild requires authenticated source checkpoint, complete event history and ABR verification; a local database backup alone is insufficient.

## 7. Event stream integrity, replay and freshness

Maintain a cursor keyed by issuer authority, authority generation and stream ID:
- last contiguous source sequence and digest;
- authenticated checkpoint root and sequence;
- last verified freshness evidence;
- unresolved gap ranges;
- quarantine state.

Duplicate event ID plus same digest is idempotent. Same ID plus different digest is equivocation and quarantines the stream. Same sequence plus different digest is also equivocation. Lower sequence is replay/rollback unless a verified recovery generation authorizes a new stream.

A sequence gap blocks later events in that stream. It need not freeze unrelated streams if the system proves their authority, scope and dependency sets are disjoint. If disjointness cannot be proven, intersecting requests return UNKNOWN and are blocked for consequential use.

Close a gap using authenticated replay or a checkpoint proving the missing range and current root. A checkpoint that merely says current sequence equals N without proving committed history and membership is insufficient.

Monotonic sequence detects rollback only relative to a previously observed sequence. It cannot alone detect indefinite replay of the same latest state. Require signed freshness metadata binding authority/generation/stream, current sequence/checkpoint root, issued-at/expiry, trusted time and uncertainty, optional independent witness/transparency checkpoint, and use-class freshness policy.

For U3/U4, stale or unverifiable freshness is a hard stop. U0 may retain previously authenticated historical material for audit, but must label it historical and cannot infer current trust. U1/U2 may show stale context only with an explicit stale/unknown marker; it cannot present it as current authorization. Exact freshness limits require owner approval.

## 8. Safe barrier release: no generic ALLOW event

### 8.1 Monotonic block semantics

For a fixed request/object/scope binding, active blocking effects combine by deny-monotonic union. A newer unrelated directive, higher sequence or new source epoch does not erase an older block.

EFA computes effective block state from active barrier IDs and exact predicates, not a last-write-wins status field. HARD_BLOCK, HISTORICAL_ONLY, REVIEW_REQUIRED and unresolved REEVALUATE_REQUIRED remain active until their own resolution conditions are met.

### 8.2 Barrier Resolution Directive (BRD)

A block is resolved only by a new signed BRD that:
- references exact barrier IDs and original TED digests;
- identifies the source authority and object revision resolving the condition;
- proves current authority generation and contiguous source checkpoint;
- binds the same or narrower scope, never wider;
- states a typed reason and required re-verification evidence;
- carries a new monotonic source sequence and distinct event ID;
- passes the same EFA serialization/fence commit as any blocking event.

Resolution is not retroactive unless explicit temporal semantics and independent approval say so. It never rewrites the historical fact that a block existed.

### 8.3 Resolution preconditions

EFA removes a specific barrier only if:
1. source authority remains trusted and generation is current;
2. BRD issuer has explicit resolve capability for that barrier type/scope;
3. all required source events through the referenced sequence are contiguous and verified;
4. replacement/revalidation object is available and digest matches;
5. the barrier's own resolution policy is satisfied;
6. no other active barrier applies;
7. exact request is re-evaluated against current scientific, trust, policy, governance and ACL authorities;
8. fresh approval is obtained when an approval-bound field changed.

A resolved barrier does not create ALLOW. It removes one named impediment; all other gates independently pass. Ambiguity leaves the barrier active. Expiry never automatically clears a barrier.

## 9. Multi-partition enforcement and partial completion

A source directive affecting multiple EFA partitions is fan-out, not a single atomic event unless a real cross-partition transaction/fence exists.

1. Freeze exact target partition set using ICP and source snapshot.
2. Create parent operation ID and immutable child directive IDs/digests.
3. Each partition commits its barrier and returns a signed receipt.
4. Aggregate receipts against the exact expected partition set and completeness proof.
5. Report:
   - FENCED_ALL: every expected partition has a valid receipt;
   - PARTIALLY_FENCED: at least one committed and at least one pending/failed;
   - FENCE_PENDING: none committed yet, operation active;
   - FENCE_UNKNOWN: partition set or receipt completeness cannot be proven;
   - FENCE_FAILED: definitive rejection before any barrier commit.
6. Source activation for a global mutation occurs only when all required barriers are effective, unless an approved coarse parent barrier already provides equivalent complete coverage.

While PARTIALLY_FENCED, no API reports global effectiveness. Unfenced partitions must be protected by a parent barrier or their requests return UNKNOWN/deny. Committed child barriers remain in force; recovery is idempotent. Never roll back successful child barriers merely to make aggregate state look atomic.

## 10. Clock and retroactive-time handling

Authority generation and sequence determine event order within each stream. Wall clock is used only for validity intervals, compromise windows and expiry, with explicit uncertainty.

A retroactive directive names the exact event-time field it uses: signature time, attestation issuance time, source effective time or provider receipt time. These are not interchangeable. If uncertainty overlaps a compromise boundary, conservatively include the ambiguous interval for the affected key/role/scope or return UNKNOWN. Discovery time does not imply compromise began at discovery time.

Barrier expiry never automatically clears it. Expiry triggers REVIEW_REQUIRED or continued blocking until a signed BRD. If trusted time is unavailable or uncertainty exceeds the owner-approved bound, U3/U4 time-sensitive decisions fail closed.

## 11. Recovery, rebuild and reconciliation

1. Quarantine affected authority stream/partition before accepting restored traffic.
2. Load an independently protected monotonic checkpoint outside the restored rollback domain.
3. Verify authority identity, generation, checkpoint signature/quorum and sequence/root.
4. Replay directives and BRDs in contiguous order; verify digest, scope, ICP and EFA receipt.
5. Rebuild ABR projection deterministically.
6. Compare rebuilt projection against live partition checkpoint and receipt ledger.
7. Reconcile source activation and multi-partition aggregate state idempotently.
8. Resume only after freshness and absence of unresolved applicable gaps are proven.

If checkpoint root is suspected compromised, do not accept replacement signed only by the same root. Require governed re-rooting with independent recovery authority/quorum. Without an independent recovery anchor, remain quarantined.

## 12. Failure/request-state matrix

| Failure | EFA/source state | Consequential request behavior |
|---|---|---|
| Invalid signature/capability | QUARANTINED directive | Reject directive; source change remains pending |
| Unknown selector semantics | ICP UNKNOWN | Quarantine affected parent scope |
| Incomplete impact proof | PARTIAL/UNKNOWN | Do not activate source mutation |
| Source sequence gap | STREAM_GAP | Block dependent scope; disjoint proven streams may proceed |
| Freshness expired | STALE_AUTHORITY | U3/U4 deny; U0 historical-only |
| EFA partition unavailable | FENCE_PENDING | Source remains pending |
| Some partitions commit | PARTIALLY_FENCED | Parent barrier or deny/UNKNOWN uncovered partitions |
| Source activation fails after fence | FENCED, SOURCE_RECONCILIATION_PENDING | Old requests remain blocked |
| BRD invalid/unauthorized | BARRIER_REMAINS_ACTIVE | No automatic unblock |
| Expiry without BRD | REVIEW_REQUIRED/still blocked | No automatic allow |
| Checkpoint rollback/equivocation | QUARANTINED | Halt affected partition pending independent recovery |
| Provider handoff precedes barrier | historical handoff boundary | No recall claim; follow ProviderContract |

## 13. Future acceptance scenarios (not executed)

1. A Merkle root for an enumerated list is valid but one affected object is omitted; verifier refuses MACHINE completeness.
2. An authenticated range proof shows zero matches for an exact immutable snapshot; result is complete only for that snapshot/query.
3. Selector uses mutable display name or unversioned group membership; schema validation rejects it.
4. Valid signer attempts event type/effect outside capability; EFA rejects it.
5. Valid signer emits tenant-root directive above cardinality capability; it is quarantined, not truncated.
6. Broad emergency barrier requires threshold roles and creates auditable parent scope.
7. Same event ID/same digest replay returns same receipt; different digest quarantines.
8. Sequence N+2 arrives before N+1; it is buffered.
9. One independent stream has a gap; a proven-disjoint stream continues while intersecting requests return UNKNOWN.
10. Attacker replays latest signed checkpoint indefinitely; freshness expiry/witness detects freeze.
11. U0 retrieves stale historical certificate; it is historical-only.
12. New ALLOW-like event cannot clear prior HARD_BLOCK.
13. BRD references wrong barrier digest; no release.
14. BRD resolves one barrier while another remains; request remains blocked.
15. New revision resolves dependency block but changes approval-bound payload; fresh approval required.
16. Global trust-root directive reaches only some partitions; status is PARTIALLY_FENCED and source activation withheld.
17. Child barrier commits then parent operation crashes; child remains active and retry is idempotent.
18. Parent barrier protects descendants while child fan-out incomplete; safe but overblocked.
19. Clock uncertainty overlaps key-compromise start; ambiguous signatures not silently accepted.
20. Barrier expiry passes without resolution; it remains blocked/review-required.
21. EFA restores old backup; external checkpoint prevents rollback acceptance.
22. Checkpoint root is compromised; independent re-rooting required.
23. Source activates before all required barriers; invariant violation detected.
24. High-cost selector attempts resource exhaustion; bounded query and issuer rate limits apply without truncation.
25. Provider received request before retroactive compromise discovery; record non-recallable boundary and follow provider deletion/retention contract.

## 14. Owner decisions required

- Which source indexes can produce machine-verifiable completeness proofs vs trusted query attestations?
- Which selector operators, traversal depth, cardinality and fan-out bounds are permitted?
- Which roles and thresholds can issue broad or retroactive directives?
- Which U-class freshness limits and independent witnesses are required?
- What parent-barrier fallback is approved for partial partition coverage?
- Which barrier types require independent review before resolution?
- How are BRD capabilities delegated and revoked?
- Which clock source and uncertainty bounds apply to compromise windows?
- What retention/privacy limits apply to impact sets, Merkle leaves, ABRs and request indexes?
- What availability/SLO trade-off is accepted when completeness or freshness cannot be proven?

All values remain research recommendations until named owners approve them. Readiness remains NOT READY.

## 15. Research references and limits

TUF documents rollback and indefinite-freeze attacks, freshness detection, role separation, threshold signatures, metadata expiry and snapshot metadata that binds a consistent repository view. These patterns motivate monotonic checkpoints, independent roles and freshness proofs; they do not supply ADGI's source-to-EFA semantics:
- https://theupdateframework.io/docs/security/
- https://theupdateframework.io/docs/metadata/

CloudEvents provides a common event envelope and identity vocabulary, but event format alone does not guarantee delivery ordering, completeness, authorization or exactly-once processing:
- https://cloudevents.io/

Merkle inclusion proofs establish membership, not completeness. Completeness requires an authenticated range/ordered-set proof or trusted query attestation bound to an immutable snapshot.

These sources support threat taxonomy and design patterns only. They do not prove this protocol secure, implemented or scientifically valid.

---
## 14. Independent root compromise recovery

The completeness and EFA barrier protocol depends on a trust root that can itself be compromised. For routine root rotation versus catastrophic root compromise, independent recovery anchors, split-view detection, historical signature adjudication and re-rooting boundaries, see [Independent Trust Recovery and Root Compromise Protocol v1](causal-transportability-independent-trust-recovery-root-compromise-v1.md). A signed ICP or ABR is not trustworthy if its signer chain is compromised; recovery must validate the trust generation and witness state independently.

**Freeze:** Research-only contract. No code, tests, CI, merge or deployment changes.


## 9. Conflict-case completeness and proof boundary

The [Conflict Verifiability and Anti-Manipulation Proof Contract v1](causal-transportability-conflict-verifiability-and-anti-manipulation-proof-contract-v1.md) adds SICP/ECP/SPP/PRP/DIP/RIP/LCP/RVP proof objects for conflict-case source inventory, event enumeration, scope partitioning, precedence registry, reviewer independence and ledger consistency. These proofs may support bounded impact enumeration but do not replace ICP's enforcement impact-closure proof, TED semantics, ABR source-to-EFA mapping or EFA barrier receipts. A Merkle root over a declared list is not proof that the list is complete.
