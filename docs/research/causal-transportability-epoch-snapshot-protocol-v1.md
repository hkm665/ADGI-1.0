# Epoch Snapshot Protocol and Revocation Linearization v1

**Status:** Research-only protocol proposal; not implemented or security-certified.
**Branch:** `chatgpt/causal-transportability-spec-20261219`
**Scope:** Specify how typed authority epochs become a coherent, revocation-safe snapshot for evaluation, admission and dispatch. Supplements the Unified State/Transaction contract; does not replace scientific, SCC, decision, or CMR specifications.
**Decision:** Independent epoch numbers are identifiers, not a consistency protocol. Use a consistent snapshot for evaluation and a fresh, scope-local serialization fence for each consequential admission/dispatch.

## 1. Executive decisions

1. **Never concatenate independently sampled epoch numbers and call the result current.** A vector hash proves only which numbers were collected, not that they coexisted.
2. **Separate three questions:** (a) is this evidence/policy snapshot internally coherent? (b) is it still acceptable for this use? (c) did revocation or dispatch win the final execution ordering? They require different proofs.
3. **Use a single serializable transaction when all relevant state shares one transaction domain.** This is the simplest and preferred mode.
4. **For multiple authorities, use a per-consistency-domain snapshot protocol.** Each authority returns a signed, version-pinned snapshot plus a consistency/read token and causal dependencies. A coordinator validates a consistent cut; it does not invent order between unrelated authorities.
5. **A snapshot certificate is not a revocation barrier.** It is an immutable record of a validated snapshot. Admission and Dispatch must still pass current authoritative gates.
6. **For strict revocation-vs-dispatch ordering, every authorization-critical mutation and every dispatch must pass through the same logical serialization domain for the affected scope.** The serialization domain may be partitioned; it is not one global coordinator.
7. **A revocation is effective only after its fence commit.** If the fence cannot be committed, report PENDING/UNAVAILABLE, not success. The policy/source store may be ahead or behind during recovery, but enforcement follows the committed fence and its exact policy digest.
8. **No distributed atomicity is claimed across unrelated providers.** The existing Dispatch/Egress and SEND_UNKNOWN rules remain unchanged.

## 2. Three distinct consistency products

### 2.1 Evaluation Snapshot (ES)

ES binds immutable scientific and policy inputs for one evaluation:
- ClaimIdentityV1 and exact RevisionManifest hash;
- graph/formula/assumption/mapping/protocol/estimator versions;
- SCC digest and closure/trust results;
- DecisionPolicy digest and requested use class;
- typed authority snapshots and their signed version/read tokens;
- causal dependency graph and snapshot validator result.

ES answers: "Which exact inputs were evaluated, and did their dependencies form an admissible consistent cut under the declared protocol?"

ES does **not** answer whether those permissions remain current at dispatch time.

### 2.2 Admission Snapshot Certificate (ASC)

ASC attests to the authority version set used for an admission evaluation, including:
- consistency-domain/partition ID and scope digest;
- exact authority ID, authority generation, aggregate/scope key, epoch/sequence, content digest and signed read token for every required authority;
- dependency edges and minimum freshness constraints;
- coordinator protocol/build/key epoch, coordinator sequence and snapshot digest;
- issue/expiry bounds, nonce, intended request/evaluation binding and use class;
- PASS/FAIL/UNKNOWN result for each consistency predicate.

ASC is not a bearer permission and is not reusable across tenant, purpose, claim, action, payload, route, use class or request unless the exact schema explicitly allows a read-only audit reuse. A valid ASC may be historically correct and currently stale.

### 2.3 Execution Fence Snapshot (EFS)

EFS is a short-lived, one-use result produced at the Admission or Dispatch linearization point. It binds:
- exact request ID, payload digest, provider route, action and scope;
- the complete applicable epoch vector;
- current authority/coordinator sequence and fencing term;
- consumed one-time nonce;
- gate kind (ADMISSION or DISPATCH), outcome and commit sequence.

EFS is not a long-lived certificate. It is an append-only execution event/receipt. Dispatch EFS does not prove provider receipt; that remains SENT / PROVIDER_ACK / SEND_UNKNOWN.

## 3. Typed epoch vector: identity and completeness

### 3.1 Canonical entry

Each vector entry must be a typed tuple, not a bare integer:

`(authority_id, authority_generation, scope_type, canonical_scope_id, epoch, state_digest, sequence, consistency_token_ref)`

The vector envelope additionally contains:
- schema version;
- request/evaluation scope digest;
- required-authority-set version;
- causal dependency DAG digest;
- snapshot protocol version;
- coordinator partition and sequence, if applicable.

The `authority_generation` changes after a restore/rebuild/re-root event. Epoch values may never be reset or reused within a generation; generation changes require a governed recovery proof and a new trust binding. A restored database with a lower epoch must not be accepted merely because its local counter is internally monotonic.

### 3.2 Completeness is computed, not caller-selected

The required authority set is derived from the exact request scope and policy dependency graph:
- tenant and domain ancestors;
- resource/claim and data class/view;
- subject and group/role membership dependencies;
- purpose and governance restrictions;
- revision/dependency and SCC trust/revocation dependencies;
- decision-policy/use-class dependencies;
- execution route, provider and kill-switch dependencies.

The caller cannot omit a restrictive ancestor or choose a weaker authority set. The evaluator emits the resolved authority-set digest and proof path. Missing authority, unknown scope parent, unresolved group membership or unavailable dependency is UNKNOWN and fails closed for consequential use.

### 3.3 Epoch is not a timestamp

- Epoch/sequence determines order within one authority or partition.
- Wall clock is used only for bounded expiry/freshness, with explicit uncertainty.
- Vector clocks may represent causal partial order but do not by themselves prove simultaneous visibility or define a total order.
- Content digest binds the exact state represented by the epoch; a sequence without digest can conceal equivocation or inconsistent replay.

## 4. Snapshot construction protocols

### Mode A — single transaction domain (preferred)

If every required authorization-relevant record is in one transactional database/domain:
1. Begin a serializable read-write transaction or an equivalent documented consistent snapshot.
2. Resolve the full required-authority set from the exact request scope.
3. Read all required policy/epoch rows from the same transaction snapshot.
4. Validate parent/child scope constraints, purpose, group/role edges, policy digests and required dependencies.
5. Bind the resulting snapshot token/commit version to ES/ASC.
6. At Admission and Dispatch, perform a new conditional transaction that compares current relevant epochs, validates request state and consumes the nonce.

Do not use a read-only snapshot for a final authorization write unless the database's documented semantics prove the read and conditional write are serialized against concurrent revocation. A serializable read snapshot is not automatically a serializable read-modify-write gate.

### Mode B — multiple authority stores (partitioned coordinator)

A naive sequence of signed reads is insufficient. Use a protocol with explicit causal lower bounds and pinned versions:

1. **Resolve:** coordinator derives the required authorities and exact scopes from the request, not from caller-supplied omissions.
2. **Read-barrier:** obtain from each authority a signed snapshot token containing its authority generation, epoch, state digest, durable sequence, read timestamp/version, and any minimum causal tokens it has observed.
3. **Pin:** each authority guarantees that the referenced immutable snapshot remains retrievable for the certificate retention window. Pinning does not freeze current policy or block revocation.
4. **Close dependencies:** coordinator constructs the cross-authority dependency DAG. For every edge A→B, the B snapshot must declare that it has observed the minimum A token required by the protocol, or provide a verifiable causal proof. Missing proof is UNKNOWN.
5. **Validate cut:** reject a set that violates a causal edge, mixes authority generations, omits a required ancestor, contains a sequence gap, or fails the protocol's snapshot visibility guarantees.
6. **Seal:** coordinator signs an ASC with the exact input tokens, DAG digest, scope digest, validator build and coordinator sequence.
7. **Revalidate at use:** Admission/Dispatch do not trust the old ASC as current authorization; they compare the current complete vector/fence state at their own serialization point.

If authorities are truly independent and have no cross-system causal dependency, the protocol may state that no order is required between them. It must not claim a globally simultaneous physical instant unless the underlying stores/coordinator actually provide one.

### Mode C — cross-partition requests

If the resolved authority set spans multiple coordinator partitions:
- read-only evaluation may produce a multi-partition certificate only if each partition supplies a verifiable snapshot token and cross-partition causal edges close;
- consequential Admission/Dispatch requires either a distributed transaction/atomic multi-partition fence or an explicit coordinator protocol that serializes all affected partitions;
- absent that mechanism, return `CROSS_PARTITION_ATOMICITY_UNAVAILABLE` and defer/reject consequential use.

Do not silently downgrade to per-partition checks while retaining an ALL_OR_NOTHING or globally current claim.

## 5. Revocation and dispatch linearization

### 5.1 The actual safety property

For a given canonical consistency partition and scope, define:
- `REVOCATION_FENCE_COMMIT(r, e+1)`: the point after which all new dispatch fences for the revoked scope must observe the new epoch or be rejected;
- `DISPATCH_FENCE_COMMIT(d, e)`: the point at which a one-use dispatch permit is consumed under epoch e.

The invariant is:

`If REVOCATION_FENCE_COMMIT precedes DISPATCH_FENCE_COMMIT in the same serialization order, dispatch under the revoked epoch is denied.`

If dispatch fence wins first, the system records the irreversible local handoff boundary. It cannot promise remote recall.

### 5.2 How policy authority and fence authority cooperate

A multi-store design must not claim that a policy database commit and a separate coordinator update are one atomic event. Use an explicit staged revocation protocol:

1. Policy authority records immutable `REVOCATION_INTENT` with request ID, scope, new policy digest, expected prior epoch and outbox event. This intent is not yet reported as effective.
2. The relevant partition fence serializes the revocation intent against dispatch. It validates the intent's authority signature, scope, expected prior epoch and policy digest.
3. The fence commits the new effective epoch/policy digest and a revocation sequence. **This fence commit is the effective revocation linearization point for consequential egress.**
4. Policy authority finalizes its source record as `REVOCATION_EFFECTIVE` after observing the fence receipt.
5. If finalization or event delivery fails, the fence remains deny-safe; reconciliation completes the source projection. If the fence cannot commit, the intent remains `REVOCATION_PENDING` and the API must not report effective revocation.

This protocol makes the enforcement fence the serialization authority for the execution partition. The policy authority remains the source of policy meaning and signed intent; the fence authority owns effective dispatch ordering. A production design must prevent un-fenced policy mutation from being interpreted as effective by any alternate gateway.

For the stricter cross-domain rule, use the three-phase source mutation contract in `causal-transportability-typed-authority-event-enforcement-v1.md`: source PREPARE with durable signed directive, EFA fence commit, then source activation. While prepared but not fenced, relevant current-use reads must surface the pending directive or return UNKNOWN; the old source state must not be silently treated as current. This typed protocol supersedes any interpretation that the source policy mutation is already active before the fence commit.

### 5.3 Scope and partition granularity

Partition key must be deterministic and derived from the authorization consistency domain. It must include the common ancestor whose policy changes can affect the request. A partition must not be split such that a parent revoke and child dispatch can commit independently without a cross-partition protocol.

A tenant-wide revoke may touch many resource scopes. Either:
- one tenant-level barrier is advanced and included in every descendant request's required vector; or
- a coordinated multi-partition revocation protocol installs barriers in all affected partitions and does not report completion until the required barriers are committed.

A fan-out event that eventually updates child partitions is not sufficient for immediate tenant-wide revocation.

## 6. Failure and recovery semantics

| Failure | Required behavior |
|---|---|
| Authority read unavailable | ASC UNKNOWN; no consequential admission |
| Authority returns old generation after restore | reject generation rollback; quarantine authority |
| Same authority sequence, different digest | equivocation/security incident; suspend affected partition |
| Sequence gap | do not guess; fetch missing events/checkpoint or quarantine |
| Coordinator loses quorum | no new ASC or consequential EFS |
| Coordinator leader resumes with stale term | fencing token/term rejected by partition state |
| Revocation intent exists, fence not committed | REVOCATION_PENDING; not effective |
| Fence committed, policy source finalization delayed | deny under new fence epoch; reconcile source projection |
| Outbox event delayed/lost | gate reads fence authority directly; event bus is not safety boundary |
| Authority snapshot pin expires | certificate historical-only; no current consequential use |
| Wall clock uncertainty overlaps expiry | deny consequential use |
| Cross-partition set cannot prove causal closure | UNKNOWN; no consequential action |
| Backup restore would reduce epoch/sequence | recovery halted until monotonic checkpoint and authority generation are reconciled |

Recovery must use a monotonic checkpoint outside the rollback domain being restored (for example, quorum-backed partition log/checkpoint or separately protected transparency checkpoint). A database backup alone cannot prove that no later revocation occurred.

## 7. Revocation guarantees exposed to callers

Never return a single ambiguous `revoked=true`. Return a typed result:
- `REVOCATION_INTENT_RECORDED`: request accepted, not yet effective;
- `REVOCATION_FENCE_COMMITTED`: new dispatches under old epoch are blocked in the named partition/scope;
- `REVOCATION_DRAINED`: all in-scope pre-fence local handoff critical sections have exited, if drain semantics are implemented;
- `PROVIDER_CANCELLATION_CONFIRMED`: provider-specific cancellation receipt exists, only where supported;
- `REVOCATION_PENDING`: required fence/drain is not complete;
- `REVOCATION_UNAVAILABLE`: no trustworthy effective result can be established.

A successful fence commit does not mean all prior requests were cancelled, no packets remain in flight, or the provider deleted previously received content.

## 8. Required protocol invariants

1. Every vector entry binds authority ID, generation, scope, epoch/sequence, state digest and consistency token.
2. Required-authority completeness is derived from scope/policy dependencies; callers cannot omit ancestors.
3. No bare vector hash is accepted as proof of consistent cut.
4. ASC is immutable evidence of a snapshot, not an authorization credential.
5. EFS is one-use and produced at the gate's serialization point.
6. Admission/Dispatch must use current authoritative state, not cached projections or asynchronous events.
7. Revocation becomes effective only at the documented fence commit.
8. Revocation and Dispatch for an affected scope share one logical serialization order.
9. Cross-partition atomicity is not claimed without a real protocol.
10. Authority generation/sequence cannot roll back on restart or restore.
11. UNKNOWN, stale, missing, equivocated or gap-containing authority state fails closed for consequential use.
12. Provider receipt and cancellation remain external facts, not inferred from local commit.

## 9. Future acceptance scenarios (not executed)

1. Two authority reads straddle a concurrent policy change; coordinator cannot issue a false consistent-cut certificate.
2. A child scope grant is read with a parent-scope revoke from an incompatible causal cut; certificate rejected.
3. A required ancestor authority is omitted from caller input; resolver adds it or rejects unresolved scope.
4. Authority restore returns lower generation/epoch; rollback rejected.
5. Same sequence is returned with two different state digests; partition suspended.
6. Coordinator leader fails over; old leader cannot issue a certificate with stale fencing term.
7. Revocation intent is recorded but fence quorum unavailable; API reports PENDING, not effective.
8. Dispatch and revocation race in the same partition; exactly one serialization order determines result.
9. Revocation fence commits but policy-source finalization/outbox delivery fails; new dispatch remains denied and reconciliation repairs projection.
10. Tenant-wide revocation spans child partitions; no success until all required barriers or a tenant ancestor barrier are effective.
11. Cross-partition action requests ALL_OR_NOTHING without distributed fence; rejected.
12. Snapshot pin expires; old ASC remains historical evidence but cannot authorize current use.
13. Event fan-out is delayed while revocation fence has committed; dispatch still denies.
14. Backup restore attempts to roll back the coordinator checkpoint; recovery halts.
15. Clock uncertainty overlaps expiry; consequential use denied.
16. A valid ASC is replayed for another purpose, route, payload, tenant or use class; scope binding rejects it.
17. EFS nonce is replayed concurrently; only one dispatch fence can commit.
18. Provider timeout occurs after dispatch fence; SEND_UNKNOWN and no blind retry absent provider idempotency.

## 10. Decision register: defaults proposed for owner approval

| Decision | Proposed default | Reason / caveat |
|---|---|---|
| Consistency for consequential use | Same-transaction strong snapshot or verified partitioned ASC | Never accept independently sampled vector |
| Revocation effective point | Partition fence commit | Makes execution ordering explicit; source record finalizes afterward |
| Coordinator topology | Partitioned by authorization consistency domain | Avoid global singleton; partition must include shared ancestors |
| Cross-partition consequential action | Reject/defer unless atomic multi-partition fence exists | Prevent false ALL_OR_NOTHING |
| Event bus role | Projection/cache/reconciliation only | Async delivery is not authorization boundary |
| Clock role | Expiry only, with bounded uncertainty | Sequence orders events |
| Coordinator quorum loss | Fail closed for consequential use | Availability cannot silently weaken safety |
| Historical audit | May inspect signed stale snapshots with stale label | No current action allowed |
| Provider side effects | SEND_UNKNOWN, reconcile, provider-specific idempotency only | No exactly-once claim without provider contract |

These are proposed defaults, not user-approved product decisions. No vendor or numeric TTL is selected.

## 11. Research references and evidence boundary

- Zanzibar's consistency model uses opaque consistency tokens to ensure checks are at least as fresh as causally prior ACL/content updates. This is a useful pattern for carrying causal lower bounds, not a drop-in proof for ADGI's seven independent authorities. https://research.google/pubs/zanzibar-googles-consistent-global-authorization-system/ https://www.usenix.org/conference/atc19/presentation/pang
- Spanner documents serializable transactions and external consistency within its database transaction domain. This supports Mode A where the required state truly shares that domain; it does not make unrelated authorities or external providers atomic. https://docs.cloud.google.com/spanner/docs/transactions https://docs.cloud.google.com/spanner/docs/true-time-external-consistency
- OpenFGA documents the cache freshness trade-off: higher-consistency checks bypass cache and read the database, while cache use can lag permission writes. This supports treating cache as an optimization, not the authority for consequential authorization. https://openfga.dev/docs/interacting/consistency
- TUF uses signed, monotonic metadata versions and expiry checks to detect rollback/freeze behavior. These are useful trust-metadata freshness patterns, not proof of causal evidence validity. https://theupdateframework.github.io/specification/latest/

The references support consistency, causal freshness and rollback-resistance design patterns. They do not prove this protocol is implemented, secure under every deployment topology, or sufficient for causal identification.

---

## 16. Enforcement completeness and recovery dependency

An ASC/consistent cut does not prove that a later source directive's affected set was complete or that every EFA partition installed its barrier. Apply [Enforcement Directive Completeness, Recovery and Blast-Radius Contract v1](causal-transportability-enforcement-completeness-recovery-blast-radius-v1.md) for impact proofs, source-to-EFA applied receipts, freshness, gap handling and PARTIALLY_FENCED status. ASC remains a snapshot consistency proof, not a barrier-coverage receipt or execution permission.

**Freeze:** Research-only protocol proposal. No code, tests, CI, merge, or deployment changes.
