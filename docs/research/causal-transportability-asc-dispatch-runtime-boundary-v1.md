# ASC, Dispatch Handoff, and Runtime Deployment Boundary v1

**Status:** Research-only architecture decision record; not implemented.
**Branch:** `chatgpt/causal-transportability-spec-20261219`
**Scope:** Close the remaining risks identified after the unified state/transaction contract. This document supplements, and does not replace, the unified state contract, Epoch/Revocation contract, SCC trust contract, or the CMR architecture.
**Non-goals:** No database/vendor selection, production SLO, numeric TTL, code, tests, CI, merge, or deployment claim.

## 1. Executive decisions

1. **ASC is a consistency attestation, not a bearer authorization token.** It proves which signed authority snapshots and dependency relations were assembled and validated. It never grants permission by itself.
2. **Do not create one global ASC coordinator.** Partition coordination by an explicit authority/scope key. Each partition has one logical serialization domain backed by a durable consensus/transaction mechanism. Replicas may serve reads only under a stated consistency token; local caches never mint authority.
3. **Dispatch authorization must be enforced at the last controlled egress boundary.** A worker's earlier `DISPATCH_COMMITTED` database state is not sufficient permission to send. The only sender must be a fenced egress component that validates a one-use dispatch permit at handoff.
4. **There is no atomic transaction spanning ADGI's database and an arbitrary external provider.** A crash or pause can leave the outcome unknown. The system must represent `SEND_UNKNOWN`, use provider idempotency/status lookup when supported, and never retry blindly when duplicate disclosure or action is unsafe.
5. **Revocation has a bounded, explicitly stated guarantee.** ADGI can guarantee that no new local egress handoff is authorized after the revocation fence wins the relevant serialization order. It cannot generally guarantee that no packet already handed to the OS/network/provider is received after the revocation response, nor remotely recall provider-received content.
6. **SQLite CMR remains a valid local/reference vertical slice, not evidence of a multi-node authorization coordinator or production dispatch plane.** SQLite serializes writes; WAL permits readers alongside a writer but still only one writer at a time and requires same-host shared memory. It is not a network-filesystem or distributed-consensus substitute.

## 2. ASC trust and topology

### 2.1 Separate certificate semantics

An ASC contains:
- exact ClaimIdentity, RevisionManifest hash, SCC digest, DecisionPolicy digest, requested use class, subject/tenant/domain/purpose/resource/action scope;
- signed authority snapshot references and their authority-local sequence/epoch plus consistency token;
- dependency edges between snapshots and the coordinator's validated consistent-cut statement;
- coordinator partition ID, coordinator configuration/key epoch, monotonic partition sequence, issuance and expiry bounds;
- validation build/configuration digest, result and explicit UNKNOWN/FAIL predicates;
- a unique nonce and request binding where the ASC is prepared for a particular execution.

The ASC makes a statement about a snapshot. It is **not** a capability, does not override an authority, and does not imply the evidence is scientifically adequate. Signature validity proves neither the truth of an attested declaration nor the correctness of causal identification.

### 2.2 Partitioned coordinator, not global singleton

Define a deterministic `coordination_partition_id` from the canonical authorization consistency domain, not from arbitrary user input. The domain must include all authority scopes whose changes can affect the decision. A request spanning multiple partitions must either:
- use a coordinator protocol that establishes a verifiable consistent cut across all participating partitions; or
- be rejected/deferred for consequential use.

Each partition requires:
- a single logical sequence allocated by a consensus-backed replicated state machine or an equivalent strongly consistent transactional authority;
- durable checkpoints and signed membership/configuration epochs;
- quorum rules for issuing, advancing, and recovering sequence state;
- explicit leader-term/fencing tokens so a stale leader cannot issue accepted certificates;
- key rotation and compromise recovery that cannot roll back sequence state;
- replay protection keyed by partition + sequence + certificate digest.

A coordinator outage must not cause a fallback to locally synthesized ASC, cached ALLOW, or a lower-consistency replica. U0 historical inspection may display a clearly stale certificate; U2–U4 current execution must fail closed when current authority state cannot be established.

### 2.3 Avoiding a new trust monoculture

The coordinator is trusted for snapshot assembly and ordering, not for scientific truth or unrestricted authorization. Mitigations:
- authorities sign their own snapshot claims; coordinator cannot rewrite them;
- independent verifier checks signatures, scope, epoch monotonicity, dependency relations and coordinator sequence;
- high-impact policy can require threshold signatures or independent verifier attestations;
- coordinator software/build/configuration and key epoch are pinned in the certificate;
- transparency/audit log records issuance, revocation and checkpoint roots;
- a second implementation or offline verifier can validate certificate structure and signature chains;
- compromise of coordinator key, quorum, or partition state suspends that partition; it does not silently re-root trust.

No cryptographic certificate can establish that a selection diagram is correct, no unmeasured confounding exists, or an expert attestation is true. Those remain separate scientific assumptions/reviews.

## 3. Revocation and ASC freshness

### 3.1 ASC is a snapshot, not a revocation oracle

An ASC can become stale immediately after issuance. Therefore:
- certificate expiry bounds maximum age but does not provide immediate revocation;
- revocation events are appended to the relevant authority's monotonic sequence;
- the final egress authority must compare the permit's full relevant epoch vector against current authoritative state, or against a consistency token proven to include all writes preceding the gate;
- asynchronous fan-out, cache eviction and event delivery are operational aids only;
- if the authority cannot prove freshness, high-impact egress is denied.

### 3.2 Revocation race

For each egress scope, the authority must serialize:
- `REVOKE_COMMIT`: advance the relevant epoch and close old permits;
- `EGRESS_HANDOFF_COMMIT`: validate current epochs, consume the one-time permit, and begin the controlled handoff.

The ordering has two cases:
- Revoke commits first: the old permit is rejected; no new controlled handoff may begin.
- Handoff commits first: the handoff is already in the irreversible local boundary. Revocation may stop subsequent handoffs, but cannot promise that the already handed-off bytes will not arrive later.

If the product contract requires revoke success to mean "all old-scope egress critical sections have exited", revocation must wait for the in-flight handoff count/lease set for that scope to drain or be fenced. The response must say which guarantee was achieved. A timeout yields `REVOCATION_PENDING`, not false success. Even a drained local egress path cannot prove provider-side deletion or non-receipt of bytes already handed to the network stack.

### 3.3 Epoch and clock semantics

Monotonic authority sequences, not wall-clock timestamps, determine ordering. Time is used only for bounded validity and expiry. Expiry checks require a trusted clock source with a documented uncertainty bound; if the uncertainty interval overlaps `expires_at`, deny consequential dispatch. Clock rollback, leap/synchronization fault, or loss of trusted time suspends time-sensitive permits. Never infer revocation order from timestamps alone.

## 4. Dispatch handoff protocol

### 4.1 Required topology

All provider-bound traffic must pass through one controlled egress service per route/security domain. Application workers cannot hold provider credentials or open direct provider connections. Network policy should enforce this boundary; code convention alone is insufficient.

The egress service performs:
1. Load immutable request envelope and verify payload digest.
2. Verify request state, one-time dispatch nonce, exact destination/provider route, tenant/purpose/scope, and ASC binding.
3. Obtain a fresh authoritative permit or perform a strongly consistent conditional transaction against the relevant authority state.
4. Atomically consume the nonce and record the local handoff intent with current fencing token/epoch.
5. Immediately perform the network handoff from the controlled component; no general-purpose queue, arbitrary callback, long pause, or unrelated work may intervene.
6. Record provider request ID/receipt if available. If process/network outcome is ambiguous, record `SEND_UNKNOWN` and reconcile.

The local record in step 4 is not proof of provider receipt. `DISPATCH_COMMITTED` means only that the one-use local handoff authorization was consumed. `SENT` requires evidence defined by the provider adapter (for example a successful transport write/response); `PROVIDER_ACK` requires provider-side acknowledgement. These must not be collapsed.

### 4.2 Pause, crash, and duplicate cases

| Failure point | Required result |
|---|---|
| Before permit consumption | Retry may re-evaluate from current authority state |
| Permit consumed, process crashes before network call | Mark/reconcile as handoff outcome unknown; do not mint a second permit automatically |
| Process pauses after final check | Fencing token must be checked by the egress owner at actual handoff; stale worker cannot bypass the egress service |
| Network write starts, response is lost | `SEND_UNKNOWN`; query provider by idempotency/request key if supported |
| Provider received request, local record not committed | Recover by provider receipt lookup/idempotency; otherwise quarantine for explicit duplicate-risk decision |
| Revocation races with handoff | Serialize at egress authority; document which side won; do not claim remote recall |
| Egress service loses authority connectivity | Deny new consequential handoffs; do not use stale permit/cache |
| Provider has no idempotency or receipt lookup | At-most-once attempt policy may sacrifice availability; never blindly retry a potentially disclosed/actioned request |

A lease alone is not a sufficient fence: an expired worker may resume. A monotonically increasing fencing token must be checked by the component that owns the protected resource. If the external provider does not validate that token, ADGI can fence its own egress service but cannot fence the provider itself.

### 4.3 Exactly-once boundary

Exactly-once provider execution cannot be claimed unless the provider exposes a durable idempotency contract covering the relevant operation, retention window, payload identity, and replay semantics. Otherwise the honest guarantee is:
- durable local intent;
- at-most-one automatic egress attempt for ambiguous outcomes, or an explicitly approved retry policy;
- reconciliation where provider evidence exists;
- explicit duplicate/disclosure risk where it does not.

Transactional Outbox solves atomic persistence of local state plus an event to be delivered. It does not make an arbitrary network side effect atomic with the database transaction.

## 5. SQLite and production runtime boundary

### 5.1 What current SQLite can support

The current CMR document describes an implemented SQLite vertical slice, while also documenting limitations such as incomplete bitemporal history and lack of distributed cache invalidation/coordination. SQLite can support a local single-host reference implementation for:
- Claim/Revision/manifest/outbox rows committed atomically within one database;
- deterministic state-transition logic and conditional updates;
- local inbox deduplication and recovery metadata;
- single-process or carefully coordinated same-host execution.

SQLite serializes writes. WAL improves reader/writer overlap but still has one writer at a time; WAL depends on same-host shared memory and does not work on a network filesystem. This makes SQLite suitable for reference semantics and development, not proof of horizontally scaled authority consensus, cross-region consistent cuts, or multi-node egress fencing.

### 5.2 Required production capability, without premature vendor choice

Before U3/U4 deployment, select and validate infrastructure that supplies:
- durable serializable/linearizable transactions for each authority's epoch + state + outbox mutation;
- consensus-backed coordinator sequence and leader fencing where coordination spans nodes;
- strongly consistent reads/conditional writes at Admission and Dispatch gates;
- durable unique constraints/nonce consumption and idempotent inbox;
- explicit failover, backup/restore, split-brain and disaster-recovery semantics;
- network-enforced single egress path and provider credential isolation;
- observability for authority lag, quorum health, stale permits, `SEND_UNKNOWN`, duplicate attempts and revocation drain time.

A distributed SQL database with external consistency is one possible class of solution, not a decision. A serializable database does not automatically solve the external-provider handoff problem. Do not select infrastructure based only on benchmark throughput.

### 5.3 Deployment tiers

| Tier | Permitted architecture claim |
|---|---|
| Local/reference | SQLite CMR semantics on one host; no distributed guarantee |
| Single-region service | One authoritative transactional domain plus controlled egress; explicitly bounded failover semantics |
| Multi-region/multi-authority | Consensus/consistent-cut proof, partitioned authority, tested failover and cross-region revocation semantics required |
| Consequential U3/U4 | All above plus scientific, trust, policy, human/governance and dispatch gates; no critical UNKNOWN |

## 6. New normative states and reason codes

Execution request additions:
- `REVOCATION_PENDING`: revocation accepted for processing but required drain/confirmation is incomplete.
- `HANDOFF_INTENT_COMMITTED`: one-use local egress intent durably recorded; not proof bytes were sent.
- `SEND_UNKNOWN`: network/provider outcome cannot be established.
- `PROVIDER_ACK`: provider-specific receipt evidence exists.
- `EGRESS_FENCED`: old worker/leader token is rejected at the controlled egress owner.
- `AUTHORITY_UNAVAILABLE`: authoritative freshness cannot be established.

Hard-deny / quarantine reasons:
- `DENY_ASC_STALE_OR_REVOKED`
- `DENY_COORDINATOR_TERM_STALE`
- `DENY_EPOCH_VECTOR_NOT_CURRENT`
- `DENY_EGRESS_FENCE_MISMATCH`
- `DENY_CLOCK_UNCERTAINTY`
- `DENY_PROVIDER_ROUTE_MISMATCH`
- `QUARANTINE_SEND_OUTCOME_UNKNOWN`
- `QUARANTINE_COORDINATOR_STATE_DIVERGENCE`

These states refine, rather than replace, the lifecycle in the unified state contract. They do not alter scientific status or make a failed scientific gate overrideable.

## 7. Required acceptance scenarios for the future unified implementation

1. ASC coordinator leader crashes after allocating but before publishing a sequence; no sequence rollback or duplicate accepted certificate.
2. Old coordinator leader resumes after failover; its fencing term is rejected.
3. One authority advances epoch after ASC issuance; cached ASC cannot authorize dispatch.
4. Revocation authority is unavailable; U3/U4 dispatch fails closed.
5. Revocation commits before egress handoff; old permit is rejected.
6. Egress handoff commits before revocation; system records possible in-flight disclosure and does not claim recall.
7. Revocation waits for active local handoff sections; timeout returns `REVOCATION_PENDING`.
8. Process pauses after permit validation; stale worker cannot open a direct provider connection.
9. Process crashes after handoff intent but before network write; recovery does not blindly mint a new permit.
10. Provider receives request but client times out; request becomes `SEND_UNKNOWN`.
11. Provider supports idempotency; retry with identical key/payload does not create a second operation within documented provider semantics.
12. Provider lacks idempotency/status lookup; automatic retry is denied or requires explicit duplicate-risk approval.
13. Clock uncertainty overlaps permit expiry; consequential dispatch is denied.
14. Coordinator quorum unavailable; no local fallback ASC is minted.
15. Coordinator signing key compromised; affected partition is suspended and re-rooted through a governed recovery.
16. SQLite WAL database is accessed from another host/network filesystem; deployment check rejects this topology.
17. SQLite concurrent writers contend; state transitions remain correct and retryable without assuming multi-writer throughput.
18. Database backup restored to an older epoch checkpoint; monotonic external checkpoint prevents rollback acceptance.
19. Provider route changes after evaluation; route binding mismatch invalidates the permit.
20. A batch spans coordinator partitions; no ALL_OR_NOTHING claim without a real atomic/coordinated commit.
21. An outbox event is delayed while the authority epoch has already advanced; Dispatch checks authority directly and denies stale permits.
22. A cached ALLOW survives coordinator outage; it remains unusable for current consequential dispatch.

## 8. Open decisions and ownership required before implementation

No implementation should begin until owners decide:
- coordination partition key and authority topology;
- consensus/quorum and key-management model;
- revocation response contract: block-new-handoffs vs wait-for-local-drain;
- trusted clock source and uncertainty budget by use class;
- provider adapter guarantees per route: idempotency, request lookup, cancellation, receipt and retention;
- acceptable at-most-once vs retry tradeoff for ambiguous provider outcomes;
- SQLite reference mode versus production transactional authority;
- audit retention/privacy and recovery from authority/coordinator compromise.

## 9. Research basis and evidence boundary

- SQLite documents serialized writes and its one-writer behavior; WAL allows readers alongside a writer but requires same-host shared memory and is unsuitable for network filesystems. This supports the local/reference boundary, not a claim about the exact journal mode configured by ADGI. https://sqlite.org/isolation.html https://www.sqlite.org/wal.html
- Spanner documents serializable read-write transactions and external consistency using TrueTime/commit timestamps. This illustrates what a database can guarantee inside its own transaction boundary; it does not extend atomicity to a third-party HTTP/provider request. https://docs.cloud.google.com/spanner/docs/transactions https://docs.cloud.google.com/spanner/docs/true-time-external-consistency
- The transactional outbox pattern atomically records local business state and an event for later delivery; duplicate delivery and consumer idempotency remain necessary. It does not create a distributed transaction with an arbitrary provider. https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html
- Fencing tokens must be enforced by the protected resource; a lease expiry alone cannot stop a paused stale holder from resuming. This is a general distributed-systems design constraint and must be implemented at ADGI's egress owner. (A future implementation review must select and cite a concrete fencing-token protocol/library.)
- These references support infrastructure and failure-boundary reasoning. They do not prove ADGI currently implements ASC, consensus, egress fencing, or provider-side exactly-once behavior.

---

**Freeze:** Research-only architecture decision record. No code, tests, CI, PR, merge, or deployment changes.



## Related research update — response orchestration, EFA degradation and Provider ambiguity

See [Continuous Assurance Incident Response, Orchestration and Degraded-Mode Control Contract v1](causal-transportability-continuous-assurance-incident-response-orchestration-and-degraded-mode-control-v1.md). RDM/HCR actions must serialize through the same authority/EFA ordering domain as Admission and Dispatch; automation cannot bypass controlled egress. Per-partition EFA outcomes must expose partial/unknown/unreachable states, and cross-partition atomicity cannot be simulated by sequential best effort. SEND_UNKNOWN requires Provider status reconciliation and no blind retry; accepted external requests cannot be recalled by a later fence. Lease expiry alone does not fence paused stale workers.
