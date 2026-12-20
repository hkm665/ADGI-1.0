# Causal Transportability Implementation Readiness and Normative Consistency Audit v1

**Status:** Research audit and implementation gate; not implementation approval.
**Branch:** `chatgpt/causal-transportability-spec-20261219`
**Audit basis:** Repository documents fetched from this exact branch during this audit, plus the current CMR architecture specification. This is a document/source-level audit, not a runtime test or security certification.
**Decision:** **NOT READY FOR IMPLEMENTATION FREEZE.** The architecture is substantially specified, but legacy request-state language remains in lower-level documents and several product/infrastructure decisions have no owner or accepted value.

## 1. Executive result

The causal transportability research set now covers:
- estimand, selection diagrams, identification and target-data tiers;
- point/partial identification, sensitivity and uncertainty;
- evidence provenance, dependency invalidation and governance;
- cross-source snapshot closure and SCC assurance;
- decision risk and U0–U4 use classes;
- Claim/Revision/Run/Handle identity and CMR compatibility;
- typed authority epochs, revocation, ASC, Admission and Dispatch;
- external provider handoff, ambiguity recovery and deployment boundaries.

The remaining blockers are not another missing conceptual layer. They are **normative convergence, explicit ownership, and an implementation boundary**.

### 1.1 Release decision

| Gate | Result | Reason |
|---|---|---|
| Scientific semantics | SPECIFIED WITH OPEN VALIDATION | Theoretical contracts exist; no ADGI empirical transportability validation is established |
| Evidence/SCC lifecycle | SPECIFIED, NOT IMPLEMENTED | Signatures, trust registry, revocation and enforcement remain proposed |
| Decision/use policy | SPECIFIED, NOT IMPLEMENTED | U0–U4 and hard stops lack a production policy enforcement implementation |
| Identity/epoch/snapshot | SPECIFIED, NOT IMPLEMENTED | ASC and authority topology are design proposals |
| Request lifecycle | **DOCUMENTATION CONFLICT REMAINS** | Lower-level documents still use bare `ADMITTED` and direct admission-to-send semantics |
| Runtime persistence | LOCAL VERTICAL SLICE | Current CMR is SQLite; documented production adapters/coordination are not implemented |
| External egress | **NOT IMPLEMENTED / NOT PROVEN** | Controlled egress, provider idempotency/receipt contracts and dispatch fencing are not established |
| Operational readiness | NOT READY | Owners, provider contracts, consistency topology, clock bounds, recovery and retention decisions remain open |

No code, tests, CI, merge, or deployment work is authorized or claimed by this document.

## 2. Normative document precedence

The following precedence is binding for future implementation work. A lower-level document may define its own domain, but may not contradict a higher-level cross-layer contract.

1. **This audit** records the current implementation gate and unresolved conflict register; it does not replace domain specifications.
2. `causal-transportability-unified-state-transaction-recovery-v1.md` is the cross-layer normative source for object separation, request lifecycle, transaction boundaries, retries, recovery, and state terminology.
3. `causal-transportability-epoch-revocation-admission-ordering-v1.md` is normative for epoch authorities, scope inheritance, revocation order, batch semantics, expiry and break-glass.
4. `causal-transportability-asc-dispatch-runtime-boundary-v1.md` supplements the above for coordinator partitioning, ASC trust/topology, last controlled egress, provider ambiguity and SQLite/production boundary. It cannot grant permission or weaken the unified contract.
5. `causal-transportability-state-interlock-audit-v1.md` is normative for EvaluationState/use-class compatibility and hard-gate ordering, but its legacy request-state examples are superseded by the unified contract.
6. `causal-transportability-decision-risk-policy-v1.md` is normative for estimands-to-actions separation, decision criteria, U0–U4 and non-waivable hard stops.
7. `causal-transportability-ogm-runtime-compatibility-audit-v1.md` is normative for Claim/Revision/Run/Handle identity, local CMR transaction boundaries, outbox/inbox and cache behavior, except its legacy admission-to-send sequence is superseded.
8. `causal-transportability-evidence-lifecycle-ogm-governance-v1.md` is normative for evidence provenance, dependency invalidation and operational/scientific state separation.
9. `causal-transportability-cross-source-snapshot-closure-v1.md` is normative for C0–C3 snapshot compatibility and SCC closure semantics.
10. `causal-transportability-target-data-and-sensitivity-v1.md` is normative for T0–T4 target information tiers, partial identification and sensitivity parameter semantics.
11. `causal-transportability-identification-matrix-v1.md` and `causal-transportability-framework-v1.md` provide the theory and identification foundation. Neither alone constitutes a complete executable algorithm.

If a lower-level document uses a conflicting term, the unified contract wins, but the stale text must still be corrected before an implementation specification is declared frozen. Precedence is not a substitute for clean source documents.

## 3. Confirmed residual consistency defects

### 3.1 Legacy request lifecycle remains in three documents

The current branch still contains the following incompatible wording:

| Document | Exact location observed | Residual wording | Required disposition |
|---|---|---|---|
| `causal-transportability-state-interlock-audit-v1.md` | §2, line 69 | `ADMITTED` in the request-state dimension | Replace with `ADMISSION_COMMITTED`; add separate `DISPATCH_COMMITTED` |
| same | §6, lines 156–162 | `ADMISSION_PREPARED → ADMITTED`; ADMITTED-but-not-SENT | Replace with unified lifecycle and pre-dispatch cancellation rule |
| same | §9, line 268 | "prevents ADMITTED" | Replace with "prevents ADMISSION_COMMITTED" |
| `causal-transportability-epoch-revocation-admission-ordering-v1.md` | §5, line 127 | Generic `ADMITTED` described as prior state | Retain only as explicitly deprecated historical term, not a state |
| `causal-transportability-ogm-runtime-compatibility-audit-v1.md` | §13.2, lines 356–357 | Admission Gate sets `ADMITTED`; worker then sends | Rewrite to state that Admission only queues; separate current Dispatch Fence and controlled egress are mandatory |
| same | §13.4, line 379 | Ledger lists `ADMITTED` | Replace with `ADMISSION_COMMITTED`, `DISPATCH_COMMITTED`, handoff and outcome states |
| same | §13.5, §13.6 | Tests/recommendations describe ADMITTED/SENT ordering | Update to the final unified lifecycle |

**Why this is a blocker:** a future implementer reading only the OGM audit could implement the exact stale-worker race that the unified contract prohibits. The precedence clause reduces ambiguity but does not remove contradictory source text. Before code begins, make a documentation-only cleanup commit that changes these sections and then re-fetches all three documents.

### 3.2 Execution states must remain distinct

The canonical request lifecycle is:

`PREPARED → EVALUATED → [HUMAN_PENDING → APPROVAL_COMMITTED] → ADMISSION_COMMITTED → DISPATCH_COMMITTED → SENT / SEND_UNKNOWN → COMPLETED`

Additional terminal/exception outcomes include `APPROVAL_REJECTED`, `CANCELLED`, `EXPIRED`, `QUARANTINED`, `FAILED_BEFORE_HANDOFF`, and `REVOCATION_PENDING` where its defined semantics apply.

Rules:
- Bare `ADMITTED` is forbidden in new schemas and APIs.
- `ADMISSION_COMMITTED` is not permission to send.
- `DISPATCH_COMMITTED` is a one-time local egress fence/intent, not proof of provider receipt.
- `SENT` requires adapter-defined send evidence; `PROVIDER_ACK` requires provider receipt evidence.
- `SEND_UNKNOWN` is not equivalent to failure-before-send and cannot trigger blind retry.
- No cache hit, queue visibility, human approval, ASC, or old epoch vector independently grants dispatch permission.

### 3.3 Scientific and operational states are orthogonal

Do not collapse these into one status enum:
- identification / estimation / precision / transport;
- SCC closure;
- SCC trust assurance;
- operational availability;
- decision lifecycle and U0–U4 use class;
- typed authority epoch vector / ASC consistency;
- execution request lifecycle.

In particular:
- `UNIDENTIFIED` is not `NON_TRANSPORTABLE`;
- `INSUFFICIENT_EVIDENCE` is not evidence of transport failure;
- `ACTIVE` is not authorization or dispatch permission;
- `SUPERSEDED` is not proof the historical claim was false;
- a valid signature does not establish epistemic adequacy;
- a human approval cannot override a scientific or integrity hard stop.

## 4. Canonical field and identity binding checklist

Every future implementation schema must bind the following without substituting mutable aliases such as `latest`:

### 4.1 Scientific/evidence identity
- ClaimIdentityV1: tenant, business domain, idempotency key and stable estimand/scope identity.
- Immutable Revision identity: exact RevisionManifest hash.
- Exact source-native snapshots and transitive dependency closure.
- Graph/selection-diagram set, formula AST, assumptions, mappings, measurement calibration, intervention protocol, estimator and validator build/configuration.
- Formula-term provenance, evidence lineage, attestation identity and scope.
- C0 component reproducibility, C1 dependency closure, C2 causal-time compatibility, C3 statistical/estimand compatibility.
- SCC digest and typed closure status; UNKNOWN never maps to PASS.

### 4.2 Decision identity
- Exact EvaluationState snapshot.
- DecisionPolicy digest/version and use class.
- Target population and scope.
- Action set, loss/utility function, ambiguity/identified set and decision criterion.
- Sensitivity and uncertainty representation without collapsing intervals to a point.
- Human approval identity, role/quorum, exact payload/action digest, expiry and one-time nonce when required.

### 4.3 Authorization/execution identity
- Subject and applicable group/role relation path.
- Tenant/domain/resource/claim/purpose/data-class/view/action scope.
- Complete applicable typed epoch vector and consistency proof/ASC.
- Request ID, trace/run IDs, unique admission nonce and unique dispatch nonce.
- Exact payload digest and provider route.
- Authority/coordinator partition, sequence, leader term/fencing token and validity bounds.
- Admission, dispatch, handoff, provider receipt and reconciliation evidence as separate append-only events.

## 5. Authority, transaction and failure contract checklist

Before implementation approval, each row must have a named owner and an approved decision record.

| Area | Required invariant | Owner/decision still required |
|---|---|---|
| Claim/Revision registry | Claim identity stable; revision immutable; no mutable evidence rewrite | Registry owner and retention/deletion policy |
| Epoch authorities | Each typed epoch has one authoritative write path; monotonic sequence | Authority topology and ownership map |
| Scope evaluation | Parent restrictions constrain descendants; no cross-tenant inheritance | Domain policy owner approves exact scope algebra |
| ASC | Snapshot attestation only; no bearer permission; partition sequence cannot roll back | Coordinator quorum, partition key, signing/recovery model |
| Revocation | Epoch mutation linearizes before success response; stale permits fail closed | Product owner chooses block-new vs drain-before-success semantics |
| Admission | Atomic current-vector comparison + one-time nonce consumption | Admission authority and transaction store |
| Dispatch | Last controlled egress validates current epochs and consumes one-time dispatch permit | Egress owner; network policy prevents bypass |
| External provider | Idempotency, receipt lookup, cancellation and retention semantics documented per route | Provider integration owner |
| SEND_UNKNOWN | No blind retry without verified provider idempotency/receipt evidence | Risk owner approves at-most-once vs retry tradeoff |
| Batch | ALL_OR_NOTHING only with genuine atomic/coordinated commit; otherwise independent item states | Product owner selects batch semantics/limits |
| Break-glass | Narrow scope, quorum, expiry, audit; cannot bypass hard stops | Security/governance owner defines incident classes/quorum |
| Clock | Monotonic sequence for order; trusted time only for expiry with uncertainty bounds | SRE/security define time source and bounds |
| Outbox/inbox | Authority-local atomic write; at-least-once delivery; idempotent consumer; gap quarantine | Platform owner defines replay/checkpoint operations |
| Cache | Never an authorization authority; version-pinned data only | Runtime owner defines invalidation and recovery |
| Disaster recovery | Restored checkpoints cannot roll authority sequence backward | SRE owns backup/restore and split-brain procedure |
| Privacy/audit | Minimal payload retention; immutable event metadata subject to lawful deletion policy | Privacy/legal/security retention decision |

## 6. CMR implementation truth table

The current `docs/architecture/causal-memory-runtime-v1.md` explicitly describes an implemented SQLite vertical slice, not the proposed distributed causal-transportability control plane.

### 6.1 Documented as implemented or present in the local vertical slice
- SQLite-backed memory entities and typed causal/evidence edges.
- Version-pinned local records and local transactional operations.
- Valid-time filtering plus recorded-at timestamp (not full bitemporal reconstruction).
- Local bounded cache layers and local retrieval/materialization behavior.
- NLP-side integration paths described in the architecture document.

These are source/document inventory statements. They are not revalidated test results in this audit.

### 6.2 Explicitly not implemented or not proven
- Full transaction-time / `knowledge_as_of` reconstruction.
- PostgreSQL/RLS and Redis production storage adapters.
- Distributed cache invalidation/coordination.
- Atomic cross-store conversation+memory commit.
- External actor/role mutation authorization for arbitrary callers.
- Production policy decision/enforcement service for U0–U4.
- SCC signing, trust registry, attestation verification and revocation service.
- ASC coordinator, quorum/consistent-cut verification and rollback-safe sequence service.
- Distributed epoch authority and atomic Admission/Dispatch enforcement.
- Network-enforced controlled egress and provider-specific idempotency/receipt/cancellation adapters.
- Production multi-node, multi-region failover and disaster-recovery guarantees.

Do not label any of the above implemented because a research document specifies it.

### 6.3 SQLite boundary

SQLite's transaction guarantees apply inside its own database transaction. In WAL mode, readers and a writer can overlap, but there is still only one writer and WAL requires same-host shared memory; it is not a multi-node coordination protocol or a network-filesystem solution. Therefore:
- keep SQLite as the local/reference CMR implementation where appropriate;
- do not retrofit a distributed authority claim onto local locks;
- select production transactional/consensus infrastructure only after authority topology and failure semantics are approved;
- remember that even a strongly consistent database transaction cannot make an arbitrary provider network call atomic with that transaction.

## 7. Unified implementation-readiness checklist

The implementation phase is blocked until every P0 item is resolved.

### P0 — normative blockers
- [ ] Rewrite legacy `ADMITTED` references in State Interlock and OGM Runtime Compatibility documents.
- [ ] Replace generic admission-to-send descriptions with separate Admission, Dispatch and provider outcome semantics.
- [ ] Re-fetch all normative documents and run a terminology/state-reference audit on the exact frozen commit.
- [ ] Publish one canonical schema/field dictionary for Claim, RevisionManifest, SCC, EvaluationState, DecisionRecord, EpochVector, ASC, Approval, ExecutionRequest and event envelopes.
- [ ] Assign owners for every authority, scope algebra, coordinator, egress and provider route.
- [ ] Approve explicit revocation response guarantee (block-new-handoff vs drain).
- [ ] Approve provider-specific SEND_UNKNOWN recovery and retry policy.

### P1 — implementation design closure
- [ ] Define canonical JSON/CBOR serialization, digest algorithms, signature envelope and schema evolution/compatibility rules.
- [ ] Define ASC partition key, quorum, leader fencing, checkpoint and compromise recovery.
- [ ] Define epoch vector completeness and consistent-cut validation protocol.
- [ ] Define exact transaction boundaries, isolation/conditional-write requirements and uniqueness constraints.
- [ ] Define event sequence gap recovery, inbox deduplication, quarantine and replay.
- [ ] Define batch atomicity limits and partial completion reporting.
- [ ] Define break-glass incident classes, quorum, expiry and after-action review.
- [ ] Define clock uncertainty bounds and fail-closed behavior.
- [ ] Define audit privacy, payload minimization, retention, deletion and forensic access.
- [ ] Define SQLite reference-mode compatibility and production migration boundary.

### P2 — unified verification plan (run once after implementation)
- [ ] Static schema/enum/reference consistency checks across all specifications and code.
- [ ] Scientific algorithm tests: identification, partial identification, sensitivity, support and target-data tiers.
- [ ] Evidence/SCC tests: digest tampering, signature/authority mismatch, revocation, replay, stale validator and dependency closure.
- [ ] Snapshot tests: C0–C3, staggered windows, cross-source leakage, shared upstream dependencies and UNKNOWN handling.
- [ ] Decision tests: U0–U4 matrix, hard-stop non-overridability, interval propagation and policy mismatch.
- [ ] Concurrency/fault tests: epoch update vs admission, revocation vs dispatch, stale leader, pause/resume, crash at every durable boundary.
- [ ] Outbox/inbox tests: duplicate, reorder, gap, replay, poison event, checkpoint rollback and idempotent recovery.
- [ ] Egress/provider tests: route mismatch, timeout after send, provider idempotency, receipt lookup, no-idempotency at-most-once behavior.
- [ ] Batch/break-glass tests: partial revocation, membership snapshot mutation, nonce replay, expiry and quorum.
- [ ] CMR compatibility tests: local SQLite behavior separated from production adapters.
- [ ] Run all required suites against one exact commit SHA; report local results separately from GitHub Actions and bind workflow IDs/artifacts to that same SHA.

## 8. Suggested one-time implementation sequence

After P0 decisions and document cleanup:
1. Freeze canonical schemas and state/field dictionaries.
2. Implement deterministic scientific compiler core separately from governance and dispatch.
3. Implement immutable evidence/revision registry and dependency invalidation.
4. Implement SCC attestation/verifier and revocation registry.
5. Implement decision policy evaluation and non-waivable hard stops.
6. Implement typed epoch authorities and consistent snapshot/ASC protocol.
7. Implement Admission/Dispatch state machine and controlled egress adapter.
8. Add provider-specific idempotency/receipt reconciliation.
9. Add production persistence/adapters and disaster recovery.
10. Run the unified verification plan once against the integrated commit; fix failures by root cause rather than repeating unchanged suites.

Do not start at step 7 before the evidence and policy objects it enforces have stable schemas. Do not treat successful local tests as proof of distributed or provider-side guarantees.

## 9. Research references and evidence boundary

- SQLite documents serializable transactions within the database and serializes writes; WAL permits readers alongside a writer but retains a single writer and same-host shared-memory constraints. https://www.sqlite.org/transactional.html https://www.sqlite.org/isolation.html https://www.sqlite.org/wal.html
- Spanner documentation describes serializable, externally consistent transactions within its database service. It does not create an atomic transaction with an arbitrary external provider. https://docs.cloud.google.com/spanner/docs/transactions
- The transactional outbox pattern atomically records local business state and an event for later delivery; duplicate delivery still requires idempotent consumers. It does not imply exactly-once external side effects. https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/transactional-outbox.html
- These references inform design boundaries only. They do not prove ADGI's proposed coordinator, SCC, epochs, Admission/Dispatch fences or provider adapters are implemented or secure.

## 17. Additional P0 dependency: common control-plane compromise

The [Common-Dependency Compromise: Identity, Build and Time Trust Contract v1](causal-transportability-common-dependency-identity-build-time-compromise-v1.md) adds an unresolved P0 dependency layer: identity-provider/federation and privileged-access independence, independent verifier build provenance, trusted-time source diversity/uncertainty bounds, transitive dependency inventory and Common Dependency Incident impact closure. Until owners identify and validate these shared control planes, RA/witness quorum independence and historical chronology cannot be treated as established. This is a research dependency, not an implemented control.

## 18. Additional P0 dependency: clean-room reconstitution

[Clean-Room Trust Reconstitution and Contamination-Free Bootstrap Protocol v1](causal-transportability-clean-room-trust-reconstitution-bootstrap-v1.md) adds a separate P0 closure requirement after common-dependency containment: independently authenticated bootstrap anchors; contamination-graph closure; identity and role re-proofing; trusted source baseline; independent builder and validator reconstruction; bounded time-generation/chronology; explicit old/new state reconciliation; client trust pinning; and scoped EFA barrier resolution. Merely rotating keys/providers or producing matching reproducible artifacts is insufficient. Until the bootstrap constitution, source baseline, verifier independence and time uncertainty policies have named owners and evidence, no global recovery or implementation-freeze claim is permitted.

## 16. Additional P0 dependency: independent trust recovery

The follow-on [Recovery Quorum, Collusion Resistance and Witness Intersection Contract v1](causal-transportability-recovery-quorum-collusion-witness-intersection-v1.md) further identifies unresolved P0 decisions: the assumed Byzantine/collusion bound, RA and witness thresholds, independence/failure-domain graph, external constitutional authority, witness gossip connectivity and split-view detection SLO. A numeric quorum must not be selected until the owner defines these assumptions.

The subsequent [Independent Trust Recovery and Root Compromise Protocol v1](causal-transportability-independent-trust-recovery-root-compromise-v1.md) adds an unresolved P0 dependency: independent Recovery Authority custody and bootstrap, routine-versus-emergency root rotation, witness quorum/split-view detection, and historical evidence adjudication. This expands the owner-decision set; it does not change the audit disposition.

---

**Final audit disposition:** The research architecture is broad enough to move toward a bounded implementation design, but the repository is **not yet at implementation-freeze readiness**. The first concrete cleanup is to remove the remaining legacy request lifecycle from the lower-level specifications, then assign owners and close the P0 decisions. No code, tests, CI, merge, or deployment was performed by this audit.

## 19. Additional P0 dependency: evidence migration and lineage closure

The [Evidence Lineage, Migration Quarantine and Closure Proof Contract v1](causal-transportability-evidence-lineage-migration-quarantine-closure-v1.md) adds a separate P0 closure requirement for any post-incident data/evidence migration: an independently reconciled inventory-of-inventories; authenticated bounded export manifests; per-partition coverage; quarantine-only import; typed lineage/taint propagation; claim-specific revalidation or re-derivation; and a signed scoped activation gate. Merkle roots and matching hashes prove consistency of a declared set, not completeness of the source universe. Until inventory authorities, ELC assurance levels, retention/export guarantees and quarantine/activation owners are selected and evidenced, migrated content cannot be treated as current trusted evidence and implementation-freeze readiness remains NOT READY.

## 20. Additional P0 dependency: cross-generation late-event continuity

The [Cross-Generation Revocation, Late Evidence and Lineage Continuity Contract v1](causal-transportability-cross-generation-revocation-late-evidence-lineage-v1.md) adds a P0 dependency after scoped recovery: current-generation bridge ownership and issuer acceptance rules; replay/checkpoint retention; late-event impact closure; restore-safe deletion tombstones; jurisdiction-specific erasure/retention policy; and current PA/TED/ICP/EFA enforcement. Without these owners and evidence, retired-generation assertions remain historical candidates, restored data with incomplete tombstone history remain quarantined, and no global lineage-continuity or implementation-freeze claim is permitted.


## 21. Additional P0 dependency: cross-authority conflict resolution and evidence reconciliation

The [Cross-Authority Conflict Resolution and Evidence Reconciliation Contract v1](causal-transportability-cross-authority-conflict-resolution-and-evidence-reconciliation-v1.md) adds a P0 dependency for concurrent and late cross-generation events: no global last-write-wins or majority truth; canonical scope partitioning before authority precedence; immutable per-partition Conflict Ledger; source-independence/common-mode analysis; claim-specific statistical reconciliation; and erasure/legal-hold interlock with jurisdictional owner decisions. Until authority precedence, scope partitioning, conflict review, statistical combination rules, legal escalation and per-recipient deletion/retention responsibilities are selected and evidenced, affected consequential uses remain NOT READY. This contract is research-only and does not change the overall NOT READY FOR IMPLEMENTATION FREEZE status.


## 22. Additional P0 dependency: verifiable conflict completeness and anti-manipulation

The [Conflict Verifiability and Anti-Manipulation Proof Contract v1](causal-transportability-conflict-verifiability-and-anti-manipulation-proof-contract-v1.md) adds P0 requirements for bounded source-inventory closure (SICP), event enumeration completeness (ECP), scope partition coverage/disjointness (SPP), precedence-registry anti-rollback (PRP), typed reviewer/source independence (DIP), review integrity (RIP), append-only ledger consistency (LCP), and scientific reproducibility/anti-p-hacking (RVP). These proofs are bounded by declared authenticated inventories and query semantics; they cannot prove the declared inventory is the entire real-world universe. Until inventory owners, independent reconciliation, query/proof formats, scope solver, registry governance, reviewer independence, witness/gossip and use-tier thresholds are selected and evidenced, affected consequential uses remain NOT READY. This is research-only and does not change overall NOT READY FOR IMPLEMENTATION FREEZE status.


## 23. Additional P0 dependency: long-term proof preservation, crypto agility and erasure

The [Long-Term Proof Preservation, Cryptographic Agility and Erasure Contract v1](causal-transportability-long-term-proof-preservation-crypto-agility-and-erasure-v1.md) adds P0 dependencies for cryptographic inventory and algorithm transition policy (ATPM), immutable evidence preservation (EPM), archive renewal (ARR), historical validation decisions (HVD), TSA/witness freshness and independence, schema/canonicalization migration, key-compromise interval adjudication, and erasure-aware retention of payload/metadata/validation material. A renewed archive does not prove original truth or current authority; deletion may make reproduction unavailable and must be reflected in Claim epistemic status. Until algorithm governance, renewal cadence, historical PoE rules, schema migration, lawful retention/deletion, recipient acknowledgement and U0–U4 thresholds are selected and evidenced, affected consequential uses remain NOT READY. This is research-only and does not change overall NOT READY FOR IMPLEMENTATION FREEZE status.


## 24. Additional P0 dependency: cross-verifier semantic consistency

The [Cross-Verifier Semantic Consistency and Reproducible Validation Contract v1](causal-transportability-cross-verifier-semantic-consistency-and-reproducible-validation-v1.md) adds P0 dependencies for normative VPM governance, canonicalization/parser determinism, independent verifier diversity and shared-dependency analysis, reviewed test vectors, deterministic/numerical replay rules, schema semantic migration, historical/current policy separation and append-only VDR adjudication. Cryptographic PASS is not semantic PASS; verifier agreement is not proof of correctness; erased payloads cannot be replayed from commitments. Until VPM ownership, independent verifier criteria, test corpus governance, numeric tolerances, migration classes and U0–U4 thresholds are selected and evidenced, affected consequential uses remain NOT READY. This research-only addition does not change overall NOT READY FOR IMPLEMENTATION FREEZE status.


## 25. Additional P0 dependency: validation specification governance and anti-rollback

The [Validation Specification Governance and Anti-Rollback Contract v1](causal-transportability-validation-specification-governance-and-anti-rollback-v1.md) adds P0 dependencies for governance charter/mandates, typed change classification C0–C5, proposer/reviewer/approval/release separation, test-corpus stewardship, immutable NCP records, transparency and anti-rollback anchors, verifier-pinned activation, partitioned rollout, emergency containment/expiry, historical interpretation and governance-compromise recovery. Approval is not activation; a witness checkpoint is not semantic authority; emergency changes cannot relax consequential acceptance. Until role mandates, quorum independence, registry/witness topology, activation coverage, expiry/ratification and U0–U4 gates are selected and evidenced, affected consequential uses remain NOT READY. This research-only addition does not change overall NOT READY FOR IMPLEMENTATION FREEZE status.


## 26. Additional P0 dependency: verifier runtime conformance and fleet adoption

The [Verifier Runtime Conformance and Adoption Proof Contract v1](causal-transportability-verifier-runtime-conformance-and-adoption-proof-v1.md) adds P0 dependencies for exact RCT tuple binding, attestation technology and freshness, atomic profile activation, runtime configuration/plugin closure, cache and offline behavior, worker-specific execution admission, fleet inventory completeness, partitioned rollout, quarantine and reactivation. Approved/published profiles do not prove deployed/loaded/executing conformance. Until attestation boundaries, inventory authorities, execution fencing, offline policy and U0–U4 gates are selected and evidenced, affected consequential uses remain NOT READY. This research-only addition does not change overall NOT READY FOR IMPLEMENTATION FREEZE status.


## 27. Additional P0 dependency: remote-attestation trust and measurement coverage

The [Remote Attestation Trust-Chain and Measurement-Coverage Contract v1](causal-transportability-remote-attestation-trust-chain-and-measurement-coverage-v1.md) adds P0 dependencies for the RATS role map, Attestation Trust Graph, MCM measurement coverage, hardware/firmware and collector trust, Endorsement/RVPkg/APE governance, RATS Verifier and Relying Party independence, compromise taxonomy, recovery and U0–U4 appraisal gates. A valid quote is not proof of complete measurement; an Attestation Result is not an authorization token. Until these trust and coverage boundaries are selected, independently reviewed and operationally evidenced, affected consequential uses remain NOT READY. This research-only addition does not change overall NOT READY FOR IMPLEMENTATION FREEZE status.


## 28. Additional P0 dependency: independent appraisal and verifier disagreement

The [Independent Appraisal and Verifier Disagreement Resolution Contract v1](causal-transportability-independent-appraisal-and-verifier-disagreement-resolution-v1.md) adds P0 decisions for IAP stage traces, IDM dependency cut sets, threat-specific appraiser independence, RVPkg/APE governance, independent challenge corpus, VDR no-majority resolution, relying-party scope binding, timeout/offline behavior and historical re-appraisal. Multiple verifiers with shared policy/reference/build/control dependencies cannot be counted as independent. This research-only addition does not change overall NOT READY FOR IMPLEMENTATION FREEZE status.


## Related research update — verifier appraisal supply-chain poisoning

New research dependency: [Verifier Appraisal Supply-Chain Poisoning and Reference-Value Revalidation](causal-transportability-verifier-appraisal-supply-chain-poisoning-and-reference-value-revalidation-v1.md). Implementation readiness must additionally account for RVR/APR immutable generations, independent reconstruction, supply-chain dependency closure, anti-rollback/freeze, PIR/HRAR, and historical re-appraisal. This addition does not change the audit decision: NOT READY FOR IMPLEMENTATION FREEZE.


## Related research update — vulnerability intelligence and revocation feeds

New research dependency: [Vulnerability Intelligence and Revocation Feed Independence](causal-transportability-vulnerability-intelligence-revocation-feed-independence-and-late-evidence-v1.md). Readiness must account for field-level source authority/provenance, lineage-aware feed independence, signed snapshot/completeness/freshness, product applicability, TCB/revocation semantics, late-evidence HIRA and TED/ICP/EFA enforcement integration. This addition does not change the decision: NOT READY FOR IMPLEMENTATION FREEZE.


## Related research update — asset identity and runtime exposure proof

New research dependency: [Asset Identity, SBOM/VEX/CSAF Correlation and Runtime Exposure Proof](causal-transportability-asset-identity-sbom-vex-csaf-runtime-exposure-proof-v1.md). Readiness must account for AIR identity generations, inventory-of-inventories and bounded enumeration, immutable artifact-to-SBOM binding, typed component identifiers and cross-format semantic preservation, VEX/CSAF authority and scope, runtime-loaded/reachable component evidence, sensor coverage/freshness, and per-asset effective-remediation receipts. No asset-level NOT_AFFECTED or fleet remediation COMPLETE conclusion is permitted from missing records, mutable tags, stale telemetry, package installation alone or an incomplete inventory. This is a research dependency only; the decision remains NOT READY FOR IMPLEMENTATION FREEZE.

## Related research update — runtime sensor integrity and measurement coverage

New research dependency: [Runtime Sensor Evidence Integrity, Coverage and Multi-Source Independence](causal-transportability-runtime-sensor-evidence-integrity-coverage-and-independence-v1.md). Readiness must account for SIR sensor generations, SRER execution binding, MCM multidimensional coverage, CPM collection-path dependencies, CCR sequence/loss accounting, SCIR compromise impact closure, OIM source independence and NOP bounded negative observations. A signed report, fresh nonce, green sensor health, gateway ACK or lack of records is not sufficient proof of complete runtime coverage or absence. This is a research dependency only; NOT READY FOR IMPLEMENTATION FREEZE remains unchanged.

## Related research update — end-to-end evidence custody and cross-system consistency

New research dependency: [End-to-End Evidence Custody, Receipts, Cross-System Consistency and Audit](causal-transportability-end-to-end-evidence-custody-receipts-cross-system-consistency-and-audit-v1.md). Readiness must account for EOI identity/generation and canonicalization, ETM evidence manifests, ESR stage receipts, EHR bilateral handoffs, CSRR reconciliation, ECCP custody closure, C4 causal consistent cuts, ACR/WOR anti-equivocation checkpoints, transformation loss semantics, bounded non-repudiation and CEDR dispute handling. Local ACKs, signatures, timestamp order or a global digest cannot substitute for end-to-end custody and completeness. Research dependency only; NOT READY FOR IMPLEMENTATION FREEZE remains unchanged.

## Related research update — evidence-chain incident containment and reconstruction

New research dependency: [Evidence Chain Incident Containment, Reconstruction and Historical Re-Appraisal](causal-transportability-evidence-chain-incident-containment-reconstruction-and-historical-reappraisal-v1.md). Readiness must account for ECIM incident scope, EQD typed quarantine, RBM inventory/impact closure, CRR clean bootstrap, ECRR new-generation reconstruction, HERR per-object historical re-appraisal, RAC partitioned activation, late evidence, residual unknowns and re-quarantine monitoring. Service restoration or key rotation alone cannot establish evidence recovery. Research dependency only; NOT READY FOR IMPLEMENTATION FREEZE remains unchanged.

## Related research update — post-recovery continuous assurance

See [Post-Recovery Continuous Assurance, Drift Detection and Re-Quarantine](causal-transportability-post-recovery-continuous-assurance-drift-detection-and-requarantine-v1.md). RAC is only a scoped activation-time decision; ongoing eligibility requires AP-bound PRAP/CAO/AER, drift classification, freshness/freeze detection, fleet adoption and monitor independence. Re-quarantine must use typed authority and EFA ordering; monitoring alerts and SLOs are not enforcement proofs.


## P0 readiness extension — continuous-assurance governance and audit integrity

See [Continuous Assurance Governance, Monitor Integrity, Independent Audit and Accountability Contract v1](causal-transportability-continuous-assurance-governance-monitor-integrity-independent-audit-and-accountability-v1.md). Add mandatory P0 gates for: (1) MTP/RCT-bound monitor identity, build, runtime, privilege, source and dependency graph; (2) MCR bounded inventory, expected denominator, sampling, exclusions and negative-observation semantics; (3) MPR base-rate-aware calibration, independent ground truth, delayed labels, confidence intervals and blind corpus governance; (4) MIR monitor compromise, silence/freeze, alert suppression and impact enumeration; (5) common-dependency independence analysis for monitor, auditor, witness, identity, KMS, build, time and cloud domains; (6) NCP-governed PRAP/threshold/detector/corpus changes with approval invalidation and anti-rollback; (7) incompatible-role constraints, RACI, recusal, emergency controls and after-action review; (8) AAP auditor mandate/competence/independence proof; (9) AWP raw evidence acquisition, reproducibility, independent calculations and sample limitations; (10) AFR/RMR finding, dispute, appeal and independent remediation verification; (11) DAP append-only decision provenance, dissent, witness and chronology uncertainty; (12) CAA safe challenge/whistleblower channel and anti-retaliation; (13) privacy/erasure/legal-hold and reproduction-unavailable behavior; and (14) explicit alert-to-authority-to-EFA protocol. A monitor health dashboard, audit report, ticket, queue ACK or human approval must never substitute for EFA fence receipt. **Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.** Research-only; no implementation or tests claimed.



## P0 readiness extension — incident response orchestration and degraded-mode control

See [Continuous Assurance Incident Response, Orchestration and Degraded-Mode Control Contract v1](causal-transportability-continuous-assurance-incident-response-orchestration-and-degraded-mode-control-v1.md). Add P0 gates for: immutable source-event preservation and bounded correlation; alert-storm/backpressure/loss-range accounting; AP-scoped impact closure and duplicate-lineage detection; vector severity with separate action authority; role-based escalation and acknowledgement semantics; exact-digest human approval and invalidation; automation capability boundaries and shared human/automation ordering; per-partition EFA commit/pending/unknown/failed/unreachable outcomes; explicit partial containment and cross-partition atomicity-unavailable handling; stable idempotency domains and timeout reconciliation; controlled egress and stale-worker fencing; Provider SEND_UNKNOWN/status/cancellation/compensation; late evidence/reopen and closure-with-residuals; SLO denominator integrity; incident audit, privacy and challenge; adversarial drills for queue loss, alert storms, partial EFA outage, race conditions and common-anchor compromise. **Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.** Research-only; no implementation or tests claimed.


## Readiness audit update — exercise integrity, fault injection and replayable validation

New normative research dependency: [Continuous Assurance Exercise Integrity, Fault Injection and Replayable Validation Contract v1](causal-transportability-continuous-assurance-exercise-integrity-fault-injection-and-replayable-validation-v1.md), commit 5f24b9dbb1988169218f578c4626ad93eb039851.

Additional P0 blockers before implementation freeze:
- No approved exercise/production identity and authority isolation design, nor independently verified EFA rejection of exercise principals/event types.
- No canonical schemas and lifecycle/identity rules for EPM, SPM, TGM, ICR, OVR, RPR, EDR, ESR, ECR and AERX.
- No bounded target inventory closure for autoscaling/ephemeral workers, nor per-target stop/cessation receipt protocol.
- No independent kill-switch architecture, delayed-command cancellation contract or injector timeout/idempotency reconciliation.
- No proven provenance firewall preventing synthetic/injected/replayed/masked records from silently entering production event streams, detector training, causal Claims or decision policies.
- No replay engine/oracle governance, reproducibility profile, nondeterminism policy or independent reproduction protocol.
- No fixed denominator/missingness/censoring/clock-uncertainty methodology for response and exercise metrics.
- No integrated disaster-recovery exercise proving custody, tombstone, trust-root, EFA and Claim-specific re-appraisal restoration.
- No independent audit access/coverage contract for raw, rejected, excluded and late records.
- No production-drill authorization boundary, privacy controls or exercise-controller compromise recovery plan.

These are specification gaps, not evidence that the components are implemented. The audit decision remains **NOT READY FOR IMPLEMENTATION FREEZE**. This update is document-level only; no tests, CI, production drill or security certification are claimed.


## Experimental implementation update — CT-EXP-001 (2026-12-20)

A first controlled experiment has now been implemented and executed on branch `chatgpt/causal-transportability-experiment-20261220`:
- Protocol: `experiments/causal_transportability/EXPERIMENT_PROTOCOL.md` (preregistered before formal seed 20261221 run).
- Runner: `experiments/causal_transportability/run_transportability_experiment.py`.
- Focused tests: `tests/test_causal_transportability_experiment.py` — local result 3 passed; no CI claim.
- Code commit: `83c1790589b9b03d438c5e0f6a91af1fcdae10dc`.
- Results: `docs/research/causal-transportability-experiment-001-results-v1.md`; aggregate JSON: `artifacts/causal_transportability/ct_exp_001_summary.json`.

The narrow T1 standardization case passed the frozen criteria (bias +0.0039; RMSE 0.0467; 95% interval coverage 94%). Hidden effect modification generated a large unidentifiable transport failure (bias −0.2403; coverage 0%), and exact structural support violation was rejected in all 200 replicates. This is meaningful experimental evidence for one estimator path and two boundary behaviors, not implementation readiness.

Remaining P0/P1 experimental gaps include near-positivity and finite-sample overlap; measurement error/misclassification in effect modifiers; source/target confounding; estimator comparisons (standardization, inverse-odds weighting, doubly robust); graph/selection-diagram identification; multiple complementary sources; partial identification and sensitivity calibration; realistic missingness/censoring; and independent reproduction. No production transport compiler, trust/enforcement runtime, external validation or CI result is established. **Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.**


## Experimental implementation update — CT-EXP-002 (2026-12-20)

A second four-scenario estimator-comparison experiment has been added on branch `chatgpt/causal-transportability-exp002-20261220`:
- Protocol: `experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP002.md`.
- Runner: `experiments/causal_transportability/run_estimator_comparison_exp002.py`.
- Runner commit: `127e57f9abf1ceff784a786cf4ee58d4dd91c674`.
- Results report: `docs/research/causal-transportability-experiment-002-results-v1.md`.
- Aggregate artifact: `artifacts/causal_transportability/ct_exp_002_summary.json`.
- Local py_compile passed; focused unittest 3 passed; GitHub Actions was not run.

Findings: moderate-shift criteria passed for all three estimators; severe-shift ESS gate abstained in 70%; severe-shift/small-source abstained in 100%; measurement error left ESS apparently healthy while producing bias and undercoverage. This adds P0/P1 implementation requirements: independently validate measurement mappings/calibration; treat overlap and measurement validity as separate gates; preserve ESS/weight tails/interval width; calibrate use-tier-specific abstention; improve cross-fitting and heavy-tail variance estimation.

**Reproducibility caveat:** the local execution copy SHA-256 differs from the fetched repository runner SHA-256. The estimator equations match, but byte-for-byte source-to-run binding has not been verified. This is an open P0 reproducibility defect requiring exact-checkout rerun before implementation freeze. The audit remains **NOT READY FOR IMPLEMENTATION FREEZE**. No production or CI claim is made.


## Experimental implementation update — CT-EXP-003

CT-EXP-003 adds a formal comparison of untruncated inverse-odds weights and caps 10/25/50 in three known-truth scenarios (200 replicates each). Results report bias, RMSE, nominal interval coverage, interval width, raw/capped ESS and maximum weight. Cap=10 improved severe-shift RMSE but introduced bias. In the small-source scenario cap=10 made median capped ESS exceed 100 while raw ESS stayed at 26.4; raw-ESS abstention remained 100%. This establishes a critical invariant: **the overlap gate is evaluated on raw weights before mitigation; capped ESS cannot clear the gate.**

- Protocol: `experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP003.md`.
- Runner: `experiments/causal_transportability/run_weight_policy_exp003.py`.
- Runner commit: `5d543593452ddd8f20e0b9720fc6a27a6c6fb571`.
- Exact source binding: verified; local git blob hash and fetched GitHub blob SHA both equal `5b675cd234b2f980270fb5d2ba7a4aff6c7dbd51`.
- Local py_compile passed; focused unittest 2 passed; GitHub Actions was not run.

This does not resolve the earlier CT-EXP-002 source binding discrepancy; that experiment remains explicitly caveated until rerun from an exact fetched checkout. Overall readiness remains **NOT READY FOR IMPLEMENTATION FREEZE**.


## Cloud experiment update — CT-EXP-004 and EXP-002 replay (2026-12-20)

The user requested that code, protocols and experiments be written and executed directly in the Get Hope cloud workspace. This stage uses the GitHub repository branch plus a branch-scoped GitHub Actions runner; the code and protocol are committed to the branch, execution occurs on the cloud runner, and full replicate-level JSON is retained as a workflow artifact.

### CT-EXP-004
- Branch: `chatgpt/causal-transportability-exp004-20261220`.
- Runner: `experiments/causal_transportability/run_measurement_simex_exp004.py`.
- Protocol: `experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP004.md`.
- Results: `docs/research/causal-transportability-experiment-004-results-v1.md`.
- Cloud run: 50541483424, conclusion SUCCESS; artifact 17331326533.
- Exact source binding: verified; fetched Git blob `7d2e0c676533d402e67ec75635c2477f87d7822e`.
- Python 3.12.16 / NumPy 2.5.5; py_compile passed; focused tests 3 passed; formal run 100 replicates × 9 cells completed.
- SIMEX reduced absolute bias in all cells but validation-SIMEX reduced RMSE in only 2/6 validation cells. The preregistered RMSE criterion was not met; measurement correction is not a free performance improvement.

### CT-EXP-002 exact-checkout replay
The same cloud workflow fetched the historical EXP-002 branch at commit `b9afb1a7e0995dd233c7ce04c2feedf0b7422f89`, verified runner blob SHA `083b1bd67f897b8484ba1848cf2cf16bd53b679e`, and reran the original 200-replicate experiment with the frozen seed. Aggregate results reproduced the previously published summary to floating-point precision. This closes the earlier local execution-copy/source-byte mismatch for EXP-002. Provenance is stored in `artifacts/causal_transportability/ct_exp_002_exact_checkout_replay.json`; full run JSON is in cloud artifact 17331326533.

**Remaining readiness gaps:** SIMEX variance/interval coverage, nonclassical and domain-differential measurement error, validation-sample representativeness, cross-fitting, heavy-tail robust variance, empirical external validation, and production policy calibration remain untested. Readiness remains **NOT READY FOR IMPLEMENTATION FREEZE**. GitHub Actions passed for this isolated experiment workflow; this is not a full-repository CI or production certification.


## Cloud experiment update — CT-EXP-005 (2026-12-20)

- Branch: `chatgpt/causal-transportability-exp005-20261220`.
- Runner: `experiments/causal_transportability/run_crossfit_inference_exp005.py`; exact runner blob `830802c205b5b96e8010d9b512d334f1f6f53d9d` verified by cloud runner; executed commit `f23699651c8b854b0e27711e47f4ced849081cfe`.
- Protocol: `experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP005.md`.
- Corrected final cloud run: 50542225399, SUCCESS; artifact 17331342740; 100 replicates × 3 scenarios, 60 bootstrap resamples each; Python 3.12.16 / NumPy 2.5.5.
- Corrected final-run py_compile and all four focused tests passed, including the duplicate-unit fold-invariant test.
- Moderate shift: cross-fit normal IF and corrected bootstrap coverage 94% each.
- Severe shift: cross-fit normal IF coverage 68%, corrected bootstrap coverage 95%, bootstrap mean interval width 6.26.
- Severe small-source: cross-fit normal IF coverage 45%, corrected bootstrap coverage 97%, bootstrap mean interval width 14.89.
- Raw ESS<100 in 98% and 100% of the two severe scenarios. The benchmark overlap gate requires abstention in those runs; bootstrap does not clear it.
- Cross-fitting increased RMSE versus in-sample nuisance fitting under severe shift; no general cross-fit superiority claim is justified.
- **Bootstrap implementation correction:** the first run 50542040960 is invalidated for bootstrap coverage because duplicate copies of a resampled source unit could cross training/held-out folds. Corrected code groups copies by original row ID; first artifact retained for audit only.

Remaining gaps include learned density-ratio uncertainty, confounding, higher-dimensional and non-Beta shifts, alternative robust variance estimators, larger Monte Carlo precision, and empirical external validation. Readiness remains **NOT READY FOR IMPLEMENTATION FREEZE**. This experiment is synthetic and not a production certification.


## CT-EXP-006 experiment status (2026-12-20)

A new isolated branch, `chatgpt/causal-transportability-exp006-20261220`, contains the frozen learned-density-ratio experiment protocol, runner, focused tests and a branch-scoped GitHub Actions workflow. The design includes a correctly specified Beta log-ratio classifier, a deliberately misspecified linear classifier, in-sample/cross-fitted variants, full-pipeline bootstrap refitting and duplicate-bootstrap-unit fold isolation. The cloud workflow has been created; **this audit does not yet record a successful final run or any CT-EXP-006 scientific findings**. Implementation readiness therefore remains **NOT READY FOR IMPLEMENTATION FREEZE**. Oracle-ratio limitations in CT-EXP-005 are not considered closed until the exact runner revision completes and its artifact/provenance are verified.


## CT-EXP-006 final cloud execution and audit

- Branch: `chatgpt/causal-transportability-exp006-20261220`.
- Frozen protocol: `experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP006.md`.
- Runner: `experiments/causal_transportability/run_learned_ratio_exp006.py`.
- Execution commit: `c6c4c1a071a2bf557c6cf5d84093ffd3ae5de6c0`.
- GitHub Actions run `50577186680`: SUCCESS; exact runner blob `7c30ad7f0daa1da4f5eddc09cce77941b2634eb2` verified; compile, focused tests, simulation and artifact upload all passed.
- Artifact `17346181921`; provenance binds the run commit and exact runner blob. Python 3.12.16 / NumPy 2.5.5; 60 outer replicates × 40 bootstrap resamples per estimator/scenario.
- Moderate shift: RMSE 0.0556–0.0583; median raw ESS 1,007–1,127; bootstrap coverage 90.0–93.3%.
- Severe shift: median raw ESS 35.0–50.7; 98.3% of runs below benchmark ESS 100; bootstrap coverage 88.3–91.7%; mean CI width 2.26–2.76.
- Severe small-source: median raw ESS 21.6–25.7; 100% below benchmark ESS 100; bootstrap coverage 90.0–96.7%; mean CI width 6.06–6.86.
- Bootstrap refit now preserves the point estimator's in-sample or cross-fit ratio-fitting mode; bootstrap copies of the same original sampling unit remain in one fold. The initial EXP-006 run's bootstrap coverage/width metrics are invalidated; only the corrected run is reported.
- This closes the narrow experimental limitation that EXP-005 used oracle density ratios. It does not validate real-world selection models, confounding, high-dimensional shifts, concept shift, or production thresholds. The 60×40 design yields descriptive, coarse coverage estimates only.

Readiness remains **NOT READY FOR IMPLEMENTATION FREEZE**. This was an isolated experiment workflow, not full-repository CI or production certification.



## CT-EXP-007 final cloud execution and audit

- Branch: `chatgpt/causal-transportability-exp007-20261220`.
- Execution commit: `eb4ea5e66b68469d05ccedae67a5f505880163bc`.
- GitHub Actions run `50577983816`: SUCCESS; [run link](https://github.com/hkm665/ADGI-1.0/actions/runs/50577983816).
- Artifact `17345739991`; contains aggregate replicate-level summary and provenance. Artifact digest: `sha256:391392a0a6cde54c864eca9c9234f332f2cd74395a0bcff304214b0659098805`.
- Runner Git blob `615d967acc683ddb8b5bade6373413826a5bf141` verified by workflow; runner SHA-256 `28e7e7fbf6bbbbdbc16dd8ee6238e0c35fdea86b6a80d7b1f98e4ea8940adfed`.
- Python 3.12.16 / NumPy 2.5.5; seed 20261228; 50 outer replicates × 30 bootstrap resamples per cell. Compile and five focused tests passed before simulation; formal simulation and artifact upload succeeded.
- Four-dimensional Gaussian mean shift with shared equicorrelation 0.55: linear domain classifier is correctly specified; quadratic is richer but not inherently better.
- Moderate RMSE 0.0478–0.0482, median raw ESS 1,830–1,862. Severe RMSE 0.1303–0.1408, median raw ESS 243–284. Severe small-source (nS=700): RMSE 0.2242–0.5733, median raw ESS 85–107; quadratic cross-fit had RMSE 0.5733 and CI width 1.9513.
- Cross-fitting and quadratic expansion are not uniformly superior. ESS<100 remains a benchmark diagnostic, not a production threshold. This synthetic experiment does not test covariance shift, non-Gaussian support, confounding, concept shift or external validity.
- Two earlier failed runs were excluded: one exposed an incorrect test feature index; the next exposed NumPy-array JSON serialization. The final successful run used the corrected runner and tests.

Readiness remains **NOT READY FOR IMPLEMENTATION FREEZE**. This isolated experiment workflow is not full-repository CI or production certification.


## CT-EXP-008 final cloud execution and design audit

- Branch: `chatgpt/causal-transportability-exp008-20261220`; execution commit `d1fcf99242bd73768bbe1dcaaefb7fe88cfd899c`.
- GitHub Actions run [50581938923](https://github.com/hkm665/ADGI-1.0/actions/runs/50581938923): SUCCESS. Checkout, dependency installation, exact runner-blob verification, compile, five focused tests, simulation and artifact upload all succeeded.
- Runner blob: `9271c7f897ead91d505b262f068a9fcb6da40401`; cloud provenance verified it against the checked-out source.
- Artifact 17348106904; digest `sha256:2b5ef8d017448408b0f41e0cfddeda25313ed3c3c8473baff2808b005ceb0cb9`. It contains aggregate summary and provenance, not row-level replicate data.
- Runtime Python 3.12.16 / NumPy 2.5.5; seed 20261229; 50 outer replicates × 30 bootstrap resamples; five folds.
- Moderate RMSE 0.0383–0.0432; severe RMSE 0.0564–0.0704; severe small-source RMSE 0.1156–0.1272. Bootstrap coverage ranged 84–96%, with coarse resolution due to only 50 outer replicates.
- Raw ESS<100 occurred in 0–6% of small-source runs and 0% in other cells. ESS<100 remains a benchmark diagnostic, not a production threshold.
- **Critical interpretation audit:** the arm-specific quadratic outcome regression is correctly specified for this DGP. Since the estimator is augmented/doubly robust, the correct outcome nuisance can preserve consistency even with a misspecified linear density ratio. The experiment therefore does not isolate the effect of ratio-model misspecification. Its result is a finite-sample nuisance variance comparison under a correct outcome model. Quadratic ratio fitting often increased RMSE and reduced raw ESS; this is not evidence that linear density ratios are generally valid.
- Follow-up CT-EXP-009 must factorially vary ratio and outcome nuisance correctness and include a ratio-dependent weighting-only diagnostic before drawing a conclusion about density-ratio specification.
- The artifact's lack of per-replicate rows limits independent row-level recalculation. The exact source-to-run binding and aggregate provenance are verified, but a full independent reproduction from this artifact alone is not available.

Readiness remains **NOT READY FOR IMPLEMENTATION FREEZE**. This branch-scoped experiment is not full-repository CI, real-world validation, or production certification.


### Post-run implementation audit clarification

The runner's `crossfit` flag is passed to `_weights()` only. The outcome regressions in `_outcomes()` are fitted once on the full source sample in every variant; they are not cross-fitted and their residuals are not out-of-fold. Therefore labels such as `linear_crossfit` and `quadratic_crossfit` mean **domain-classifier cross-fitting only**, not a fully cross-fitted augmented estimator. This does not invalidate the recorded execution or its descriptive metrics, but it narrows their interpretation further. The experiment provides no evidence about full nuisance cross-fitting or its orthogonality/inference benefits. Future protocols and result tables must name this factor explicitly and independently vary ratio-model fitting and outcome-model fitting. The report's primary results should be read with this clarification.


## CT-EXP-009 final cloud run and artifact audit

- Branch: `chatgpt/causal-transportability-exp009-20261220`; executed commit `77075078ebd89ab2ddb8b0b0c25473961fb5b6d0`.
- GitHub Actions run [50583896339](https://github.com/hkm665/ADGI-1.0/actions/runs/50583896339): SUCCESS. Exact runner blob verification, compile, focused tests, factorial simulation and artifact upload all completed successfully.
- Runner blob `afaa94ecac43b84769d383b504f9276c212ebfba`; artifact 17348649352; SHA-256 `ad95f71961530a8fd9eacb44934d0910bd697c05ac40125cbb249bd1e6f1941f`.
- Artifact includes 1,800 raw rows (3 scenarios × 20 cells × 30 outer replicates), summary and cloud provenance. ZIP digest independently recomputed; commit/blob binding matches; all rows and cells present; 1,800 point estimates and intervals valid; all bootstrap refits succeeded.
- Post-run analytic re-scoring uses exact target ATE 0.477 moderate and 0.503 severe. The both-wrong AIPW cell has bias about -0.032/-0.047/-0.048 across moderate/severe/severe-small-source; correcting either nuisance substantially reduces bias.
- Correct quadratic ratio fitting is not automatically more efficient: in severe-small-source it reduces median ESS to about 340 (versus 696 for linear ratio) and raises IPW RMSE to about 0.152 (versus 0.087). Severe population E_S[w²] is infinite; finite-sample ESS and 30×30 bootstrap coverage do not establish finite-variance inference.
- Cross-fitting effects are mixed. Coverage has only 30 outer replicates (3.33-point resolution) and 30 bootstrap refits; descriptive only.
- Target covariance wording erratum: target matrices have constant off-diagonal covariance, not equicorrelation. The run's actual matrices and outputs are unchanged.

The artifact and report improve reproducibility, but they do not close production readiness. Readiness remains **NOT READY FOR IMPLEMENTATION FREEZE**. This branch-scoped synthetic experiment is not full-repository CI, real-world validation or production certification.


## CT-EXP-010 theory audit — estimator-specific moments and tail-aware inference

Added [AIPW heavy-tail moment and inference audit](causal-transportability-aipw-heavy-tail-moment-and-inference-v1.md). The note distinguishes the true ratio moment from the actual fitted-ratio weighted residual moment; derives the conditional residual variance term; and records the q-moment Gaussian criterion (M_q=qSigma_T^{-1}-(q-1)Sigma_S^{-1}succ0). Exact EXP-009 covariance matrices give q boundaries approximately 5.71271 moderate and 1.87460 severe. The severe design therefore has finite moments above one but below two for the true ratio, while its second moment diverges.

The note also separates AIPW from outcome-only g-computation, warns that cross-fitting cannot repair population tails, and formalizes target restriction as a changed estimand with retained target mass and a new Claim revision. Tail-aware bootstrap/subsampling is not treated as a universal fix; it requires explicit tail-domain assumptions and tuning validation.

This is a theory/documentation deliverable only. It does not modify the EXP-009 runner or artifact, and it does not establish a stable-law limit, valid coverage, production threshold or readiness for implementation freeze. Status remains **NOT READY FOR IMPLEMENTATION FREEZE**.


## CT-EXP-011 theory audit — original-estimand bounds under restriction and clipping

Extended the AIPW heavy-tail note with two exact accounting results:
1. Target-region decomposition: \(\psi_T=p\psi_\Omega+(1-p)\psi_{\Omega^c}\). If the excluded-region effect is bounded in \([L,U]\), the original target ATE is partially identified in \([p\psi_\Omega+(1-p)L, p\psi_\Omega+(1-p)U]\), width \((1-p)(U-L)\).
2. Normalized clipping: for \(q_c\propto\min(w,c)\), the induced distribution \(Q_c\) differs from target by \(TV(P_T,Q_c)\le\delta_c\), where \(\delta_c=E_S[(w-c)_+]=1-E_S[\min(w,c)]\). If \(\tau\in[L,U]\), the clipping estimand difference is bounded by \((U-L)\delta_c\).

These are estimand/bias bounds, not inference guarantees. They require defensible effect bounds and a known or uncertainty-bounded discarded mass; they do not cover nuisance estimation, finite-sample error or data-adaptive threshold selection. Restriction/clipping changes estimand identity and must create a new Claim revision. Gaussian EXP-009 has common full support; restriction there controls tail variance, not literal support failure.

This remains a theory deliverable; no runner changes, clipping implementation, threshold recommendation or production readiness claim. Status remains **NOT READY FOR IMPLEMENTATION FREEZE**.


## CT-EXP-012 theory audit — finite-sample discarded-mass and target-region uncertainty

Added a finite-sample contract for \(\delta_c=1-E_S[\min(w,c)]\). With an independently trained nonnegative ratio estimate, independent source evaluation sample, and a separately valid L1 ratio-error certificate \(E_S|\widehat w-w|\le\varepsilon_w\), Hoeffding plus union bound gives radius \(\varepsilon_w+c\sqrt{\log(2/\alpha)/(2n)}\). The bounded evaluation term alone is not a distribution-free certificate for true \(\delta_c\); without a valid ratio-error bound, report model-dependent sensitivity rather than a certified interval.

For fixed target region Omega, retained mass p needs a binomial confidence interval. Data-adaptive selection requires discovery/evaluation separation or valid simultaneous/selective inference. Uncertainty in p, regional effect, excluded-region bounds and delta_c must propagate jointly. ESS/max weight cannot substitute for ratio-error or population-moment evidence.

This is a theory and audit deliverable; no clipping implementation, threshold choice or estimator deployment was made. EXP-009's frozen runner was not changed. Readiness remains **NOT READY FOR IMPLEMENTATION FREEZE**.


## CT-EXP-013 theory audit — conditional L1 ratio-error certificate

Added a finite-class logistic density-ratio bound under explicit assumptions: known domain envelope \(0<m\le w\le M\), classifier outputs restricted to the induced posterior interval, independent source/target training samples, finite prespecified class K, and a valid approximation-error bound. The derived high-probability L1 source-measure error bound is \(2(1+M)^2\sqrt{\mathcal E_\alpha/2}\), where \(\mathcal E_\alpha\) contains the approximation error and bounded-loss Hoeffding terms.

Critical result: no nontrivial distribution-free global L1 ratio certificate is available from finite samples alone without distribution/function-class restrictions. Held-out log-loss, calibration, ESS and observed maximum weights cannot certify unseen tails. EXP-009 severe Gaussian has unbounded global ratio; only local compact-domain certification can be considered, with excluded target mass separately accounted for.

Added typed compiler statuses: CONDITIONAL, LOCAL_ONLY, MODEL_DEPENDENT, UNAVAILABLE and INVALIDATED. This is theory only; no estimator/clipping implementation or production threshold was added. Readiness remains **NOT READY FOR IMPLEMENTATION FREEZE**.


## CT-EXP-014 — multi-estimator agreement and common-mode error

Multiple ratio estimators are not independent evidence merely because their algorithms differ. Pairwise agreement bounds only mutual discrepancy; it does not bound common error against the true density ratio. A truth-anchored certificate plus a valid pairwise discrepancy bound can be combined by triangle inequality. Multiple individually valid certificates can be made simultaneous with a union bound; independence is not needed for this coverage step, but each certificate's assumptions and target domain must be valid.

Two-sample tests can reject some distributional discrepancies but non-rejection is not proof of equality. The compiler must track typed independence dimensions (data, sampling, model class, assumptions, representation/measurement, implementation/build, validation authority) and preserve common-mode dependencies. Agreement does not establish causal identification or inference validity.

Also corrected the CT-EXP-013 finite-class ERM excess-risk bound: the ERM oracle inequality requires factor 2 multiplying the uniform Hoeffding deviation. The heavy-tail audit now uses the corrected, larger bound. No EXP-009 runner or artifact changed. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


## CT-EXP-015 — direct MMD/RKHS functional transport route

Added a density-ratio-free bound: under conditional-effect invariance and a justified RKHS norm cap \(\|\tau\|_{H_k}\le B_\tau\), target-source ATE shift is bounded by \(B_\tau\operatorname{MMD}_k(P_T,P_S)\). A bounded-kernel Hilbert mean-embedding concentration bound yields a finite-sample MMD upper confidence limit; combine with an independently valid source ATE interval using a union bound. Effect drift requires a separate \(\Gamma\) sensitivity term.

This route does not require finite density-ratio second moment, but its RKHS norm, kernel, target sampling frame and conditional-effect invariance are substantive assumptions. MMD is not a support-overlap or causal-identification certificate. A separate theory document and ten acceptance tests were added. No implementation or experiment runner was changed; EXP-009 remains frozen. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### EXP-010 protocol readiness (proposed, not executed)

The direct MMD/RKHS experiment protocol is now preregistered at `experiments/causal_transportability/EXPERIMENT_PROTOCOL_EXP010.md`. It uses a new bounded RBF-kernel-section effect function with exact Gaussian target ATE and population-MMD oracles, and compares a conservative MMD target interval against ratio-based AIPW in the severe infinite-second-moment setting. It specifies adversarial assumption-violation arms and independent reproduction requirements.

This is protocol design only: no EXP-010 runner, code, cloud run or artifact exists yet. The EXP-009 runner/artifact remain unchanged. Before execution, independently verify the Hilbert-space concentration constants and source-ATE variance implementation. Overall readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### CT-EXP-015 independent mathematical preflight

The MMD concentration expression was independently re-derived with McDiarmid, including the expected embedding error term \(\kappa/\sqrt n\); the earlier shorthand expression has been replaced in both theory and EXP-010 protocol. Deterministic Gaussian oracle checks confirm the source/target covariance matrices are positive definite, severe density-ratio second moment is infinite, and exact ATE/MMD values satisfy the population RKHS transport inequality for both fixed kernel bandwidths.

A finite-sample width audit also exposes a limitation: at EXP-009-sized samples, the valid McDiarmid MMD correction alone contributes about 0.0323 to target ATE half-width (moderate/severe) and about 0.0461 in the severe-small-source design; the source ATE sub-Gaussian radius is about 0.1212. Coverage and practical precision must therefore be reported separately. EXP-010 is still protocol-only; no runner or cloud execution exists. Overall readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


## CT-EXP-010 first executable vertical slice

Added the first isolated EXP-010 runner, deterministic tests and GitHub Actions workflow on branch `chatgpt/causal-transportability-exp010-20261220`.

- Runner: `experiments/causal_transportability/run_mmd_exp010.py`.
- Tests: `tests/test_mmd_exp010.py`.
- Workflow: `.github/workflows/causal-transportability-exp010.yml`.
- Protocol clarification: empirical MMD uses a prespecified random subsample (default 512 per domain); the McDiarmid correction uses the actual subsample sizes. Source ATE interval uses the full randomized source trial.
- Two bandwidths are separate DGPs; outcome generation and analytic truth use the same bandwidth within each replicate.
- Formal outputs include raw replicate rows, summary coverage/width, analytic Gaussian ATE/MMD audit values and exact runner provenance.

An initial focused test job passed on a runner revision that was subsequently found to bind the ell=2 truth to an ell=1 outcome DGP. That run's simulation output is invalid for EXP-010 and is excluded. The code now generates outcomes using the matching bandwidth-specific effect and includes a regression test for that binding. The corrected HEAD is awaiting its own focused-test and formal-simulation workflow run. The first runner does not yet implement AIPW comparison or the full adversarial DGP matrix. These are explicit remaining items, not completed features. No EXP-009 files were changed. Overall readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


## CT-EXP-010 corrected cloud execution and artifact audit

Corrected workflow run `50586584934` completed successfully: focused tests PASS, formal 1,000-replicate simulation PASS, provenance step PASS, artifact upload PASS. Artifact `17349029193`, ZIP SHA-256 `4d8c062184bf0a1e9306dc7de13ae215ad0d455bb681e0a29dec41459a4c7d36`, binds to runner commit `114c3a6ea908e51dfd00dd86b4eb57a79979825e` and runner Git blob `4220337dbd00433877d6686764e10d485c36377f`.

Independent audit: 6,000 unique raw rows; three scenarios × two bandwidths × 1,000 replicates; no missing/nonfinite values; all source interval radii, MMD upper bounds and target interval endpoints reproduced from row inputs; every target interval covered the analytic target truth in this run. Source coverage ranged 99.6–99.9%.

Important limitation: the conservative MMD upper bounds are much larger than the analytic population MMD. Mean target interval width is 0.405–0.424 with full source sample and 0.627–0.630 in severe-small-source. Hence the method has passed its first synthetic execution but has NOT demonstrated useful precision. A tighter finite-sample bound is the next research problem; no heuristic or unproved concentration replacement is acceptable.

The earlier run `50586447990` is invalid due to the bandwidth/DGP mismatch and remains excluded. EXP-010 currently implements only the invariant-effect primary DGP, not AIPW comparison or the complete adversarial matrix. Overall status remains NOT READY FOR IMPLEMENTATION FREEZE.


## CT-EXP-016 candidate-bound rejection

An empirical-Bernstein/Hilbert-space candidate was audited using a bounded RBF pairwise-kernel U-statistic to lower-bound feature-mean norm and thereby upper-bound trace variance. The candidate's finite-sample confidence accounting was made explicit (variance-estimation and vector-concentration budgets, then source/target union bound). A 30-replicate-per-cell exploratory comparison did not show uniform tightening: the candidate MMD upper bound was materially worse in all (ell=1) cells and only marginally different in (ell=2) cells. It is not adopted; no EXP-010 estimator or bound was silently changed. The operative McDiarmid bound remains unchanged. This pilot is exploratory and does not establish coverage.


### CT-EXP-017 scaling audit and next validation gate

A deterministic analysis evaluated the unchanged McDiarmid MMD correction at larger prespecified per-domain sample sizes. The added target half-width component falls from 0.0700 at n=512 to 0.0323 at n=2,400 (equal source/target), but complete exact-kernel pairwise work rises about 21.97-fold. For severe-small-source, actual unequal counts (700, 2,400) must be used. This does not reduce source ATE interval width, which remains a major limitation. The audit recommends a separately preregistered scaling extension with 512/1,024/2,048/full-available caps, blockwise exact MMD, benchmarked runtime, deterministic equivalence tests, 1,000 replicates and independent artifact audit. No such extension has yet been implemented or executed. EXP-010 primary results remain as previously audited; CT-EXP-016 candidate remains rejected. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### CT-EXP-017 implementation status update

The deterministic scaling utility and five focused tests have been added in an isolated module and workflow. The module preserves nested sample prefixes across caps, handles unequal source/target sample counts separately, and reports exact correction and complete-kernel pair-count quantities. This is a utility/test vertical slice only. The dedicated Actions test is pending; no scaling simulation has run, and the original EXP-010 primary artifact remains unchanged. Overall readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


CT-EXP-017 focused validation is now complete: Actions run 50587260990 SUCCESS; the scaling utility compiled and all five deterministic tests passed. This validates only deterministic utilities, not formal simulation coverage or full-sample runtime. A 1,000-replicate scaling extension remains outstanding; overall readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


CT-EXP-017 validation gate update: the expanded 7-test suite passed in Actions run 50587388827. A dedicated blockwise runtime benchmark runner/workflow job has been added; it records repeated timing and bound-width metrics at each nested sample cap, including unequal 700/2400. Actions run 50587505198 is queued, so no benchmark results may yet be cited. Peak memory is not measured; a formal 1,000-replicate scaling extension remains outstanding. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### CT-EXP-017 runtime benchmark result

Actions run 50587505198 completed SUCCESS for both focused tests and runtime benchmark. The JSON artifact was downloaded and ZIP SHA-256 independently verified against GitHub metadata. Median blockwise exact-MMD times on the hosted runner (3 repeats): 512/512 0.00939s; 1,024/1,024 0.02892s; 2,048/2,048 0.18133s; 2,400/2,400 0.20965s. For severe-small-source: 512/512 0.01018s; 700/1,024 0.02744s; 700/2,048 0.07557s; 700/2,400 0.09881s. Corresponding added transport half-widths are 0.07001→0.03234 (equal full) and 0.07001→0.04611 (700/2400). This is one-hosted-runner feasibility evidence only; not portable, no peak RSS, no coverage. Full-sample MMD is feasible per replicate, but 1,000 replicates may be costly and needs batching/compute-budget assessment. Do not change primary EXP-010 artifact. Overall readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### CT-EXP-017 formal batch design and execution guard

The formal scaling extension is implemented as 10 independent 100-replicate batches (global replicate IDs 0–999), across 3 scenarios × 2 bandwidths × 4 nested MMD caps = 24,000 raw rows. Each replicate's source trial/target covariates are generated once and reused across caps; source and target index prefixes are nested, deterministic and value-independent. Per-batch raw JSONL, summary and SHA-256 provenance are aggregated only after checks for all ten batches, matching digests, unique keys, exact row count and 1,000 replicates per group. Coverage summaries include Wilson 95% Monte Carlo intervals. A five-replicate end-to-end pilot runs on ordinary pushes; the full simulation is explicitly gated behind workflow_dispatch run_formal=true and has not yet run. EXP-010 primary result remains unchanged. NOT READY FOR IMPLEMENTATION FREEZE.


Latest integration validation: Actions run 50587840840 SUCCESS; 10/10 deterministic tests, five-replicate end-to-end batch pilot and benchmark all passed. Pilot artifact independently checked: 120 rows, 120 unique keys, 24 groups × five replicates, correct batch range, matching row/summary digests and matching artifact ZIP digest. This establishes batch pipeline integrity only; it is not formal coverage evidence. The 1,000-replicate scaling extension remains unexecuted; NOT READY FOR IMPLEMENTATION FREEZE.


Latest CT-EXP-017 Actions run 50588015792 SUCCESS: 12/12 deterministic tests, including synthetic complete 10-batch aggregation and digest-tamper rejection; five-replicate batch pilot and runtime benchmark also passed. Pilot artifact independently verified (120 unique rows, 24 groups×5, row/summary digests and ZIP digest all match). This is pipeline/integrity validation, not formal coverage evidence. The 1,000-replicate scaling extension remains unexecuted; NOT READY FOR IMPLEMENTATION FREEZE.

### Follow-up audit: row-level semantic validation (not yet cloud-validated)

A static review found the previous aggregator could accept a row whose `cap_index` did not correspond to its `(mmd_n_source, mmd_n_target)` values, or whose source/target sample sizes did not match the scenario configuration, provided the artifact digests were internally consistent. This has been corrected: per-row scenario, bandwidth, cap mapping, DGP sample sizes, numeric finiteness, interval order/width, MMD ordering and coverage-flag consistency are checked; uniqueness now includes cap_index; provenance experiment identity and raw-row count are checked. Two tests recompute the digest after mutating cap_index or scenario sample size, ensuring semantic validation catches the tampering. The changes are committed and read back, but the latest commit has no associated Actions run in the available lookup; therefore the new tests are pending cloud validation. Do not describe the earlier 12/12 result as validating this revision. Formal 1,000-replicate simulation remains unexecuted; NOT READY FOR IMPLEMENTATION FREEZE.

### Analytic-oracle and interval-formula verification (rerun pending)

The aggregator now recomputes per-row analytic Gaussian source/target ATE truths and population RBF MMD; checks source interval endpoints against stored estimate/radius; recomputes the McDiarmid MMD upper bound from empirical MMD and actual cap sample sizes; and verifies target interval endpoints from source endpoints, MMD bound and RKHS norm cap. The first Actions run 50595182623 compiled and executed 16 tests: 14 passed, two new tamper tests failed because their test fixtures serialized literal `\\n` rather than JSONL line separators, so JSON parsing failed before exercising the aggregator. This fixture-only defect was corrected in commit `de6e4a1b50c6289681e579adc445719e885c620e`; rerun 50595242781 was queued. The latest semantic/oracle checks remain pending cloud validation until that rerun completes. Formal 1,000-replicate experiment remains unexecuted; NOT READY FOR IMPLEMENTATION FREEZE.

### Cloud validation update: semantic and analytic-oracle checks pass

Actions run `50595242781` completed SUCCESS. Focused suite 16/16 passed, including all four digest-recomputed semantic/formula tamper tests. Runtime benchmark and five-replicate end-to-end pilot passed; pilot artifact `17352579380` ZIP digest `da7e92c74b56afd786258424729ce534cec693218185a20f0ea6c521db8e0e86`. Formal batch and aggregate jobs were SKIPPED because no explicit `run_formal=true` dispatch occurred. This validates the aggregator and pilot pipeline, not formal statistical coverage. Formal 1,000-replicate experiment remains unexecuted; NOT READY FOR IMPLEMENTATION FREEZE.

### Additional pre-formal provenance binding (pending)

The previous aggregator only required runner digests to be equal across batches. It now recomputes the runner file SHA-256 from the aggregation checkout and requires every batch provenance digest to match; batch provenance also records `GITHUB_SHA`, which is checked against the aggregation workflow checkout SHA. A regression test rejects a uniformly forged runner digest. The test fixture uses the environment's actual `GITHUB_SHA` to remain valid in GitHub Actions. This revision is awaiting cloud validation; do not count it as passed. Formal 1,000-replicate run remains unexecuted.

### Cloud validation: runner/commit provenance binding passed

Actions run `50595505677` SUCCESS on `df085b9f73a45a98c11da8474585872ff2fd5c66`: focused suite 17/17; runtime benchmark and five-replicate pilot SUCCESS; formal jobs SKIPPED. Pilot artifact `17353278473` ZIP SHA-256 `31d7a78fdfb55fcc8d40ded902ca6684b598197cc3cfbca6ba4c94cf0986f767`; independent inspection confirmed 120 rows/120 unique keys, 24 cells ×5 replicates, rows/summary digests match provenance, and provenance commit equals tested code commit. This validates pipeline integrity, not formal coverage. Formal 1,000-replicate scaling remains unexecuted; NOT READY FOR IMPLEMENTATION FREEZE.

### Additional source interval integrity gate (pending cloud validation)

The aggregator now validates the exact randomized source arm counts and recomputes the declared source ATE concentration radius, rather than only checking endpoint arithmetic. This prevents a digest-consistent artifact from changing the radius and shifting interval endpoints together. The batch writer records `source_n_treated` and `source_n_control`; the aggregator checks these against the fixed allocation and recomputes the radius from `BETA` and `ALPHA_SOURCE`. A digest-recomputed tamper test was added. Actions run `50595856803` is pending. The source point estimate is still accepted as a runner-generated statistic rather than independently regenerated from raw source outcomes. Formal scaling remains unexecuted.

### Source point-estimate replay gate (pending cloud validation)

The aggregator now regenerates the source randomized replicate from the frozen seed schedule and checks the recorded source ATE point estimate and interval endpoints. Replay is cached across cap levels for each scenario/bandwidth/replicate. A digest-recomputed test shifts the point estimate and both endpoints together and expects rejection. This is deterministic replay using the frozen runner functions (whose file digest is provenance-bound), not an independent second implementation. The source radius formula remains separately recomputed. Commits `dd8c29c12a02d48936d72430aeff858dc86d75cc` / `d05c4568c2dcfc403af30f422e9da7ec910d5ab8`; cloud validation pending. Formal scaling remains unexecuted.

### Additional aggregation integrity gate (pending cloud validation)

The source replay tests now use actual replay-derived coverage flags, and the source radius formula check precedes replay endpoint comparison so each tamper test exercises its intended gate. The aggregator also validates each batch `summary.json` against raw rows (cell set, seed/identity, coverage and Wilson intervals, width and MMD summaries), rather than treating a matching digest as semantic correctness. A summary tamper test recomputes the digest and must still be rejected. Intermediate runs failed due to fixture coverage/ordering and a missing NumPy import; those defects have been corrected. Combined Actions run `50596238465` pending. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE; formal simulation is not executed.

### Validation-order and runtime correction (pending)

The `50596238465` run exposed two test assertion failures because batch summary reconciliation occurred before row-level formula validation; it masked the expected source-radius and MMD-upper error paths. Summary validation has been moved after per-row checks, preserving the summary tamper gate while allowing each raw-row tamper test to reach its intended validator. Deterministic source replay and test-fixture generation now use LRU caches to avoid repeated DGP draws across the suite. Commit `42e06f5850026e659121cc86e79a3f7742a98337`; Actions run `50596491289` pending. Implementation readiness remains NOT READY FOR IMPLEMENTATION FREEZE.

### Synthetic fixture coverage assertion (CI pending)

Run `50596491289` completed with 19/20 tests passing. All raw-row tamper and batch-summary semantic-tamper tests passed. The sole failure was a fixture assertion that every synthetic cell must have target coverage exactly 1.0. Since the fixture's fixed illustrative empirical-MMD value does not guarantee universal target coverage, this was an invalid expectation rather than a research acceptance criterion. The test now checks coverage bounds and consistency of the Wilson interval with the observed rate. Follow-up CI pending; readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### Cloud validation and formal workflow gate audit

Actions run `50596620390` completed SUCCESS on commit `c43151755e03c08f9a97917248721f930477e616`: focused deterministic suite **20/20 passed**; runtime benchmark SUCCESS; five-replicate pilot SUCCESS. Pilot output: 120 raw rows, 24 cells, artifact `17354176076`, ZIP SHA-256 `9c81556a932622390e747b80223dd827611f43ec214a4f0729bfa7248e2f8506`. The former fixture requirement of 100% target coverage in every cell was invalid and has been replaced by [0,1] range plus Wilson interval consistency checks. All row-level and batch-summary tamper tests passed. Formal jobs were SKIPPED because this was a push event.

Static review of the workflow confirms formal scaling is opt-in only: required boolean `workflow_dispatch.inputs.run_formal`, default false; ten batches of 100 replicates, max-parallel 5; formal aggregation gated on all batches. The formal experiment has not been run, and this CI/pilot result is not coverage evidence. Implementation readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### Preregistered seed enforcement (pending CI)

The batch aggregator previously required all batches to use the same seed but did not compare that shared value with the preregistered value. This could accept a uniformly substituted seed schedule. The batch runner now defines `FROZEN_SEED = 20261220`; aggregation rejects any batch provenance whose seed differs. A regression test changes all ten fixture provenance and summary seeds together and expects rejection. Actions runs `50596966064` and `50596969782` are pending. Until validated, formal reproducibility readiness remains open; no 1,000-replicate run has occurred.


### Batch-summary protocol metadata binding (pending CI)

Actions run `50596972264` completed SUCCESS: focused suite **21/21**, runtime benchmark SUCCESS, five-replicate pilot SUCCESS (120 rows / 24 cells; artifact `17353804254`). The preregistered-seed substitution test passed. Audit then found that summary-level batch size, replicate boundaries, total replicate count and alpha values were not compared with the aggregator's frozen design. The aggregator now enforces all six metadata values; two digest-recomputed tamper tests cover alpha and replicate-stop substitution. The test fixture summary serialization now uses a real newline. Actions run `50597172075` is queued; no success claim for these latest changes yet. Formal experiment remains unrun.


### CI failure and artifact-layout hardening (pending validation)

Runs #40 and #41 failed because the test fixture used a legacy batch summary missing batch_size, replicate bounds, total_replicates and alpha metadata. The metadata gate correctly rejected it; downstream tamper tests consequently failed before reaching their intended checks. The fixture has been brought into line with the frozen protocol. Aggregation now also rejects orphan summary files and any per-batch directory that is not exactly the flat triplet provenance.json / rows.jsonl / summary.json. Two tests cover nested stray files and orphan summaries. Commits: a92dc818, f79716c6, 65dd1376. Intermediate runs #42/#43 are not final validation of the latest test commit. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE; formal simulation remains unrun.


### Run #44 pass; batch rerun overwrite protection (pending latest CI)

Actions #44 completed SUCCESS: focused suite 25/25, runtime benchmark SUCCESS and five-replicate pilot SUCCESS; formal matrix jobs skipped on push. Batch runner now refuses to overwrite an existing artifact triplet unless overwrite=True is explicit; it also refuses untracked output-directory entries. Tests cover no-opt-in refusal, explicit replacement and stray-file rejection. Runner commit b31281cf and test commit 2aa4fbe2; Actions #45/#46 pending, #46 includes latest tests. Formal 1,000-replicate simulation remains unrun; readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### Artifact rerun lifecycle and remaining validation

The batch runner now stages explicit replacements before swapping directories, preserving the previous successful artifact set if simulation fails. Workflow artifact names include `github.run_attempt`; download pattern is scoped to the current attempt with `merge-multiple: false`. Aggregation now enforces the exact ten batch directories, expected artifact-name-to-batch mapping, and run-attempt namespace. These controls address the immutable artifact semantics of `actions/upload-artifact@v4` and prevent cross-attempt mixing. Upstream behavior reference: https://github.com/actions/upload-artifact/blob/main/docs/MIGRATION.md.

CI history: #47 passed on the atomic runner implementation; #50/#51 exposed stale fixture directory naming after enforcing artifact names; #55 exposed two remaining stale `batch-*` globs and an outdated orphan-summary assertion. Those were test-only contract mismatches, corrected in the latest test commit `c6b873d60c41c6f90c82ec95d152aea6b34cffe8`. Run #59 (head `82a0ac6449ef00d6b3118eab6e8c78711bbc03c9`) is the authoritative run for those corrections; later run #58 will not include the final glob correction. Formal 1,000-replicate simulation remains unrun. Status stays NOT READY FOR IMPLEMENTATION FREEZE.


### Raw-row reconciliation audit and latest test correction

Source review confirms batch summaries are independently recalculated from raw rows and checked field-by-field. The final global result is also recomputed from the concatenated raw rows after exact replicate-sequence, duplicate-key, scenario-cell, and count checks; analytic truths, source replay, MMD bounds, target intervals, and coverage flags are revalidated. Therefore summary files are not treated as the source of truth.

Run #60 had one test-only `NameError` because `patch` was not imported by the new workflow-attempt isolation test; the other 32 focused tests passed. Added the import in `8c4dc6f620bacda0de1188fe21dfbb4277bd06be`. Run #61 is pending. No formal 1,000-replicate experiment has run; implementation readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### Run #61 gate result

Run #61 (`50598331022`, commit `8c4dc6f620bacda0de1188fe21dfbb4277bd06be`) is SUCCESS: 33/33 focused deterministic tests passed, runtime benchmark passed, and the five-replicate pilot passed. Formal ten-batch simulation and aggregation were skipped because the run was push-triggered without `run_formal=true`. This does not constitute the formal 1,000-replicate result; readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### Real GitHub artifact transport gate added

Added push-only ten-artifact upload/download smoke validation using the same artifact naming template, current-attempt wildcard, and `merge-multiple: false` setting as the formal workflow. The downloaded root is checked for exactly ten correctly named directories and exactly three flat files per directory. The smoke path is push-only to prevent collisions with the ten real formal batch artifacts on `workflow_dispatch`. Runs #62 and #63 are pending. Until this real transport test passes, the artifact layout contract is not considered verified. Formal 1,000-replicate experiment remains unrun and readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### Real artifact transport contract: verified

Run #63 (`50599297509`, commit `01fb923d5c853c6323134fe02e754b71892b09a5`) completed SUCCESS. The run passed 33/33 deterministic tests, runtime benchmark, five-replicate pilot, all ten matrix upload jobs, and the download-contract job. Download logs report ten artifacts downloaded and the assertion `verified 10 isolated batch artifact directories`; expected names, exact directory set, and three flat files per directory were checked. This closes the real GitHub Actions artifact transport/layout gate. Formal ten-batch simulation and aggregator remain skipped on push; the 1,000-replicate formal experiment has not run. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


### Run #66: downloaded-artifact Aggregator semantic smoke passed; formal readiness still open

Run #66 (`50599847838`, head `4c63292222506260d34eb343ee37baccd988c6f4`) completed SUCCESS. The ten push-only matrix jobs uploaded semantically valid miniature batch directories generated from the existing aggregator fixture factory. The download job retrieved exactly ten current-attempt artifacts, verified their isolated directory names and flat triplets, and ran the production Aggregator CLI against the actual downloaded files. The Aggregator returned `VALIDATED_COMPLETE` with 240 raw rows, 24 groups and 10 replicates per group. This closes the real Actions transport-to-production-Aggregator semantic smoke gate; it is stronger than the prior directory-layout-only test. Run #66 also passed **34/34** focused deterministic tests, runtime benchmark and five-replicate pilot. Formal ten-batch production simulation and formal aggregation were skipped because the run was push-triggered without `run_formal=true`. Therefore this does not establish the preregistered 1,000-replicate result, scientific transportability, or implementation freeze. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


## CT-EXP-017 paired scientific-reporting gate (CI pending)

The formal scaling design uses paired global replicate IDs and nested source/target covariate prefixes across MMD caps. The aggregator previously validated the paired raw data but emitted only marginal per-cap summaries. It now also computes replicate-paired width reduction, coverage difference (including improved/worsened/unchanged counts), empirical-MMD reduction and MMD-upper reduction for each scenario/bandwidth versus the 512/512 baseline, with standard errors and pointwise normal Monte Carlo intervals. Tests verify the contrast inventory and independently recompute one contrast from raw fixture rows. The output explicitly states that these are descriptive paired contrasts, not causal-identification tests or multiplicity-adjusted claims. Per-cap target intervals are marginal; post-hoc cap selection requires selection-adjusted or simultaneous inference. The current caps jointly vary source and target sample sizes, so they do not isolate domain-specific marginal contributions. Changes are in aggregator commit `dd23917c456fd39a56473943cbf7c2a17510b52d`, raw-row contrast test `233b399a44c525ac63b623230b797540406b38ce`, and post-hoc selection limitation/test commits `c554dae7604bcab1eb9b14c95f75f341cd04635a` (latest code commit). Actions runs #67–#71 are the successive CI validations; the latest run must complete successfully before this gate is marked verified. Formal 1,000-replicate execution remains unrun and implementation readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


## Additional fail-closed gate: conditional-effect drift

The generic MMD target interval helper previously defaulted an omitted effect-drift sensitivity bound to zero. This could silently convert missing causal evidence into an exact-invariance premise. It now returns an unbounded interval if Gamma is omitted; a finite interval requires an explicit nonnegative Gamma. Current CT-EXP-017 exact-invariance rows and aggregator replay explicitly pass Gamma=0, preserving the frozen synthetic experiment rather than pretending invariance was empirically discovered. The certification gate continues to reject non-invariant claims with no finite drift bound. Unit tests cover the absent, zero, and positive-bound cases. Commits: helper `d498a8bd48f7591d5e0326218846c042a79b1911`; aggregator call-site `3925a8ec6844ceefa7c8f39d9556069c14f43227`; tests `e71ac3cda619213a530d7e62de46f70218910010`. Run #73 is pending; do not mark this gate verified until its completion.


## Verification update: drift gate and formal-run evidence

- CT-EXP-017 Run #72 (`50601035078`) failed after the helper's new fail-closed default was introduced but before the aggregator replay call site explicitly passed `drift_bound=0.0`. The two semantic aggregation errors and two downstream expected-message mismatches had the same root cause: the aggregator was still relying on the old implicit-zero behavior. The call site was corrected in `3925a8ec6844ceefa7c8f39d9556069c14f43227`.
- CT-EXP-017 Run #73 (`50601054562`) then completed SUCCESS: focused deterministic tests, runtime benchmark, five-replicate pilot, all ten artifact-layout upload jobs, and artifact-layout-download-contract succeeded; formal scaling-batches and aggregate-formal-results were correctly skipped on push.
- Separately, EXP-010 Run #11 (`50601058072`) executed 1,000 replicates in each of six scenario/bandwidth cells (6,000 raw rows) and uploaded artifact `17355527218`. Independent artifact checks confirmed 6,000 unique keys, replicate IDs 0..999 in each cell, 100% target interval coverage in this synthetic DGP, and exact target-width arithmetic. Mean MMD upper bounds were about 0.407–0.454 versus population MMD about 0.037–0.086; the intervals were conservative but comparatively wide. This is EXP-010 fixed-512 formal simulation, not CT-EXP-017 scaling.
- Audit found the EXP-010 workflow had an unsafe push trigger for its formal-simulation job. Workflow `causal-transportability-exp010.yml` now gates that job behind explicit `workflow_dispatch` input `run_formal=true`; push still runs focused tests. Run #12 (`50601258715`) verified focused-tests SUCCESS and formal-simulation SKIPPED on push.
- CT-EXP-017 formal 1,000-replicate scaling experiment remains unrun. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.
