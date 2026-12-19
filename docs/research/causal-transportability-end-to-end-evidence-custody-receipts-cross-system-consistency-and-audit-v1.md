# End-to-End Evidence Custody, Receipts, Cross-System Consistency and Audit

**Status:** Research specification / normative proposal
**Version:** 1.0
**Implementation status:** Not implemented.
**Scope:** End-to-end custody and provenance of evidence objects from source observation through collection, transformation, storage, appraisal, decision, admission, export and long-term preservation.

## 1. Problem statement and governing rules

An evidence chain can contain individually valid signatures and successful acknowledgements while still being incomplete or inconsistent end to end. A sensor may sign one payload, a collector may acknowledge another digest, a parser may transform the record under an unbound schema, a database may persist only part of a batch, an index may omit a page, and an appraisal may consume a different revision than the one cited in a decision. Each subsystem can report local success without proving that the final claim refers to the same evidence and scope.

This specification defines a proof-carrying custody chain. It does not claim that cryptography can prove an observation true, that an append-only log contains every event in the real world, or that a signed receipt proves a human understood or approved its contents.

**Governing rules:**

1. Every handoff binds exact object identity, version/generation, bytes or canonical representation, scope, purpose and custody predecessor.
2. A receipt proves only the stage-specific action and durability boundary it explicitly states.
3. Evidence authenticity, semantic validity, enumeration completeness, collection completeness, authority and current admissibility remain independent.
4. Cross-system consistency is a verifiable causal/partitioned relation, not an assumed global total order.
5. No downstream stage may silently replace, normalize, omit, merge or reinterpret an upstream object.
6. A valid chain proves continuity of the declared chain, not that the source inventory or real-world event population is complete.
7. Non-repudiation is bounded to a key, credential, policy, time interval, signing service and evidence context; it is not proof of a person's intent or comprehension.
8. Missing receipts, ambiguous handoffs, unknown custody or unresolved forks remain UNKNOWN/OPEN; they are not repaired by a later successful stage.

## 2. Evidence identity and canonical representation

### 2.1 Evidence Object Identity (EOI)

Each evidence object is addressed by a typed identity tuple:

`EOI = (tenant, domain, object_type, object_id, object_generation, content_digest, canonicalization_profile, schema_generation)`.

Where the object is derived, the identity additionally binds the exact parent EOI set, transformation identity, transformation version and output digest. Object ID is not a content digest; identical bytes can have different authority/scope, and different bytes can be semantically equivalent only under an explicit migration proof.

Generation prevents identity reuse after re-enrollment, reimage, re-export, schema migration or authority replacement. Tenant and domain are part of identity and authorization partitioning; a digest match does not authorize cross-tenant reuse.

### 2.2 Raw bytes and canonical views

Preserve raw bytes when lawful and required. Any canonical representation is a separately identified derived object with a versioned canonicalization profile. The profile defines encoding, duplicate fields, field ordering, Unicode, numeric precision, timestamp/timezone, null/missing distinction, unknown fields, compression and signature coverage.

A digest of canonical bytes does not prove that the source emitted those bytes unless the source signature or an authenticated handoff binds the raw bytes to the canonicalization procedure. A parser must not silently discard malformed or unknown fields; rejected bytes and rejection reasons remain in the custody record subject to privacy controls.

### 2.3 Content, context and authority are distinct

Content digest equality does not prove identical tenant, purpose, source authority, observation interval, measurement scope, asset generation or policy applicability. These contextual bindings are part of the evidence manifest and must be checked at each handoff.

## 3. Typed custody objects

### 3.1 Evidence Transit Manifest (ETM)

ETM is the immutable manifest for one evidence object or explicitly bounded batch. It contains:

- EOI and raw/canonical content digests;
- source SIR, sensor generation and asset AIR/generation where applicable;
- source event/stream generation and sequence range;
- MCM, SRER and relevant coverage cell references;
- tenant, domain, resource, purpose and data classification;
- event-time interval, capture/emit/receive/persist times and clock uncertainty;
- schema and canonicalization profile;
- parent evidence references and derivation edges;
- source authority and signer/key generation;
- privacy, retention, deletion and legal-hold constraints;
- declared exclusions, known gaps and residual unknowns;
- expected next custody stage and permitted transformations.

ETM is a manifest, not proof that the declared source or population is complete.

### 3.2 Evidence Stage Receipt (ESR)

Every processing stage issues an ESR binding:

- ETM/EOI and exact input digest;
- stage identity, build/runtime, configuration and policy generation;
- stage action and outcome;
- exact output EOI/digest or explicit no-output/rejection status;
- input/output counts, sequence ranges and exclusions;
- start/end time, clock uncertainty and stage-local monotonic sequence;
- previous ESR digest and custody chain position;
- durable persistence boundary and storage acknowledgement semantics;
- errors, retries, duplicates, partial results and unresolved gaps;
- signer identity, authority scope, key generation and signature evidence.

ESR outcomes include ACCEPTED_DURABLE, ACCEPTED_VOLATILE, TRANSFORMED, PARTIALLY_ACCEPTED, REJECTED, QUARANTINED, FORWARDED, EXPORTED, DELETED_BY_POLICY and UNKNOWN. An ACCEPTED_VOLATILE receipt cannot be treated as durable custody.

### 3.3 Evidence Handoff Receipt (EHR)

EHR is issued at a custody boundary between independently administered systems. It binds sender and receiver identities, both parties' tenant/domain scope, ETM/EOI, payload digest, transport envelope, transfer attempt ID, sender sequence, receiver receipt sequence, encryption/authentication context, time uncertainty, acknowledgement semantics and both-party receipt evidence where available.

A one-sided EHR proves only what its issuer asserts. Mutual receipt requires independently verifiable sender and receiver records or a trusted intermediary with a clearly stated assurance boundary. A transport ACK is not a durable-storage receipt.

### 3.4 Cross-System Reconciliation Record (CSRR)

CSRR reconciles expected and observed records across stages and systems. It binds source manifest, stage receipts, transfer receipts, receiver inventories, partition/page/cursor ranges, counts, digest sets or authenticated range proofs, known exclusions, retry/replay records and unresolved differences.

CSRR outcomes include RECONCILED_BOUNDED, RECONCILED_WITH_DECLARED_GAPS, PARTIAL, FORKED, CONFLICTED, UNKNOWN and FAILED. Count equality alone is insufficient; exact identity/range/digest correspondence is required.

### 3.5 Evidence Chain Closure Proof (ECCP)

ECCP proves closure of a declared evidence custody path over a fixed boundary. It binds ETM, all required ESR/EHR records, transformation lineage, CSRR, schema/canonicalization profiles, trust appraisal, snapshot identifiers, inventory/query boundary, expected stage graph and residual unknowns.

ECCP assurance levels:

- ECCP-MACHINE-BOUNDED: machine-verifiable over a fixed declared stage/inventory/query boundary;
- ECCP-INDEPENDENTLY-ATTESTED-BOUNDED: independently checked against that declared boundary;
- ECCP-PARTIAL: some required stages, records or ranges are missing;
- ECCP-OPEN: the boundary or expected stage set is not closed;
- ECCP-FORKED: incompatible custody branches exist;
- ECCP-FAILED: proof validation failed.

Even ECCP-MACHINE-BOUNDED does not prove that the declared system inventory includes every real-world processing path.

### 3.6 Audit Commitment Record (ACR) and Witness Observation Receipt (WOR)

ACR commits an append-only audit checkpoint: log identity/generation, sequence/range, Merkle root or equivalent authenticated structure, schema/profile, previous checkpoint, time interval, signer and retention policy. WOR records an independent witness's observation of an ACR checkpoint and its own witness sequence/generation.

A witness receipt proves observation of a checkpoint, not truth of the underlying event or completeness of the source. Multiple witnesses sharing the same operator, cloud account, time source or KMS are not necessarily independent. Split-view detection requires gossip or cross-witness comparison; a partitioned witness network cannot claim global detection.

### 3.7 Custody Exception and Dispute Record (CEDR)

CEDR immutably records missing, late, duplicated, conflicting, rejected, altered or unverifiable handoffs; the exact scope and interval; affected descendants; dispute submissions; evidence examined; resolution authority; unresolved positions; and whether a replacement chain was established.

Resolution never overwrites original receipts. A corrected or re-derived evidence object receives a new EOI and new chain; the old chain remains historically inspectable subject to lawful retention and erasure constraints.

## 4. End-to-end custody state machine

Evidence lifecycle:

`SOURCE_CREATED → SOURCE_SEALED → HANDOFF_PREPARED → RECEIVER_ACKNOWLEDGED → RECEIVER_DURABLE → STAGE_VALIDATED → DERIVED_OR_FORWARDED → RECONCILED → APPRAISED → CLAIM_BOUND`.

Exceptional states include:

`PARTIAL`, `REJECTED`, `QUARANTINED`, `CUSTODY_UNKNOWN`, `GAP_DETECTED`, `FORK_DETECTED`, `REPLAY_SUSPECTED`, `SEMANTIC_MISMATCH`, `AUTHORITY_UNKNOWN`, `RETENTION_EXPIRED`, `ERASURE_PENDING`, `ERASED_WITH_RECEIPT` and `HISTORICAL_ONLY`.

These are custody states, not scientific truth or authorization states. A record can be `RECEIVER_DURABLE` but scientifically invalid; a claim can remain historically valid while its payload is lawfully erased and no longer reproducible.

### 4.1 Stage transition requirements

Every transition must validate the predecessor digest, exact EOI, generation, tenant/domain, purpose, scope, schema and allowed next-stage policy. The receiver must verify sender authority and its own admission to receive the data. A stage cannot advance from UNKNOWN or missing predecessor state by assuming success.

### 4.2 Retry and idempotency

Every transfer attempt has a unique attempt ID and stable logical object identity. Retry may create another receipt but must not silently create a second logical evidence object. Consumers deduplicate by immutable event/EOI identity and preserve duplicate attempts for audit. If sender cannot determine whether receiver persisted a payload, state is HANDOFF_UNKNOWN; blind retry is prohibited unless the receiver contract supports durable idempotency and status lookup.

Exactly-once delivery is not claimed unless the sender, transport, receiver and durable store provide a shared, tested idempotency contract covering the full retry horizon. In ordinary distributed systems, receipts establish at-least-once/at-most-once properties only within their stated boundary.

## 5. Cross-system consistency without a fictional global order

### 5.1 Per-authority sequence and causal links

Each authority maintains its own generation and monotonic sequence. Source sequence, collector sequence, broker offset, database commit sequence, audit log sequence, witness sequence and EFA partition sequence are distinct namespaces and cannot be compared numerically.

Cross-system order is established through authenticated causal links: parent receipt digest, transfer attempt ID, source/receiver acknowledgement, transaction reference, checkpoint inclusion and explicit dependency edges. Where no causal relation exists, events remain unordered.

### 5.2 Consistent-cut certificate

A Cross-System Consistent Cut Certificate (C4) binds:

- participating authority/system identities and generations;
- per-system sequence ranges and checkpoint roots;
- causal dependency edges and required predecessor closure;
- snapshot/transaction identifiers and capture intervals;
- known in-flight messages and unresolved transfers;
- partition membership and unavailable partitions;
- clock uncertainty intervals, used only for temporal compatibility;
- exact object set and query/selector used to enumerate it;
- proof method and residual unknowns.

A valid cut must be downward-closed under declared causal dependencies: if an included event depends on a predecessor, that predecessor or a verifiable equivalent must be included. A cut cannot omit an in-flight handoff and still claim complete end-to-end closure.

### 5.3 Multi-authority partitions

Do not manufacture one global total order across independent systems. Partition by authority, tenant/domain, resource scope and transaction boundary. If a business action spans partitions, require the existing multi-partition atomic fence or report CROSS_PARTITION_ATOMICITY_UNAVAILABLE. A global digest over concatenated local logs does not prove that the logs represent one consistent cut.

### 5.4 Snapshot and lineage binding

ECCP and C4 must bind the exact cross-source snapshot closure, data versions, measurement mapping, formula/claim dependencies, schema and policy generations. A locally consistent database snapshot does not imply a globally consistent cut across object storage, broker, telemetry, audit and identity systems.

## 6. Transformation and semantic lineage

Every transformation is a first-class derived object. Its lineage record binds exact parent EOIs, code/build/dependencies, configuration, schema/canonicalization, policy, execution identity, deterministic or stochastic parameters, external inputs, output EOI, counts, exclusions, errors and reproducibility limits.

Transformation classes include byte-preserving transfer, canonicalization, parsing, normalization, filtering, redaction, aggregation, sampling, enrichment, correlation, model inference, scientific computation, export and deletion. Each class has explicit preservation semantics:

- BYTE_PRESERVING: output bytes equal input bytes under stated encoding;
- LOSSLESS_SEMANTIC: a proof establishes equivalence within a declared domain;
- SEMANTIC_NARROWING: output retains only a subset of input meaning/scope;
- LOSSY_TRANSFORM: information is removed or approximated;
- DERIVED_INFERENCE: output is a new claim, not a copied source fact;
- UNVERIFIABLE_TRANSFORM: required inputs or rules are unavailable.

Filtering and sampling must record the exact predicate, rate, seed, time window, dropped count and selection mechanism. Redaction records the field-level transformation and privacy authority but must not leak the removed value into audit metadata. Aggregation cannot be reversed unless the source payload is retained lawfully and sufficient lineage exists.

A transformation cannot inherit the parent's authority or epistemic status automatically. It must state which properties are preserved, narrowed, lost or newly asserted.

## 7. Completeness, omission and anti-equivocation

### 7.1 Declared boundary

Every completeness claim specifies inventory boundary, query, selector, schema, index/build version, snapshot, partition set, expected sequence ranges, exclusions, late-arrival horizon and validation method. The proof covers only that declared boundary.

### 7.2 Enumeration proof

Use authenticated ordered-set/range proofs, snapshot-bound query attestations, source-signed manifests or independently witnessed checkpoints where available. A plain list digest proves integrity of the supplied list, not that omitted members do not exist. A Merkle inclusion proof proves membership, not complete enumeration.

### 7.3 Anti-equivocation

Same EOI/sequence with different digest, same checkpoint generation with conflicting roots, incompatible parent links, or two receivers reporting different payloads for one transfer attempt trigger FORK_DETECTED or CEDR. Do not select the newest timestamp or highest sequence as automatically authoritative.

### 7.4 Late evidence and replay

Keep event/effective time, source creation time, send time, receiver time, durable persistence time and ingestion time distinct. Late records append a new receipt and may trigger reappraisal. Replayed records retain original identity and are labeled as replay; they must not be reinterpreted as fresh evidence.

## 8. Non-repudiation and accountability boundaries

Non-repudiation requires more than a signature. The record must bind signer identity, credential/key generation, authority scope, signing service, key custody, challenge or transaction context, signed bytes, signature algorithm, validation time, revocation state, trust policy and independent timestamp/checkpoint evidence.

Even then, the defensible statement is bounded: the specified key or signing service produced or authorized the signature under the stated controls. It does not by itself prove which human initiated the action, that the human intended the semantic consequence, that credentials were not shared, or that the signer had legitimate organizational authority.

For high-impact approvals, bind authenticated actor identity, role/mandate version, purpose, exact payload digest, approval UI/context version, challenge nonce, decision, conflict-of-interest status, separation-of-duties checks and revocation/freshness. Preserve the difference between authenticated, authorized, informed, and accountable.

Where a key is compromised, determine the uncertain compromise interval and affected signing service/build. Do not retroactively invalidate all signatures without scope analysis; do not assume signatures before discovery are valid if the compromise interval is unknown. Use historical re-appraisal and preserve original records.

## 9. Audit log architecture and operational controls

Audit logs are security-sensitive evidence systems, not ordinary debug logs. They require:

- append-only logical records and tamper-evident checkpoints;
- per-tenant/domain partitioning and least-privilege read access;
- separate audit writer, storage administrator and witness responsibilities;
- independent checkpoint publication and anti-rollback client state;
- durable retention and backup/replication evidence;
- query and export lineage, including pagination and filters;
- explicit handling of clock uncertainty and sequence gaps;
- privacy minimization, redaction and deletion receipts;
- alerting on missing heartbeats, frozen checkpoints, split views and unexplained gaps;
- independent restore and reconciliation exercises.

An immutable log can immutably preserve false or incomplete records. Audit integrity does not prove source truth or completeness. Monitoring that shares the same compromised control plane may fail in common mode.

## 10. Privacy, deletion and retention

Custody metadata can itself be personal or linkable data. EOI, digest, actor identity, IP address, asset topology, event timing and lineage may reveal sensitive relationships. Apply purpose-bound access, data minimization, tenant isolation, field-level retention and lawful deletion.

Separate payload deletion, derived-object deletion, index/cache deletion, backup expiry, tombstone propagation, cryptographic erasure and audit receipt retention. A deletion receipt proves only the declared recipient/system acknowledged the specified deletion operation; it does not prove every replica or offline export is erased unless those recipients are enumerated and independently reconciled.

Legal hold is a separate authority and scope. If a lawful deletion removes data required for scientific replay, retain only permitted minimal evidence and downgrade reproducibility/epistemic status honestly. Do not preserve raw sensitive payload solely to make the chain look complete.

## 11. Integration with existing ADGI contracts

This specification composes with, and does not replace:

- Evidence Lineage Migration, Quarantine and Closure: typed lineage, impact propagation, quarantine and claim-specific revalidation.
- Cross-Source Snapshot Closure: C0-C3 closure, SCC, temporal and estimand compatibility.
- Runtime Sensor Evidence Integrity, Coverage and Multi-Source Independence: SIR/SRER/MCM/CPM/CCR/SCIR/OIM/NOP.
- Cross-Generation Revocation and Late Evidence Lineage: generation bridges, typed impact, late events and no authority resurrection.
- Typed Authority Event Enforcement and Enforcement Completeness: source authority, TED/ICP, EFA barriers and applied receipts.
- Long-Term Proof Preservation and Cross-Verifier Semantic Consistency: EPM, VPM, VER, VRB, historical validation and semantic migration.
- OGM Runtime Compatibility: Claim/Revision/Run/Handle identities, Outbox and Admission Fence boundaries.

ETM/ESR/EHR/ECCP do not replace TED/ICP/ABR or EFA receipts. Evidence custody proves how data moved; enforcement receipts prove how a specific authority directive was applied. A complete evidence chain cannot grant permission or clear a barrier.

## 12. Failure handling and hard stops

Return CUSTODY_UNKNOWN, PARTIAL, FORKED or CONFLICTED when a required stage receipt is missing; a receiver cannot prove durable persistence; payload digest differs; schema/canonicalization is ambiguous; sequence range is incomplete; snapshot is not causally closed; a transfer outcome is unknown; authority or tenant scope mismatches; a parser silently discards data; a witness checkpoint forks; retention/deletion has broken required lineage; or the declared inventory boundary is open.

For U3/U4 uses, missing custody at a required evidence stage, unresolved equivocation, unbounded completeness, stale trust, unknown authority or cross-partition inconsistency is a hard stop for the affected scope. Human approval cannot repair a missing cryptographic or causal predecessor. U0/U1 historical inspection may proceed with explicit uncertainty and no current authorization effect.

## 13. Adversarial acceptance scenarios

1. Sensor signs digest A but collector stores payload B.
2. Collector ACKs receipt before durable persistence; storage later loses the object.
3. Broker retries a batch and creates duplicate logical evidence identities.
4. Sender times out after receiver persists; blind retry creates a second downstream action.
5. Parser drops an unknown field without recording a transformation.
6. Canonicalizer changes Unicode or numeric meaning while preserving an incorrectly reused object ID.
7. Same EOI appears with two different content digests.
8. Two receivers report different payloads for one transfer attempt.
9. Merkle inclusion proof is incorrectly presented as proof of complete enumeration.
10. A list digest omits one event and is claimed to prove no omission.
11. Cross-system logs are concatenated by timestamp despite clock uncertainty.
12. A consistent cut omits an in-flight handoff predecessor.
13. A local database snapshot is mistaken for a cross-system global snapshot.
14. Two authority sequences are numerically compared despite separate sequence domains.
15. Witnesses share one KMS and are counted as independent.
16. Witness network partition hides a split view while global consistency is claimed.
17. Audit log is append-only but source records are forged before ingestion.
18. A compromised collector signs false durable receipts.
19. A signer key is compromised and all historical records are invalidated without interval analysis.
20. A valid signature is treated as proof of a human's informed intent.
21. A transfer crosses tenant boundaries with matching content digest but mismatched purpose.
22. A data redaction removes a field needed for asset-generation binding.
23. Deletion receipt covers primary database but omits replicas, cache and offline export.
24. Backup restore reintroduces an erased payload without applying tombstones.
25. Late evidence is assigned ingestion time as event time.
26. Replayed evidence is presented as a fresh observation.
27. A filter excludes high-risk event types but the output is called complete.
28. A sampled stream is used to prove deterministic absence.
29. One stage changes policy generation without invalidating the old appraisal.
30. A derived inference inherits source authority without a new appraisal.
31. An export loses pagination cursor state but reports successful completion.
32. A downstream Claim binds a digest but not the exact schema or canonicalization profile.
33. Audit checkpoint is rolled back to an older valid signature.
34. A system restores an old log head after disaster recovery and hides later records.
35. An outbox event is delivered twice and consumer ignores aggregate version.
36. A custody chain is complete but the original source inventory is incomplete.
37. An evidence chain is cryptographically intact but scientifically semantically wrong.
38. A complete custody chain is incorrectly used as current execution authorization.
39. An EFA barrier receipt is mistaken for proof that source evidence was complete.
40. A legal hold is used to retain unrelated sensitive telemetry beyond purpose and scope.

Every scenario must specify expected EOI, stage receipt graph, guarantee vector, custody state, allowed use tier, prohibited inference and audit artifacts.

## 14. Research references

These are design anchors only; they do not prove ADGI implementation or conformance:

- IETF RFC 9334, Remote ATtestation procedureS (RATS) Architecture: https://www.rfc-editor.org/rfc/rfc9334
- IETF RFC 9162, Certificate Transparency Version 2.0: https://www.rfc-editor.org/rfc/rfc9162
- NIST SP 800-92, Guide to Computer Security Log Management: https://csrc.nist.gov/pubs/sp/800/92/final
- NIST SP 800-53 Rev. 5, Security and Privacy Controls for Information Systems and Organizations: https://csrc.nist.gov/pubs/sp/800/53/r5/upd1/final
- The Update Framework (TUF): https://theupdateframework.io/
- OpenTelemetry specifications: https://opentelemetry.io/docs/specs/

**Freeze:** research-only. No code, tests, CI, PR, merge or deployment. Implementation readiness remains NOT READY until schemas, authorities, storage, verifier behavior, failure handling, privacy controls, operational ownership and adversarial tests are specified and independently validated.

## Related research update — evidence-chain incident recovery

See [Evidence Chain Incident Containment, Reconstruction and Historical Re-Appraisal](causal-transportability-evidence-chain-incident-containment-reconstruction-and-historical-reappraisal-v1.md). ECIM/RBM/ECRR/HERR/RAC compose with EOI/ETM/ESR/EHR/CSRR/ECCP: reconstruction creates a new generation and custody chain, never rewrites the original. A complete replacement chain does not prove that the original source population was complete.