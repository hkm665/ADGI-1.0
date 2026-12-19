# Evidence Chain Incident Containment, Reconstruction and Historical Re-Appraisal

**Status:** Research specification / normative proposal  
**Version:** 1.0  
**Implementation status:** Not implemented.

## 1. Executive conclusion

Restoring service availability is not the same as restoring evidence trust. Rebuilding a collector does not repair missing source events; restoring a database does not prove its contents are complete; rotating a key does not establish which historical signatures were produced before compromise; and constructing a new custody chain does not retroactively close gaps in the old chain.

Recovery is a scoped, evidence-preserving, generation-changing process with five distinct outcomes:

1. **Containment:** stop further trust propagation and prevent affected evidence from authorizing high-impact use.
2. **Impact closure:** enumerate affected identities, generations, time intervals, sequence ranges, partitions, descendants, replicas and recipients, while explicitly retaining unknowns.
3. **Clean reconstruction:** rebuild the affected collection/custody path from independently trusted inputs in a clean environment.
4. **Historical re-appraisal:** classify each affected evidence object and dependent Claim/Revision without overwriting original records.
5. **Scoped reactivation:** activate only the newly validated generation, exact partitions and approved purposes; leave unresolved ranges quarantined.

No recovery phase may convert UNKNOWN to PASS by operator assertion, timestamp selection, majority vote, or successful service restart.

## 2. Incident taxonomy and recovery domains

An incident is classified by the earliest potentially compromised boundary and all downstream dependencies. Types are not mutually exclusive:

- SOURCE_SENSOR_COMPROMISE
- ASSET_IDENTITY_OR_GENERATION_FAILURE
- COLLECTOR_OR_FORWARDER_COMPROMISE
- BROKER_OR_TRANSPORT_INTEGRITY_FAILURE
- PARSER_OR_NORMALIZER_SEMANTIC_COMPROMISE
- STORAGE_OR_INDEX_TAMPERING
- QUERY_OR_EXPORT_OMISSION
- AUDIT_LOG_OR_WITNESS_SPLIT_VIEW
- SIGNING_KEY_OR_IDENTITY_COMPROMISE
- TIME_AUTHORITY_OR_SEQUENCE_ROLLBACK
- VERIFIER_OR_REFERENCE_VALUE_COMPROMISE
- CROSS_SYSTEM_CUSTODY_FORK
- BACKUP_RESTORE_OR_TOMBSTONE_REPLAY
- UNKNOWN_OR_COMPOUND_INCIDENT

The recovery domain must identify the affected component generation, authority, tenant/domain, asset generation, purpose, stream, schema, policy, key, build, time interval, partitions and descendants. A component name alone is not a recovery scope.

### 2.1 Distinct compromise boundaries

Do not treat these as one generic compromised state:

- source observation compromised;
- sensor signing key compromised;
- sensor process/runtime compromised;
- collector accepted or transformed evidence incorrectly;
- transport/broker lost, duplicated or reordered records;
- parser changed meaning;
- storage/index omitted or altered records;
- audit checkpoint/witness equivocated;
- identity/authority metadata was invalid;
- verifier or reference values were poisoned;
- evidence was lawfully erased or retention-expired.

Each boundary has a different impact graph and recovery proof. A collector compromise does not automatically prove the source sensor was compromised; a valid source signature does not prove collector completeness; a parser compromise may invalidate semantic interpretation while leaving raw source bytes intact.

## 3. Typed recovery objects

### 3.1 Evidence Chain Incident Manifest (ECIM)

ECIM is the immutable incident root record. It binds incident ID/type, discovery authority, reporting identity, detection and suspected time intervals with uncertainty, affected tenants/domains/resources/asset generations/purposes, suspected component/key/build/config/policy/runtime generations, source and downstream EOI/ETM/ESR/EHR/CSRR/ECCP references, sequence/checkpoint ranges, partitions and inventory/query boundaries, competing hypotheses, containment directives and TED/ICP/EFA receipts, preservation/privacy/retention constraints, exclusions and residual unknowns.

ECIM is a case boundary, not proof that the incident scope is complete.

### 3.2 Evidence Quarantine Decision (EQD)

EQD is a typed decision for a precise evidence scope. It records reason, affected use tiers, lineage descendants, decision authority, policy generation, effective interval and review conditions.

Dispositions:
- QUARANTINE_HARD_BLOCK: no current use except controlled forensic handling;
- QUARANTINE_HIGH_IMPACT: U3/U4 prohibited; U0/U1 historical inspection may be allowed with warning;
- QUARANTINE_SEMANTIC: raw bytes may be retained, derived interpretation blocked;
- QUARANTINE_AUTHORITY: content may be intact, but authority or scope is unproven;
- QUARANTINE_CUSTODY: required custody transitions are missing, forked or ambiguous;
- QUARANTINE_PRIVACY: access/use restricted pending lawful minimization, deletion or legal-hold resolution;
- NO_QUARANTINE_WITH_BOUNDED_REASON: independently proven outside the incident scope.

Quarantine is not deletion and is not a finding that evidence is false. It is deny-monotonic for its exact scope; a generic later ALLOW cannot erase it.

### 3.3 Recovery Boundary Manifest (RBM)

RBM defines the exact reconstruction boundary: systems, partitions, tenants, object types, generations, sequence ranges, schemas, keys, builds, dependencies, time intervals, inventories and query selectors. It records included, excluded, unavailable and unknown items.

A recovery boundary cannot be declared closed solely because a service restarted. Closure requires source and downstream inventories, reverse dependency traversal and reconciliation of known in-flight transfers.

### 3.4 Clean Reconstruction Record (CRR)

CRR records clean environment identity/generation, independently established trust roots/bootstrap path, source/build/compiler/dependency/artifact digests, configuration/schema/canonicalization/parser/policy/reference-value generations, operator separation-of-duty evidence, hardware/firmware/boot/runtime measurements, network/identity/KMS/time/storage/recovery dependencies, validation corpus and independent appraisal, contaminated inputs excluded and residual dependency risks.

A clean destination does not make imported data clean. Every imported object retains its source lineage and quarantine/appraisal status.

### 3.5 Evidence Chain Reconstruction Record (ECRR)

ECRR binds the original chain and replacement chain without rewriting either. It records original EOI and custody identifiers, new EOI/generation and ETM/ESR/EHR receipts, raw bytes or canonical representation used, reconstruction source (original source, independent replica, backup, re-export, re-observation or derivation), byte and semantic comparisons, missing intervals, unrecoverable objects, duplicates, replayed records and conflicts, old-to-new identity mapping, independent verifier results and residual unknowns.

A reconstructed record must never claim to be the original observation. If original bytes are unavailable, a re-observation is a new event, not reconstruction of the past.

### 3.6 Historical Evidence Re-Appraisal Record (HERR)

HERR creates an immutable new assessment for each affected object or bounded cohort. It binds incident, original evidence, prior appraisal, current trust policy, verifier RCT/VPM, reference values, evidence availability, reconstruction records and dependent Claim/Revision.

Outcomes:
- VALIDATED_UNAFFECTED_BOUNDED
- VALIDATED_AFTER_INDEPENDENT_RECONSTRUCTION
- VALID_WITH_SEMANTIC_NARROWING
- RE_DERIVATION_REQUIRED
- PARTIAL_IDENTIFICATION_ONLY
- HISTORICAL_ONLY
- REPRODUCTION_UNAVAILABLE
- REJECTED_AS_UNTRUSTWORTHY
- UNKNOWN_IMPACT
- CONFLICTED_REQUIRES_ADJUDICATION

These outcomes apply per object/scope. One incident may yield different results across partitions and time ranges.

### 3.7 Recovery Activation Certificate (RAC)

RAC is a scoped activation record, not a bearer authorization token. It binds exact new generation, CRR/ECRR/HERR sets, RBM closure level, trust generation, verifier profile, policy generation, freshness, residual unknowns, approved use tiers, tenant/domain partitions, EFA recovery receipts and monitoring/rollback triggers.

RAC cannot activate unresolved or excluded partitions. It cannot grant an action that current PA/EFA policy does not independently authorize.

## 4. Recovery lifecycle and ordering

The lifecycle is:

DETECTED → CONTAINMENT_PENDING → CONTAINMENT_FENCED → IMPACT_ENUMERATION → QUARANTINE_APPLIED → RECOVERY_BOUNDARY_REVIEWED → CLEAN_ENVIRONMENT_BUILT → RECONSTRUCTION_VALIDATED → HISTORICAL_REAPPRAISAL → SCOPED_ACTIVATION_PENDING → SCOPED_ACTIVE

Exceptional states include CONTAINMENT_UNKNOWN, PARTIALLY_FENCED, IMPACT_CLOSURE_PARTIAL, RECOVERY_BOUNDARY_OPEN, CLEAN_BOOTSTRAP_UNVERIFIED, RECONSTRUCTION_PARTIAL, HISTORICAL_REAPPRAISAL_CONFLICTED, ACTIVATION_BLOCKED, ROLLBACK_TO_QUARANTINE and EXTERNAL_BOOTSTRAP_REQUIRED.

### 4.1 Phase A — contain

1. Preserve original evidence and incident artifacts subject to privacy/legal constraints.
2. Freeze affected issuer, key, build, parser, policy, collector, verifier or storage generations as applicable.
3. Prevent affected evidence from entering new U3/U4 decisions.
4. Apply typed authority events through source authority → ICP → EFA fence → source activation.
5. Record per-partition EFA receipts and unresolved partitions.
6. Stop automatic cleanup, compaction, retention expiry or backup restore from destroying incident evidence until lawful preservation rules are evaluated.
7. Do not stop unrelated partitions unless dependency analysis shows common-mode impact.

If EFA enforcement cannot be confirmed, the affected scope is CONTAINMENT_UNKNOWN or PARTIALLY_FENCED; it is not safe to report containment complete.

### 4.2 Phase B — enumerate impact

Enumerate both upstream and downstream: affected sensor/asset/workload generations; signing keys, credentials, IdP/KMS, build and deployment generations; collector, broker, parser, normalizer, query and export paths; storage replicas, indexes, caches, backups and offline exports; receipts, checkpoints, claims, revisions, appraisals and decisions; all consumers and relying parties; sequence gaps, forks, replay windows and late-arriving records.

Use fixed snapshots, authenticated range proofs and independent inventories. A list of known affected objects does not prove completeness. If an inventory/control plane is itself in the incident dependency closure, it cannot be the sole completeness oracle.

Classify each item as confirmed affected, confirmed unaffected within a bounded proof, potentially affected, not enumerated, inaccessible, conflicting, or deleted/expired and no longer reproducible. Do not silently treat inaccessible or missing as unaffected.

### 4.3 Phase C — quarantine and preserve

Quarantine exact scope and descendants. Propagate typed impact dimensions independently: byte integrity, origin, authority, semantic validity, chronology, coverage/completeness, privacy, runtime and operational availability.

Preserve original bytes and receipts when lawful. Where retention or privacy rules require deletion, create only the legally permitted minimal tombstone/receipt and explicitly downgrade reproduction capability. Do not retain sensitive payload solely to make recovery easier.

### 4.4 Phase D — clean-room reconstruction

Rebuild only after clean-room bootstrap and independent trust-root requirements are met. Do not import mutable state, executable code, credentials, configuration or policy from the contaminated domain without independent appraisal.

Import evidence in quarantine. Verify raw bytes/digest, signature/key validity under historical time and compromise interval, source authority/scope, schema/canonicalization, custody receipts/predecessor closure, sequence/checkpoint continuity, privacy/tombstone state, semantic and scientific dependencies.

Where the old collector or parser is suspect, preserve raw source payload and reprocess it with a new independently appraised build. The new output receives a new EOI and explicit derivation edge. If raw payload is missing, no parser can recreate lost original semantics with certainty.

### 4.5 Phase E — historical re-appraisal

Re-appraise evidence and dependent Claims at the smallest defensible scope. Do not invalidate all history by default, and do not trust all pre-discovery history by default.

For each object, independently answer:
1. Are bytes intact?
2. Is origin authentic for the claimed source?
3. Was the source authorized for this scope and time?
4. Is custody closed?
5. Is semantic interpretation valid under the correct schema/profile?
6. Is observation coverage and event completeness adequate?
7. Are timestamps and ordering supportable?
8. Are dependencies independent enough for intended use?
9. Is evidence still available and lawfully usable?
10. Does the Claim/Revision remain scientifically identified and transportable?

A change in one answer does not automatically determine all others. Parser compromise may leave raw bytes intact but invalidate downstream semantics; storage omission may make completeness unknown without proving retained records false.

### 4.6 Phase F — scoped reactivation

Reactivate only after clean environment/bootstrap is independently validated; RBM closure level is explicit; new evidence-chain generation is fixed; HERR results exist for affected objects; current policy and verifier profiles are adopted by actual workers; trust/time/revocation/reference values are fresh; EFA recovery coverage is confirmed for every required partition; unknowns are excluded; canary and independent monitoring are in place.

Activation is partitioned. A recovered partition cannot imply fleet-wide recovery. A later discovery can reopen the incident and create a new HERR/RAC; prior records remain immutable.

## 5. Reconstruction rules by failure mode

| Failure mode | What may be reconstructed | What cannot be inferred |
|---|---|---|
| Sensor key compromised | Key history, bounded signature interval, independently sourced observations | Every signed event is false or every earlier event is valid |
| Sensor runtime compromised | New sensor generation and future observations; retained raw events may be re-appraised | Missing pre-ingestion events can be recreated |
| Collector compromised | Reprocess retained raw payload through clean parser/collector | Unretained or suppressed source events are recovered |
| Broker loss/reorder | Reconcile producer/consumer ranges and retained replicas | ACK proves durable storage |
| Parser/normalizer compromised | Reparse preserved raw bytes under new profile | Old derived meaning remains valid without re-appraisal |
| Storage/index tampering | Restore from independently verified replicas/checkpoints and reconcile | Backup integrity proves inventory completeness |
| Query/export omission | Re-run fixed query against closed snapshot and compare authenticated ranges | Old partial export digest proves completeness |
| Audit split-view | Compare independent witness checkpoints and preserve both branches | Timestamp or majority vote chooses the true branch |
| Time authority compromised | Reconstruct bounded intervals from independent clocks/monotonic sequence | Exact wall-clock ordering is always recoverable |
| Identity/authority compromised | Re-evaluate historical scope and authority generations | Content integrity proves historical authorization |
| Verifier/reference values poisoned | Re-appraise with independently reconstructed references and verifier | Agreement among dependent verifiers is independent confirmation |
| Backup restored after erasure | Reapply verified tombstones and reconcile replicas/exports | Restored data is lawful because backup is intact |

## 6. Recovery assurance vector

Recovery reports independent dimensions, not one score:

- CONTAINMENT_COVERAGE
- IMPACT_ENUMERATION_CLOSURE
- CLEAN_BOOTSTRAP_ASSURANCE
- DEPENDENCY_INDEPENDENCE
- RAW_EVIDENCE_PRESERVATION
- CUSTODY_CHAIN_CLOSURE
- RECONSTRUCTION_FIDELITY
- SEMANTIC_REVALIDATION
- HISTORICAL_AUTHORITY_VALIDITY
- TEMPORAL_RECONCILIATION
- PRIVACY_AND_ERASURE_COMPLIANCE
- EFA_ENFORCEMENT_COVERAGE
- FLEET_ADOPTION_AND_FRESHNESS
- RESIDUAL_UNKNOWN_SCOPE

Each dimension has its own proof, level and evidence. A failed hard dimension cannot be compensated by high values elsewhere.

## 7. Recovery and activation assurance levels

- R0_UNCONTAINED: incident or impact scope unresolved; no current high-impact use.
- R1_CONTAINED_BOUNDED: affected scope fenced within a declared boundary; unknown partitions excluded.
- R2_RECONSTRUCTED_PARTIAL: clean reconstruction exists but some evidence or ranges are missing.
- R3_REAPPRAISED_BOUNDED: specified evidence and Claims have independent historical re-appraisal over a closed boundary.
- R4_SCOPED_REACTIVATED: exact new generation/partitions/use tiers activated under current policy and EFA receipts.
- R5_FLEET_RECOVERY_ATTESTED: independently attested fleet inventory and adoption closure, with bounded residual unknowns.

R5 is bounded by the stated inventory/query and attestation assumptions; it does not claim that no undiscovered systems exist. U3/U4 require at least R4 plus their own decision-policy and scientific admissibility gates. R0–R3 cannot authorize high-impact dispatch.

## 8. Recovery independence and common-mode risks

A recovery environment is not independent merely because it uses a new account, region, vendor or cluster. The dependency graph must include people/legal entities/administrators/emergency roles; IdP/SSO/SCIM, KMS/HSM and cloud organization/control plane; repositories, CI, compiler, package registry and build attestations; hypervisor, firmware, kernel, network, DNS and time; backup, replication, storage, audit, witness and monitoring; policy, reference values, schema, parser and verifier; recovery bootstrap channels and offline credentials.

Compute shared dependency cut sets between compromised and recovery environments. If supposedly independent paths share one administrator, identity provider, cloud root, signing service or build pipeline, independence is not established.

Where all operational and recovery anchors are compromised, do not self-certify recovery. Maintain quarantine and require independently governed out-of-band bootstrap, consistent with the existing trust-root recovery contract.

## 9. Cross-generation and late evidence

All recovery records are generation-bound. A retired or compromised generation may submit historical evidence candidates but cannot issue current ALLOW, clear an EFA barrier, activate a new verifier/reference-value profile, authorize current dispatch or declare its own incident resolved.

Late evidence is appended with event/effective time, creation time, ingestion time and clock uncertainty kept distinct. It may change impact enumeration or historical appraisal and trigger a new incident revision. It cannot rewrite the prior recovery record.

A new generation must be accepted by the current generation through an explicit bridge policy. Historical key validation and current authorization are separate decisions.

## 10. Claim and decision impact

Recovery is not complete until dependent Claim/Revision and decision outputs are assessed.

- Claim content is immutable; corrected interpretation produces a new Revision.
- If evidence is no longer reproducible, state REPRODUCTION_UNAVAILABLE; do not silently retain high epistemic assurance.
- If identification assumptions fail, recompute the identified set or mark UNIDENTIFIED/PARTIALLY_IDENTIFIED as appropriate.
- If source population or target-environment mapping changed, re-evaluate transportability rather than merely rerunning the old estimator.
- If only a subset of strata/partitions remains valid, narrow scope explicitly.
- Historical decision records remain auditable but cannot be treated as current permission.
- A prior human approval is invalidated when any approval-bound evidence, scope, policy, verifier or risk field changes.

Scientific validity, decision risk and operational admission remain separate. Recovery cannot bypass the Transportability Compiler or Decision Layer.

## 11. Privacy, deletion and forensic preservation

Incident response does not suspend data minimization. For each object, classify whether raw payload, metadata, digest, actor identity, topology, receipt, tombstone or derived output may be retained and for how long.

Deletion and legal hold are independent typed authorities. If data must be erased, preserve only lawful minimal evidence of the operation. Backups and offline exports must receive tombstone reconciliation before restored data becomes available. A deletion receipt is bounded to its named recipient and operation; it is not proof of global erasure unless recipient inventory is closed and independently reconciled.

## 12. Monitoring after reactivation

Scoped activation requires continuous detection for generation rollback or old-worker reappearance; sensor/collector sequence gaps and frozen checkpoints; parser/schema/config drift; new custody forks or digest mismatches; late revocation/evidence; offline nodes and stale attestations; unenumerated assets/partitions/consumers; EFA coverage loss or partial fence; privacy/tombstone replay; divergence between expected and observed fleet adoption.

A monitoring signal sharing the compromised control plane cannot be the sole recovery watchdog. Define independent escalation and re-quarantine paths. Automatic expiry of a recovery certificate does not clear a quarantine barrier.

## 13. Adversarial acceptance scenarios

1. Collector is rebuilt cleanly but old raw event queue was truncated.
2. A new sensor generation reuses the compromised private key.
3. Recovery inventory is sourced only from the compromised cloud control plane.
4. A backup is byte-intact but omits an entire broker partition.
5. A restored backup reintroduces data already erased by tombstone.
6. Old parser output is retained as if produced by the new parser.
7. New parser reprocesses only successful records and silently omits malformed payloads.
8. Source sequence restarts at zero after reimage without a new generation.
9. Same sequence range is claimed by two collector branches with different digests.
10. A valid signature predates discovery but falls inside an unknown compromise interval.
11. Operator selects the branch with the latest timestamp despite clock compromise.
12. Two recovery witnesses share the same KMS and administrator.
13. Clean-room build downloads dependencies from the compromised package registry.
14. New cloud account shares the same organization-level administrator.
15. New verifier uses poisoned reference values copied from the old environment.
16. A new verifier profile is approved but workers still load the old profile.
17. EFA fences only some partitions while recovery status says global complete.
18. One tenant is reconciled and another tenant inventory remains inaccessible.
19. Late evidence arrives after activation and changes the affected interval.
20. A retired generation attempts to clear a current quarantine barrier.
21. Recovery certificate expires and the system automatically clears quarantine.
22. A human approval is reused after evidence or policy digest changed.
23. Claim is left unchanged although recovered evidence changes its estimand population.
24. Partial recovery is reported as fleet-wide R5.
25. A service health check passes while custody checkpoint is frozen.
26. A monitoring agent shares the same compromised kernel as the recovered collector.
27. Forensic preservation retains unrelated secrets beyond lawful purpose.
28. Erasure removes the payload but the system continues to claim scientific replayability.
29. A compromised source authority signs its own impact closure proof.
30. An unavailable downstream recipient is silently excluded from impact enumeration.
31. Reconstructed records are assigned original event timestamps without uncertainty.
32. Re-observation is represented as reconstruction of an event that occurred in the past.
33. A recovered index is queried without checking the underlying storage snapshot.
34. A valid ECCP is treated as proof that the original source population was complete.
35. A clean deployment is activated before historical appraisal of affected Claims.
36. A rollback restores old binaries but leaves new trust metadata and cached permissions.
37. New generation is activated in one partition while stale workers remain in another.
38. A key rotation is treated as proof that the old key was never compromised.
39. An incident is closed despite unresolved split-view between witnesses.
40. An operator marks UNKNOWN impact as unaffected to meet recovery SLA.

Every scenario must specify expected ECIM/RBM, quarantine scope, evidence objects, custody and trust proofs, EFA receipts, HERR result, RAC disposition, residual unknowns and prohibited inferences.

## 14. Integration and normative precedence

This specification composes with Clean-Room Trust Reconstitution and Bootstrap; Independent Trust Recovery and Root Compromise; Evidence Lineage Migration, Quarantine and Closure; Cross-Generation Revocation and Late Evidence Lineage; End-to-End Evidence Custody, Receipts, Cross-System Consistency and Audit; Runtime Sensor Evidence Integrity, Coverage and Multi-Source Independence; Typed Authority Event Enforcement and Enforcement Completeness/Recovery Blast Radius; Cross-Source Snapshot Closure; Verifier Runtime Conformance and Adoption Proof; Long-Term Proof Preservation and Cross-Verifier Semantic Consistency; Implementation Readiness Audit.

Precedence:
1. Existing trust-root recovery rules govern bootstrap legitimacy and root compromise.
2. Existing typed authority/ICP/EFA rules govern containment and barrier enforcement.
3. Existing lineage/quarantine rules govern taint propagation and import handling.
4. Existing custody/ECCP rules govern stage receipts and chain closure.
5. This specification governs incident orchestration, reconstruction and historical re-appraisal.
6. Existing scientific and decision policies govern Claim/Revision admissibility and actions.

No clause here weakens existing hard stops. If documents conflict, preserve the stricter safety boundary and record a normative conflict for governance review; do not resolve by implementation convenience.

## 15. Implementation readiness gates

Before implementation freeze, define and independently validate canonical schemas and globally unique type URIs; identity/generation and collision/reuse rules; authority/signing policies; impact enumeration proofs and reverse dependency closure; quarantine/EFA integration including partial/unknown partitions; clean-room bootstrap and independence evidence; deterministic reconstruction and semantic migration contracts; historical re-appraisal and Claim/Revision impact rules; privacy/deletion/legal hold/retention; monitoring/re-quarantine/rollback; adversarial corpus and independent oracle; operational ownership, SLA, escalation and external bootstrap.

**Freeze:** research-only. This document does not assert that any recovery workflow, proof verifier, schema, EFA adapter or clean-room system has been implemented. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.


## Related research update — post-recovery continuous assurance

See [Post-Recovery Continuous Assurance, Drift Detection and Re-Quarantine](causal-transportability-post-recovery-continuous-assurance-drift-detection-and-requarantine-v1.md). RAC is only a scoped activation-time decision; ongoing eligibility requires AP-bound PRAP/CAO/AER, drift classification, freshness/freeze detection, fleet adoption and monitor independence. Re-quarantine must use typed authority and EFA ordering; monitoring alerts and SLOs are not enforcement proofs.