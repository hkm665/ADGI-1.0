# Post-Recovery Continuous Assurance, Drift Detection and Re-Quarantine

**Status:** Research specification / normative proposal  
**Version:** 1.0  
**Implementation status:** Not implemented.

## 1. Purpose and central rule

A Recovery Activation Certificate (RAC) establishes a bounded decision at an activation point. It does not prove that the recovered environment remains unchanged, that every worker continues to load the approved profile, that evidence feeds remain complete, or that trust dependencies remain uncompromised.

**Recovery is a time-bounded, scope-bounded state that must be continuously re-established—not a permanent property conferred by one successful activation.**

This specification defines post-recovery assurance as a continuing control loop over exact partitions, generations, evidence paths, runtime workers, trust dependencies and intended use tiers. It composes with the incident recovery contract, verifier runtime conformance, typed authority enforcement, epoch/snapshot protocol and implementation-readiness audit.

It does not turn telemetry into proof, a health score into authorization, or monitoring success into scientific validity.

## 2. Assurance subjects and partition model

The unit of continuous assurance is an Assurance Partition (AP):

AP = tenant + domain + resource/asset generation + evidence stream + custody path + verifier profile + policy generation + use tier + execution partition.

An AP may be subdivided where different collectors, storage replicas, verifier workers, authority domains, regions or provider routes have different dependencies or freshness. Every observation, alert, attestation, revalidation and re-quarantine action must bind an AP identity and generation. Cross-partition aggregation is a view, not a new global authority.

The partition inventory must enumerate source sensors and asset generations; collectors, forwarders, brokers, queues and transport routes; parsers, normalizers and schema/canonicalization profiles; object stores, databases, indexes, caches, replicas and backups; audit logs, checkpoints, witnesses and transparency monitors; verifier services, workers, scheduled jobs, batch paths and disaster-recovery nodes; trust roots, keys, IdP/KMS, policy and reference-value providers; admission coordinators, EFA partitions, controlled egress and provider routes; offline, paused, autoscaled, ephemeral and third-party consumers.

Inventory completeness is bounded by the declared control-plane and query scope. Unknown or unreachable nodes remain explicit; they are not presumed absent.

## 3. Typed assurance objects

### 3.1 Post-Recovery Assurance Profile (PRAP)

PRAP defines what must remain true for a named AP and use tier. It binds AP identity/generation; required assurance dimensions and mandatory evidence; maximum age/freshness for each evidence type; expected RCT/VPM/schema/canonicalization/policy/reference-value generations; required MCM and collection/custody coverage; trust-root and revocation checkpoints; required independent monitors and dependency separation; thresholds for warning, hold, quarantine and hard block; permitted degraded modes by use tier; revalidation cadence, challenge schedule and expiry/review triggers; policy authority, approval and change history.

A PRAP is versioned. A stricter or looser threshold is a normative/policy change, not a silent configuration edit. A PRAP cannot relax scientific hard stops or EFA barriers.

### 3.2 Continuous Assurance Observation (CAO)

CAO is an immutable observation bound to AP/generation, observer identity/build/runtime/trust state, observation method and exact query/measurement scope, source snapshot/checkpoint and time uncertainty, raw input digest and relevant receipt chain, measured values/coverage/exclusions, freshness/completeness result, dependency lineage and independence class, outcome/uncertainty/residual blind spots.

A CAO is an observation, not an authorization. A monitor's signature does not establish that its inventory is complete or that its sensor is semantically correct.

### 3.3 Assurance Evaluation Record (AER)

AER evaluates a set of CAOs against one exact PRAP version. It records per-dimension outcomes, missing/late/conflicting evidence, dependency closure, verifier runtime conformance, policy/trust generations, applicable use tiers and the decision to continue, warn, hold, quarantine or require revalidation.

AER is append-only. A later healthy result does not overwrite an earlier failure; it creates a new evaluation and may resolve a specific barrier under the relevant authority contract.

### 3.4 Drift Incident Record (DIR)

DIR records an observed or suspected deviation: drift type and earliest detected stage; AP, generations, time interval and affected dependency graph; expected versus observed tuple; detection source and limitations; impacted evidence, Claims, decisions, workers and provider routes; containment action, EFA barrier receipts and unresolved partitions; late evidence and retrospective impact updates.

A drift signal can be false positive or incomplete. DIR records the allegation and investigation; it is not itself proof of compromise.

### 3.5 Re-Quarantine Directive (RQD)

RQD is a typed, scoped instruction to return a previously active AP to a restricted state. It binds exact APs/generations, trigger and evidence references, affected use tiers/actions, typed impact dimensions, effective epoch and policy authority, source PREPARE / EFA FENCE COMMIT / source ACTIVATE receipts, treatment of in-flight operations and SEND_UNKNOWN, review/release criteria and residual unknowns.

RQD cannot be implemented as a local boolean or best-effort event notification. High-impact enforcement must use the existing typed-authority and EFA ordering contract.

### 3.6 Assurance Recovery Record (ARR)

ARR documents recovery from a post-activation drift event. It references DIR/RQD, updated inventory and lineage, new CRR/ECRR/HERR if evidence trust was affected, current RCT/FAP adoption proof, independent monitor results, EFA receipts and a new scoped activation decision.

ARR never modifies the original RAC or historical AER.

## 4. Assurance dimensions

Each AP reports a vector; no aggregate scalar can authorize use.

1. Identity/generation integrity: actual node, asset, sensor and worker identities match declared generations.
2. Runtime conformance: executing RCT equals the approved tuple, including loaded profile and effective configuration.
3. Trust freshness: current trust-root, key, revocation and policy checkpoints are fresh and non-rollback.
4. Measurement coverage: required components, behaviors, states, time windows and paths are covered.
5. Collection completeness: source-to-storage sequence continuity, gaps, drops, overflow, replay and late events are reconciled.
6. Custody closure: stage/handoff receipts, consistent cuts and checkpoints reconcile for the AP.
7. Semantic conformance: parser, schema, canonicalization and verifier behavior conform to the pinned profile.
8. Dependency independence: critical monitors and recovery controls do not share unbounded common-mode dependencies.
9. Fleet adoption: all in-scope execution paths are inventoried and run the required generation.
10. Operational availability: service can perform its bounded function; availability is not a trust substitute.
11. Scientific admissibility: Claim/Revision dependencies remain valid for the target estimand/environment.
12. Privacy/retention compliance: access, deletion, tombstone, legal hold and minimization remain valid.
13. Enforcement coverage: EFA and controlled egress cover the relevant partition and action paths.
14. Residual unknown scope: inaccessible, offline, unenumerated and conflicting elements remain explicit.

Each dimension may be PASS, FAIL, UNKNOWN, STALE, PARTIAL, CONFLICTED or NOT_APPLICABLE_WITH_REASON. PASS is always bounded to an exact AP, evidence set and time. A failed hard dimension cannot be compensated by other dimensions.

## 5. Drift taxonomy

Drift must be typed because different deviations require different responses:

- IDENTITY_GENERATION_DRIFT: node/asset/worker replaced, cloned, reimaged or identity reused.
- RUNTIME_TUPLE_DRIFT: binary, dependency, runtime, loaded VPM, schema, plugin or feature flag differs.
- CONFIGURATION_DRIFT: remote config, environment, locale, timezone, sampling or policy differs.
- TRUST_ROOT_OR_KEY_DRIFT: trust anchor, key, credential or revocation state changes unexpectedly.
- POLICY_OR_REFERENCE_DRIFT: PRAP, policy, reference values or verifier profile changed or rolled back.
- MEASUREMENT_COVERAGE_DRIFT: required component, behavior or path becomes unmeasured or blind.
- COLLECTION_GAP_DRIFT: source/collector/broker/storage sequence gap, overflow, frozen cursor or silent drop.
- CUSTODY_FORK_DRIFT: same identity/sequence has conflicting digest or witness split-view.
- SEMANTIC_DRIFT: parser, schema, canonicalization or model behavior changes.
- FLEET_ADOPTION_DRIFT: stale/offline/old workers or third-party consumers reappear.
- TIME_AND_FRESHNESS_DRIFT: clock uncertainty, stale checkpoint, freeze or rollback.
- DEPENDENCY_INDEPENDENCE_DRIFT: previously independent monitor/recovery path gains shared dependency.
- PRIVACY_OR_RETENTION_DRIFT: tombstone not applied, expired data restored, access widened.
- ENFORCEMENT_PATH_DRIFT: alternate egress, unmediated provider credentials or bypass route appears.
- SCIENTIFIC_DRIFT: target population, measurement, intervention, support or estimand assumptions change.

A routine authorized change is not automatically an incident, but it must be versioned, reviewed and atomically adopted before execution under the new state.

## 6. Freshness and cadence contract

Freshness is typed by evidence and threat model; there is no universal TTL. PRAP must define maximum age; source event, observation, publication and ingestion times separately; clock uncertainty; checkpoint/sequence progression requirements; challenge nonce and replay horizon; offline behavior; late-arrival handling; maximum detection and enforcement latency.

A new nonce proves challenge freshness only within its protocol; it does not prove that the underlying measurement or source data is fresh.

Freshness evaluation must detect freeze as well as rollback. Monotonic sequence alone cannot detect a producer that stops emitting; an independent expected-progress signal or bounded heartbeat/coverage proof is required. Absence of a new record is not proof of no change.

For U3/U4, stale, missing, conflicting or unverifiable mandatory evidence causes hold/deny for the affected AP. U0 historical inspection may continue only with an explicit historical/stale marker and without current authorization.

## 7. Continuous control loop

For each AP, the control loop is:

1. Observe: collect CAOs from sensors, collectors, runtime attestations, custody receipts, trust feeds, fleet inventory and independent monitors.
2. Bind: verify identity, generation, query scope, snapshot, observer RCT and lineage.
3. Reconcile: compare sequence ranges, checkpoints, receipts, runtime tuples, policy generations and inventory membership.
4. Evaluate: produce append-only AER against exact PRAP.
5. Classify: separate warning, revalidation, hold, quarantine and hard-block conditions.
6. Enforce: if required, issue RQD through typed authority and EFA fence ordering.
7. Revalidate: re-run affected verifier/Claim/Revision appraisal, not merely service health checks.
8. Activate: issue new scoped ARR/RAC only after independent evidence and current authorization.
9. Learn: update PRAP only through governed change; preserve previous thresholds and outcomes.

No step may be skipped because the service is operational or the alert rate is low.

## 8. Response levels and trigger semantics

**Advisory:** A non-mandatory metric degrades but no hard requirement is violated. Record and monitor; advisory cannot waive a later hard failure.

**Revalidation required:** An approved component/config/profile changes through a declared path, or a conditional dependency changes. Continue only if PRAP explicitly permits the transition and no approval-bound field changed; otherwise hold.

**Hold:** Freshness, reconciliation, worker identity, fence confirmation or in-flight operation is unresolved. Hold blocks new high-impact admissions while evidence is gathered.

**Re-quarantine:** A trust/integrity boundary is suspected or confirmed compromised, mandatory proof fails, a fork/equivocation is detected, or impact cannot be bounded. Apply RQD with precise scope and EFA receipts.

**Hard block:** Confirmed policy/authority revocation, critical signature/manifest integrity failure, forbidden egress bypass, tenant isolation failure, scientific hard-stop or another explicitly non-overridable condition. Human approval cannot override.

The same trigger can produce different responses across APs if dependency and use tier differ. A global alert must not automatically imply a global incident, nor may local containment be misreported as global.

## 9. Re-quarantine and in-flight operation ordering

Re-quarantine uses the established ordering:
1. source authority creates a signed PREPARE intent;
2. EFA validates scope and commits an effective barrier in its partition;
3. EFA returns a durable receipt;
4. source authority activates the mutation against that receipt;
5. consumers reconcile epochs and barriers;
6. new Admission is denied/held for affected APs;
7. already admitted but not dispatched operations are held/cancelled/quarantined according to dispatch contract;
8. already handed-off operations are tracked as SENT/SEND_UNKNOWN and reconciled with provider receipts/status queries.

A queue event, webhook, dashboard alert or monitoring ACK is not an enforcement barrier. If some EFA partitions are unavailable, status is PARTIALLY_FENCED/FENCE_UNKNOWN; do not claim global quarantine.

Re-quarantine does not recall a provider request already received. Provider route and request idempotency/status contract govern what can be queried, cancelled or reconciled. Blind retry is prohibited for SEND_UNKNOWN.

## 10. Monitoring independence and anti-evasion

A monitor is not independent merely because it runs in another process, account, region, vendor or dashboard. Maintain a typed dependency graph for code/build/compiler/package registry; identity/IdP/SCIM and administrator roles; KMS/HSM and signing keys; cloud organization/control plane; hardware/firmware/kernel/hypervisor; network/DNS/time; storage/queues/replication; source sensors and collection pipeline; verifier/reference values/policy/test oracle; witness, backup and recovery root.

For every mandatory assurance dimension, identify at least one evidence path whose critical dependencies do not collapse into the same compromised control plane. If independent coverage cannot be established, report UNKNOWN/ATTESTED_BOUNDED/PARTIAL as appropriate; do not manufacture independence by counting dashboards.

Anti-evasion requirements:
- detect missing expected partitions, not just failed known nodes;
- compare independently sourced inventories;
- challenge a random subset of workers and sensors;
- detect dormant, autoscaled, paused and disaster-recovery nodes;
- retain raw observation and rejected/malformed records;
- detect monitoring silence and frozen cursors;
- prevent monitored service from editing its own sole expected values;
- keep alert delivery and enforcement authority separate;
- ensure the recovery monitor itself is in the assurance scope.

## 11. Canary, staged adoption and rollback

A recovery rollout proceeds by bounded partition:
1. stage candidate generation and immutable manifests;
2. validate build, dependencies, policy and verifier profiles;
3. attest loaded runtime on actual workers;
4. run shadow appraisal without authorization effect;
5. canary on a bounded low-risk AP;
6. compare independent outputs and custody completeness;
7. expand only after explicit gate evaluation;
8. retain old generation as historical/rollback candidate, not an active authority;
9. atomically switch each AP under its authority/epoch contract;
10. reconcile offline nodes before they can rejoin.

Rollback is not a generic return to an earlier trusted state. Check whether the prior generation, key, policy, reference values or dependency was implicated. If rollback target is not currently trusted, quarantine rather than roll back.

A rollback changes generation and requires new runtime conformance, appraisal and admission. It must not restore cached ALLOW, stale epoch or old EFA barrier state.

## 12. Service-level objectives versus assurance guarantees

Operational SLOs may measure time to detect; time to issue containment intent; time to receive EFA barrier receipt; time to close inventory; time to revalidate; percentage of fleet with current attestation; sequence-gap reconciliation latency; alert delivery latency; recovery drill completion.

These are service performance measures, not proof of security. Meeting a detection-latency SLO does not prove no event was missed; 100% fleet attestation over an incomplete inventory does not prove fleet closure; a fast EFA response does not prove the impact selector was complete.

Every SLO must name denominator, observation window, inventory boundary, excluded populations, measurement source, clock uncertainty and failure treatment. Missing telemetry must not improve the metric.

## 13. Recovery drills and challenge program

Drills must test both detection and enforcement, not merely alert generation. Required families:
- revoke a collector key while source sensor remains healthy;
- compromise sensor runtime while collector remains honest;
- introduce parser semantic change without changing binary identity;
- freeze a broker cursor while health checks remain green;
- drop a sequence range but preserve ACKs;
- split witness views;
- roll back a worker to an old RCT;
- make a dormant disaster-recovery worker reappear;
- poison reference values shared by independent verifiers;
- remove a measurement hook;
- delay revocation feed delivery;
- make one EFA partition unavailable during re-quarantine;
- simulate SEND_UNKNOWN after provider handoff;
- restore a backup that predates a deletion tombstone;
- alter tenant/scope mapping;
- change target population or intervention protocol without changing estimator;
- disable independent monitor or share its KMS with target;
- trigger late evidence after RAC activation.

Each drill records expected CAO/AER/DIR/RQD/ARR, detection gap, containment latency, enforcement receipts, affected APs, missed inventory, false positives/negatives, residual unknowns and remediation owner. A successful tabletop discussion is not an executed technical drill.

## 14. Historical and scientific revalidation

Continuous operational assurance does not replace scientific revalidation. A new sensor profile, parser, target population, measurement mapping, treatment protocol, support distribution or source selection mechanism may change the causal estimand or identification assumptions.

When a change touches causal inputs, identify affected Claim/Revision dependency closure; distinguish diagnostic-only from hard/conditional dependencies; re-evaluate source/target environment mapping and selection diagram; recompute identification or identified set where required; rerun sensitivity analysis under updated assumptions; create a new Revision and appraisal; keep prior Claim/Revision and AER immutable.

A healthy runtime can still produce scientifically invalid evidence. A scientifically valid Claim can still be operationally unavailable due to revoked authority or stale trust. Keep these axes separate.

## 15. Privacy and data minimization

Continuous monitoring can itself become a surveillance/data accumulation channel. PRAP must specify purpose limitation, minimization, access, retention, deletion, legal hold and derived-data handling for CAOs, raw telemetry, topology, actor identity and alerts.

Monitoring must not silently expand from security assurance to unrelated behavioral profiling. A hash or pseudonymous identifier is not automatically anonymous. Deletion/tombstone propagation must include monitor stores, alert indexes, exports, backups and drill artifacts as legally required.

## 16. Adversarial acceptance scenarios

1. RAC remains unexpired while worker silently loads an older VPM.
2. Binary digest is unchanged but remote configuration changes parser behavior.
3. Runtime quote is fresh but underlying measurement snapshot is stale.
4. Broker stops emitting while service health remains green.
5. All known nodes attest but autoscaled worker pool is missing from inventory.
6. Independent monitors share the same IdP administrator and KMS.
7. One partition is fenced but global dashboard shows all-green aggregate.
8. Alert reaches dashboard but no EFA barrier is committed.
9. EFA receipt exists for the wrong selector or stale generation.
10. Revocation arrives while operation is PREPARED but before Admission.
11. Revocation arrives after Admission but before provider handoff.
12. Provider accepted request but client reports timeout and retries blindly.
13. Old offline worker rejoins with cached ALLOW.
14. Rollback restores a key or reference value already implicated in compromise.
15. New policy generation is approved but not loaded fleetwide.
16. Monitor omits malformed records from its completeness denominator.
17. Clock freeze makes freshness appear valid.
18. Heartbeat continues while source event sequence is frozen.
19. Sampling rate drops but PRAP remains unchanged.
20. Measurement hook detaches while attestation still covers base image.
21. Parser changes Unicode/number normalization without schema version change.
22. Witnesses present two roots and dashboard selects newest timestamp.
23. Deletion tombstone is absent from one monitoring backup.
24. A drill uses the same compromised control plane as recovery environment.
25. SLO is met because inaccessible partitions are excluded from denominator.
26. High availability score masks failed scientific admissibility.
27. A valid Claim is used after authority revocation.
28. A new sensor measurement mapping silently changes target population.
29. Late vulnerability/compromise notice arrives after activation.
30. A recovery certificate expires and system treats expiry as automatic clearance.
31. A warning is promoted to PASS by operator override without new evidence.
32. Human approval is reused after approval-bound evidence changes.
33. A monitor is disabled by the service it is supposed to monitor.
34. Monitoring service itself loads an unapproved verifier profile.
35. An EFA partition is unavailable and application worker bypasses controlled egress.
36. A successful canary is extrapolated to untested partitions.
37. A clean runtime still imports contaminated raw evidence as trusted.
38. A recovered sensor is healthy but upstream source inventory remains open.
39. A new causal estimate is produced without rerunning transportability identification.
40. Re-quarantine blocks new admissions but fails to account for already SENT/SEND_UNKNOWN requests.

Each scenario must specify AP, PRAP, expected observations, AER result, typed drift, RQD/EFA behavior, in-flight handling, Claim/Revision impact, residual unknowns and prohibited claims.

## 17. Normative precedence and integration

This specification composes with Evidence Chain Incident Containment, Reconstruction and Historical Re-Appraisal; Verifier Runtime Conformance and Adoption Proof; State Interlock Audit; Epoch Snapshot Protocol; Typed Authority Event Enforcement; Enforcement Completeness, Recovery and Blast Radius; Runtime Sensor Evidence Integrity and Coverage; End-to-End Evidence Custody and Cross-System Consistency; Cross-Source Snapshot Closure; Decision Risk Policy and Transportability Compiler; Implementation Readiness Audit.

Precedence:
1. PA/EFA/typed authority and dispatch contracts govern authorization and enforcement ordering.
2. Trust-root, verifier-runtime and validation-governance contracts govern trust/profile legitimacy and actual adoption.
3. Evidence custody, lineage, snapshot and incident-recovery contracts govern source evidence, closure and reconstruction.
4. This specification governs ongoing assurance, drift detection and re-quarantine after scoped activation.
5. Scientific and decision policies govern causal admissibility and actions.

A PRAP or AER cannot weaken a higher-precedence hard stop. In conflict, retain the stricter restriction and open a normative change review.

## 18. Implementation readiness gates

Before implementation freeze, define and validate AP identity/partitioning/inventory closure; PRAP schema/authority/versioning/anti-rollback; CAO observer identity/RCT binding/coverage/lineage; AER deterministic evaluation and vector semantics; drift taxonomy and trigger-to-action matrix; RQD integration with source authority, EFA partitions and dispatch; freshness/freeze detection and offline-node behavior; monitor independence and shared-dependency analysis; staged rollout, atomic switch, rollback and old-generation quarantine; SLO denominator and missing-telemetry rules; drill harness, independent challenge and evidence retention; privacy/erasure and monitoring data governance; Claim/Revision revalidation integration; operational ownership, escalation, false-positive review and recovery drills.

**Freeze:** research-only. No PRAP/CAO/AER/RQD/ARR implementation, continuous monitoring service, EFA adapter or enforcement guarantee is asserted by this document. Implementation readiness remains NOT READY FOR IMPLEMENTATION FREEZE.



## Related research update — monitor integrity, governance and independent audit

See [Continuous Assurance Governance, Monitor Integrity, Independent Audit and Accountability Contract v1](causal-transportability-continuous-assurance-governance-monitor-integrity-independent-audit-and-accountability-v1.md). PRAP/AER must not treat a green monitor or signed CAO as complete assurance. The extension adds MTP/MCR/MPR/MIR for monitor trust, coverage, calibration and compromise; typed independence and shared-dependency analysis; role separation and NCP-governed threshold changes; AAP/AWP/AFR/RMR for independent audit and remediation; DAP/CAA/TGP/RPT for accountability, challenge and residual unknowns. Monitor silence, sampling/denominator manipulation, alert suppression and auditor capture are explicit drift classes. Audit findings and alerts are not EFA receipts and cannot clear barriers. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.



## Related research update — incident response orchestration

See [Continuous Assurance Incident Response, Orchestration and Degraded-Mode Control Contract v1](causal-transportability-continuous-assurance-incident-response-orchestration-and-degraded-mode-control-v1.md). CAO/AER/DIR are observation and evaluation inputs, not direct response authority. RCE/ICM/IAP preserve source events, AP scope, correlation lineage and impact closure; SPM separates severity, confidence, urgency and action authority; RDM/HCR bind exact evidence and approvals; EAM governs role routing; RAR/PDR record per-partition EFA outcomes and degraded states. Partial EFA is never global containment, and unresolved Provider handoff remains SEND_UNKNOWN until reconciled. Re-quarantine and resolution continue to require typed authority and EFA receipts.


## Related research update — drill evidence and post-recovery assurance

See [Continuous Assurance Exercise Integrity, Fault Injection and Replayable Validation Contract v1](causal-transportability-continuous-assurance-exercise-integrity-fault-injection-and-replayable-validation-v1.md). Post-recovery assurance now has a defined exercise evidence contract: exercise class, target inventory, guardrails, per-target stop receipts, fault application observations, rollback evidence, replay profile and residual unknowns must be bound to immutable run records. Service restoration, evidence-trust restoration, authority currency, fleet reconciliation and use-tier eligibility remain separate. RTO/RPO do not prove integrity; a successful simulation does not prove a real recovery path; synthetic/replayed observations cannot be treated as live production CAO without explicit typed lineage and governed admission.
