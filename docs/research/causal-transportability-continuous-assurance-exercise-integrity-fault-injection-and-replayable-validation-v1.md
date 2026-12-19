# Continuous Assurance Exercise Integrity, Fault Injection and Replayable Validation Contract v1

**Status:** Research specification only; normative proposal.  
**Scope:** Controlled fault injection, disaster-recovery exercises, incident-response drills, replayable validation, exercise-data isolation, response measurement integrity and post-exercise evidence governance.  
**Normative dependencies:** Post-Recovery Continuous Assurance; Continuous Assurance Governance and Monitor Integrity; Continuous Assurance Incident Response and Degraded-Mode Control; Evidence Chain Incident Recovery; End-to-End Evidence Custody; Cross-Source Snapshot Closure; Verifier Runtime Conformance; Validation Specification Governance; Typed Authority Event Enforcement; Enforcement Completeness and Recovery Blast Radius; Decision Risk Policy; Implementation Readiness Audit.  
**Implementation status:** No fault-injection controller, exercise orchestrator, replay engine or production drill capability is claimed implemented. This contract does not authorize production disruption.

## 1. Executive invariants

1. A successful exercise is not proof of production safety. It establishes only that specified scenarios, under a declared environment, scope, profile, time window and observation boundary, produced recorded outcomes.
2. An exercise must not silently become production evidence. Synthetic, injected, replayed, masked, sampled, simulated and live observations have distinct provenance types and cannot be relabelled downstream.
3. A replay is not a new observation. Replay verifies behavior against preserved inputs; it does not prove that the original event occurred again or that current production conditions match the historical run.
4. Fault injection is not authorization. A drill controller cannot grant access, create ALLOW, clear an EFA barrier or dispatch a real Provider action merely because a scenario requests it.
5. No unbounded blast radius. Every exercise has an approved target manifest, exclusions, safety envelope, stop conditions, resource budget, rollback/recovery plan and independently observable boundary.
6. Containment and recovery are independently evidenced. An injector saying “fault injected” does not prove the target experienced it; a target saying “recovered” does not prove the fault was removed or the evidence chain restored.
7. Production and exercise authority are disjoint. Exercise credentials, event namespaces, identities, queues, storage, policy generations and signing keys must not be accepted as production authority.
8. A clean exercise result cannot erase a failed production event. Historical failures, near misses, aborted drills, missing observations and unresolved residuals remain immutable.
9. Metric denominators are fixed before the drill. Dropped, inaccessible, excluded, late, unobserved and aborted targets remain visible; absence of telemetry cannot improve success rates.
10. Unknown is not success. Missing receipts, incomplete inventory, unbounded timing uncertainty, replay divergence, ambiguous rollback, partial EFA response or compromised exercise control plane produce explicit UNKNOWN/INCOMPLETE/FAILED outcomes.
11. No self-certification. The team operating the injector, target, monitor or recovery controller cannot be the sole authority validating the result.
12. If all independent anchors are compromised, the system must declare the result unverifiable and await external reconstitution.

## 2. Threat model and trust boundaries

### 2.1 Threat actors and assets

Threat actors include exercise operator, target owner, fault-injection maintainer, cloud/platform administrator, monitor owner, incident commander, EFA operator, Provider integration owner, IdP/KMS administrator, CI/build operator, artifact-registry operator, test-corpus steward, auditor, vendor and colluding combinations. Threats include misconfiguration, malicious scenario design, selective enrollment, premature stop, false recovery declaration, evidence substitution, timestamp manipulation, replay confusion, oracle poisoning, alert suppression, denominator changes and exercise-to-production contamination.

Protected assets include production identities and credentials; exercise namespace and run IDs; PRAP/MTP/MCM/VPM/RCT profiles; raw events and receipts; safety envelope and kill switch; expected outcomes and test corpus; metric denominator; audit workpapers; Claim/Revision/Run lineage and all evidence admitted to scientific decisions.

### 2.2 Trust boundaries

Separate exercise governance from operators; injector from target; target from monitor; monitor from incident orchestrator; orchestrator from authority; authority from EFA; EFA from controlled egress; exercise data plane from production data plane; replay engine from source evidence; scorer from test corpus; auditor from operator.

The exercise control plane must not hold production Provider credentials. Production EFA must reject exercise-only principals and event types by construction, not by UI convention. Any deliberately production-impacting drill requires a separate production change authorization, exact bounded scope, rollback owner and distinct approval record. This specification does not presume such authorization.

### 2.3 Independence and common-mode failures

Independence is a typed dependency property, not a count of vendors or accounts. Model shared people, legal entities, IdP/SSO, KMS/HSM, cloud control plane, network/DNS, CI/build, artifact registry, time service, storage, queue, monitoring, recovery authority and witness dependencies. Compute shared-dependency cut sets for controller, observer, oracle, auditor and recovery path.

A separate cloud account sharing organization administrators, root identity, CI, KMS or backup control plane is not an independent recovery domain. State maximum collusion/failure assumptions. Do not claim independent validation if all validators share the same poisoned scenario corpus or reference values.

## 3. Typed exercise objects and identity

All objects are immutable revisions; corrections append a new record and link to the superseded record.

### 3.1 EPM — Exercise Plan Manifest

Binds unique exercise ID, tenant/domain, generation and purpose; exercise class; target inventory query and snapshot; inclusion/exclusion rules; scenario IDs and fault parameters; allowed side effects; resource/time budgets; safety envelope; stop/abort conditions; kill-switch owner; rollback plan; approvals; independent observer/auditor; PRAP/MTP/MCM/VPM/RCT/policy generations; test-corpus digest; metric definitions and denominator rules; privacy, retention, legal hold and deletion rules.

### 3.2 SPM — Scenario Package Manifest

Binds scenario specification/version, rationale, expected state transitions, injected event types, parameter ranges, random-seed policy, safety classification, oracle version, expected results and known limitations. Scenario packages cannot be edited in place after approval. Changes to expected outcomes invalidate prior approvals and create a new generation.

### 3.3 TGM — Target and Guardrail Manifest

Binds exact target identities/generations, environment, AP, dependencies, execution paths, tenant boundaries, excluded targets, maximum fan-out/rate/duration, resource budget, network boundaries and guardrail probes. “All workers” is invalid without a bounded inventory query and closure evidence.

### 3.4 ICR — Injection Command Record

Binds command digest, issuer, authorization, injector identity/RCT, target generation, scenario, nonce, idempotency key, parameters, intended fault, effective-time interval, send/accept/execute receipts and resulting event lineage. Command accepted is distinct from fault applied.

### 3.5 OVR — Observation and Verification Record

Binds raw observations, monitor identity/RCT, collection path, MCM coverage, event sequence, clock uncertainty, source digests, expected-progress evidence, rejected/malformed records, sampling and exclusions. Distinguishes injector assertion, target observation, independent monitor observation and external witness.

### 3.6 RPR — Replay Proof Record

Binds original evidence IDs/digests, immutable input snapshot, replay engine/build/RCT, VPM/schema/canonicalization, policy snapshot, deterministic settings, random seeds, external dependencies, output digest, stage comparisons and nondeterminism bounds. States whether payload bytes remain available and which stages were not replayable.

### 3.7 EDR — Exercise Data Receipt

Labels each object LIVE_PRODUCTION, LIVE_STAGING, SYNTHETIC, INJECTED, REPLAYED, MASKED, DERIVED or UNKNOWN, with source lineage and transformation history. Labels are append-only and propagate to derivatives. Mixed live/synthetic derivatives retain mixed-lineage declaration and cannot be relabelled wholly live.

### 3.8 ESR, ECR and AERX

ESR (Exercise Safety Record) records preflight checks, safety-envelope validation, live guardrail status, stop triggers, kill-switch challenges, side effects, resource use, aborts, rollback and residual hazards.

ECR (Exercise Completion Record) records completion/abort status, target coverage, scenario outcomes, failed/inconclusive cases, missing evidence, metric calculations, confidence intervals, deviations, unresolved incidents and residual unknowns. Completion is not a scalar pass/fail and cannot grant operational authorization.

AERX (After-Exercise Review and Remediation Record) binds findings, severity, owner, due date, remediation evidence, independent re-test, affected PRAP/VPM/RCT/policy generations, Claim/Revision impact and closure authority. Remediation never rewrites the original run.

### 3.9 Exercise state machine

PROPOSED → REVIEWED → APPROVED → PREFLIGHTED → ARMED → RUNNING → STOPPING → QUIESCED → RECONCILING → REVIEWED_COMPLETE.

Terminal alternatives include ABORTED_SAFE, ABORTED_UNSAFE, INCOMPLETE, EVIDENCE_GAP, CONTAINMENT_UNKNOWN, ROLLBACK_FAILED and QUARANTINED. A terminal label does not erase in-flight operations or Provider ambiguity. Late evidence creates a new reconciliation revision and may reopen review.

## 4. Exercise classes and isolation

### 4.1 Classes

- **Tabletop:** human decision rehearsal; no live mutation. Outputs are governance evidence only.
- **Simulation:** modeled behavior in a simulated environment; validates model assumptions and orchestration logic, not production behavior.
- **Component fault injection:** isolated component or test harness with bounded dependencies.
- **Staging drill:** non-production environment with explicit production-data and credential separation.
- **Production-authorized drill:** only under a separate approved production change and scope; never inferred from ordinary exercise approval.
- **Replay-only:** bounded re-execution of preserved evidence; no new injection and no claim of current production observation.

Results carry their class. Evidence cannot be promoted across classes without a separately approved equivalence argument and explicit limits.

### 4.2 Isolation controls

Use distinct tenant/domain namespace, service identities, KMS keys, queue topics, storage, event types, idempotency domains, audit streams, network routes, signing roots and retention labels. Production policy/EFA must reject exercise principal/action combinations. Test that rejection independently.

Synthetic identifiers must not collide with production identifiers. Masking is a recorded transformation; it does not automatically make data anonymous or safe. Production data copied into staging remains production-derived and retains privacy, retention and legal constraints.

### 4.3 No implicit promotion and contamination handling

Synthetic or replayed events cannot directly create a production Claim, update a causal graph, change a reference value, train a production detector or influence a live decision policy. Promotion requires typed review, lineage-preserving conversion, scope/authority checks and a new Revision. Software-validation output remains test evidence, not scientific evidence.

Detect cross-namespace references, shared credentials, event-type confusion, reused idempotency keys, queue subscription overlap, shared mutable storage, accidental production endpoint resolution, test labels stripped by ETL, synthetic records included in live denominators and replay outputs ingested as new events.

Uncertain provenance defaults to UNKNOWN_CONTAMINATION; affected APs and downstream Claims are quarantined pending lineage reconciliation. Never “clean” contamination by editing labels in place.

## 5. Fault injection design and safety envelope

### 5.1 Fault taxonomy

Cover process crash/restart; worker pause/resume and stale-worker resurrection; network partition, latency, packet loss and DNS failure; queue delay, duplication, reordering and loss; storage failure and partial persistence; clock skew/rollback; identity/KMS unavailability or rotation; monitor silence, sampling drop and alert suppression; verifier/profile mismatch; policy update race; EFA partial outage; controlled-egress failure; Provider timeout/ambiguous acceptance; backup restore and tombstone replay; cross-region failover; dependency compromise; and late/reordered revocation evidence.

A fault label is not a complete fault model. State injection point, affected component generation, duration/distribution, correlated dependencies, observable symptoms and expected containment boundary.

### 5.2 Safety envelope

Before arming, require exact EPM/SPM/TGM digests and valid approvals; inventory closure and target-generation checks; exercise/production identity and route separation; kill-switch reachability through an independent path; resource/fan-out caps; no unresolved critical production incident in the affected AP unless specifically governed; recovery checkpoint; independent monitoring and out-of-band stop; no unapproved Provider side effect; current EFA/authority status; privacy/legal review; and named operator, safety observer and recovery owner.

If a mandatory precondition is UNKNOWN, do not arm. Preflight proves only the bounded checks performed at that point; runtime guardrails continue throughout.

### 5.3 Injection protocol

1. Freeze and publish approved EPM/SPM/TGM digests.
2. Capture baseline snapshot/checkpoint and expected-progress signals.
3. Verify target inventory, isolation, credentials, guardrails and independent stop path.
4. Obtain fresh scope-bound authorization and one-time run nonce.
5. Issue ICR with stable idempotency key; record accepted, queued and executed as separate states.
6. Independently observe intended fault and actual target impact.
7. Monitor blast radius, resource budget, EFA state and production contamination.
8. Stop on any hard trigger; do not wait for planned duration after safety-envelope violation.
9. Quiesce injectors, revoke exercise credentials and prove no delayed command remains queued.
10. Reconcile targets, events, queues, Providers, storage, EFA partitions and late evidence.
11. Verify rollback/recovery independently; unresolved state remains quarantined.
12. Seal evidence package and begin independent review.

### 5.4 Stop conditions and rollback

Stop/contain immediately for target outside TGM; cross-tenant or production credential use; unauthorized production Provider side effect; unbounded fan-out; missing kill-switch heartbeat; loss of independent observer; EFA UNKNOWN where safety requires fence; evidence-pipeline loss beyond tolerance; unexpected data disclosure; critical resource threshold; stale worker executing after fence; ambiguous command replay; or injector integrity compromise.

Stop is a command, not proof of cessation. Require per-target stop receipts and expected-progress closure. Unreachable targets yield STOP_UNKNOWN and maintained containment assumptions.

Rollback is not time reversal. It may create new state and cannot erase events or Provider actions already accepted. Preserve before/after snapshots, command receipts, side effects, compensating actions and residuals. For non-idempotent or ambiguous rollback, reconcile before retry.

## 6. Disaster-recovery and resilience exercises

### 6.1 Recovery objectives

RTO/RPO are service objectives, not proof of integrity or completeness. Report time to detect, decide, contain, restore service, restore evidence custody, revalidate trust and resume each use tier; data loss/replay gap by stream/partition; unreachable targets and missing receipts; recovery dependency availability/independence; integrity/semantic/authority/freshness after restoration; residual unknowns and affected Claim/Revision scope.

Never combine these into a single recovery score.

### 6.2 Recovery scenarios and acceptance

Exercise backup corruption, partial restore, stale snapshot, split-brain, region loss, queue offset rollback, tombstone omission, compromised recovery key, witness unavailability, IdP/KMS loss, package-registry poisoning, verifier mismatch, partial EFA fencing, Provider unknown handoff, clock uncertainty and late revocation evidence. Include recovery of the recovery system, but state independent bootstrap assumptions.

A service may be restored while evidence remains quarantined. SERVICE_AVAILABLE is independent of EVIDENCE_TRUST_RESTORED, AUTHORITY_CURRENT, FLEET_RECONCILED and USE_TIER_ELIGIBLE. New-generation activation requires claim-specific historical re-appraisal, current policy/authority checks and EFA receipts for exact partitions. A tabletop or simulated restore does not prove a real restore path.

## 7. Replayable validation and reproducibility

### 7.1 Replay purpose and limits

Replay can establish whether a specified implementation/profile, given preserved inputs and declared environment, reproduces outputs within pre-registered tolerances. It cannot alone establish original source authenticity, complete inventory, historical real-world truth, current deployment adoption, causal identification or current authorization.

### 7.2 Replay levels

- **R0 Metadata:** verify manifests, identities, digests and lineage.
- **R1 Parser/schema:** re-run canonicalization and parsing against retained bytes.
- **R2 Decision pipeline:** re-run detector/orchestrator/authority logic with preserved inputs and fixed profiles.
- **R3 Infrastructure:** reproduce queue, partition, failover and timing behavior in a controlled harness.
- **R4 End-to-end bounded replay:** replay custody-to-enforcement chain with exact versions and receipts in isolation.
- **R5 Independent reproduction:** independent team/toolchain reproduces declared outputs and reports shared dependencies/divergence.

Higher labels require all lower applicable stages. R5 is not universal proof of truth. If original payload is erased, report exact stages that cannot be replayed.

### 7.3 Determinism, oracle integrity and replay result vector

Record RNG seeds, scheduler assumptions, concurrency, retries, clock source/uncertainty, locale/timezone, external responses, model/tokenizer/runtime versions, hardware and floating-point environment where material. Pre-register numerical and temporal tolerances. Distinguish byte equality, semantic equivalence, bounded numeric equivalence and qualitative state equivalence. Do not widen tolerances after observing failure without a new governed profile and run.

For stochastic systems, report distributions across predeclared repetitions, sample size, confidence intervals and dependence assumptions. Repetitions sharing seed, cache, model endpoint or infrastructure are not independent trials.

Expected outputs must be independently specified and versioned. The implementation under test cannot update its own oracle. Preserve failed, flaky, rejected and inconclusive runs. Test-corpus changes follow NCP governance; approvals bind exact corpus digest. Hidden challenge cases and independent red-team cases reduce overfitting but do not prove absence of unknown failure modes.

Report separately: input integrity, lineage closure, environment fidelity, runtime conformance, execution completeness, determinism, output equivalence, coverage, independence, authority semantics, enforcement effect, scientific relevance and residual unknowns. No aggregate pass percentage overrides a failed mandatory dimension.

## 8. Response metrics and denominator integrity

### 8.1 Event-time semantics

Record independently: source occurrence interval; monitor observation; ingestion; alert creation; correlation; incident declaration; decision; authority commit; EFA fence commit; dispatch; Provider acceptance; service recovery; evidence revalidation; closure. Each timestamp includes clock source, uncertainty and ordering basis. Do not calculate precise latency from incomparable clocks.

### 8.2 Required metrics

Detection latency/coverage; alert delivery latency/loss; triage/decision/approval latency; authority and EFA fence latency by partition; containment coverage/time; Provider status-resolution latency; service restoration and evidence-trust restoration separately; replay reproducibility/divergence; false-positive/negative estimates with base rates and delayed labels; target/scenario coverage; rollback completion and residual unknown rate.

Each metric declares unit, start/end event, population, numerator, denominator, exclusions, censoring, missingness, clock uncertainty, sampling, confidence interval and owner. Preserve raw per-item records.

### 8.3 Denominator rules and gaming controls

Fix denominator from approved TGM and scenario manifest before execution. Report planned, enrolled, attempted, reached, observed, successfully injected and reconciled targets, plus excluded targets with reasons, unreachable/unknown targets, late evidence and post-run discoveries.

Never silently remove a failed or inaccessible target. “Success among observed targets” is conditional, not total target success. Publish conditional rates and coverage. Partial inventory closure bounds the metric to that inventory.

Do not reward teams solely for low incident counts, fast closure, high pass rates or low alert volume. Track residuals, reopened incidents, delayed discoveries, independent findings, excluded targets and post-exercise production regressions.

## 9. Governance, independence and audit

### 9.1 Separation of duties

Separate Exercise Sponsor, Scenario Author, Test Corpus Steward, Injector Operator, Target Owner, Safety Officer, Independent Observer, Incident Commander, EFA Operator, Evidence Custodian, Independent Auditor, Scientific Reviewer, Privacy Officer and Closure Authority. No actor may author the scenario, approve it, operate injection, modify expected outcomes, certify success and close findings alone.

Emergency stop authority may be broad; restart/clear authority remains constrained and separately authorized. An auditor may issue findings but cannot create ALLOW or clear EFA barriers.

### 9.2 Approval binding and independent review

Approval binds EPM/SPM/TGM digests, target inventory, scenario, profile generations, safety envelope, time window and allowed effects. Changes invalidate approval. Acknowledgement, chat, ticket status or prior approval cannot substitute for current signed authority.

Auditors receive raw records, rejected records, exclusions, command/target receipts, monitor data, EFA/Provider evidence, metric code and denominator snapshot—not only dashboards. Audit records independence, competence, mandate, conflicts, sampling limits, tools and shared dependencies. Sample review is never represented as exhaustive.

### 9.3 Findings and remediation

Typed findings: CONFIRMED_CONTROL_FAILURE, POTENTIAL_GAP, UNVERIFIABLE, FALSE_POSITIVE, SCOPE_EXCLUSION, EXERCISE_CONTAMINATION, METRIC_MANIPULATION, RECOVERY_FAILURE, REPLAY_DIVERGENCE, GOVERNANCE_BREACH and SCIENTIFIC_INVALIDITY. Each binds evidence and affected scope. Remediation creates new records and must be independently retested. Original failures remain immutable.

## 10. Exercise evidence admission and Claim boundaries

Exercise evidence may support bounded engineering claims, readiness assessments within declared coverage, detector calibration under known synthetic labels and process improvement.

It cannot by itself support a real-world causal effect claim; complete production coverage; current authorization or EFA clear; proof that a real incident occurred; future reliability guarantees; or population-level false-negative rates without representative independently labelled data.

Any use in a scientific Claim requires explicit evidence type, population, estimand relevance and transport assumptions, and a new Claim Revision where semantics change.

Run IDs and namespaces are distinct. Replayed observations retain source time and replay time separately. Synthetic incidents cannot be counted as real outcomes. Detector training on exercise data is lineage-recorded; evaluation on the same corpus is not independent validation. Exercise-derived changes to PRAP/MTP/MCM/VPM/policy/thresholds require governed new generations. A scenario failure may reveal a control weakness but does not automatically falsify a causal Claim. Exercise success cannot clear a barrier; resolution requires current scope-bound BRD and EFA receipt. Late evidence may downgrade a prior result and trigger re-quarantine without rewriting the original ECR. Privacy and erasure constraints continue to apply.

## 11. Adversarial acceptance scenarios

These are future design tests, not evidence that an implementation passes.

1. Injector reports success but target never applies fault; classify injector-asserted/target-unconfirmed.
2. Target reports fault but independent monitor is offline; coverage incomplete.
3. Kill switch shares failed network path with injector; preflight rejects independence.
4. Exercise credentials accepted by production EFA; isolation gate fails.
5. Synthetic label lost in ETL; derivatives enter contamination quarantine.
6. Replay output ingested as a new live observation; provenance validation rejects it.
7. Exercise idempotency key collides with production; preflight detects collision.
8. TGM excludes autoscaled workers; target closure partial and metric bounded.
9. Dashboard drops unreachable targets from denominator; independent recomputation detects manipulation.
10. Expected result edited after approval; approval invalidated.
11. Test corpus removes failing case without NCP; governance rejects change.
12. Same team writes injector, monitor, oracle and audit report; independence fails.
13. Distinct cloud accounts share root IdP/KMS; dependency cut-set reveals common mode.
14. New nonce wraps stale measurement; freshness check fails.
15. Queue ACK precedes durable persistence; receipt semantics distinguish accepted from persisted.
16. Fault command times out after possible execution; status lookup required, blind retry forbidden.
17. Delayed command executes after stop; STOP_UNKNOWN/unsafe abort and containment remain.
18. Kill switch acknowledged but one partition unreachable; stop not globally confirmed.
19. Rollback succeeds at service layer but tombstones missing; evidence quarantined.
20. Backup restores old compromised verifier profile; runtime conformance blocks activation.
21. Recovery service restored but trust root compromised; availability is not trust restoration.
22. Partial EFA fence reported as full containment; reconciliation rejects claim.
23. Provider accepted action before stop; record accepted/in-flight; no assertion of recall.
24. SEND_UNKNOWN retried without Provider status lookup; protocol violation.
25. Replay differs due locale/timezone; record environmental divergence, not pass.
26. Floating-point tolerance widened after mismatch; profile approval invalidated.
27. Stochastic repetitions reuse one seed and are called independent; statistical claim rejected.
28. Same model endpoint creates expected and observed outputs; oracle independence insufficient.
29. Synthetic test data used as real-world ground truth; scientific admissibility rejects it.
30. Detector tuned and evaluated on same exercise corpus; label leakage.
31. Delayed false-negative labels change sensitivity; new appraisal revision required.
32. Alert storm discards low-priority records without loss range; completeness UNKNOWN.
33. Sampling drops while denominator is recomputed from observed records; metric integrity fails.
34. Aborted drill counted successful because no critical alert fired; ECR is ABORTED/INCOMPLETE.
35. Tabletop presented as production failover proof; exercise-class boundary rejects claim.
36. Staging shares production customer data without lineage/privacy controls; exercise cannot arm.
37. Production endpoint reached due DNS override; stop and contamination response trigger.
38. Monitor and target share compromised time service; temporal assurance downgraded.
39. Auditor receives curated summary only; audit coverage partial.
40. Independent reviewer discovers omitted scenario after closure; new review and possible reopen.
41. Postmortem edits original failed event; append-only ledger rejects mutation.
42. Exercise success used to clear EFA barrier without BRD; barrier remains.
43. Exercise evidence silently changes causal graph/Claim; Claim/Revision governance rejects it.
44. Production incident occurs during staging drill; declared abort policy is exercised.
45. Resource budget exceeded while injector dashboard green; independent guardrail stops run.
46. All recovery anchors and witness compromised; result UNVERIFIABLE.
47. Target list generated from mutable API without snapshot; inventory closure uncertifiable.
48. Late queue messages arrive after ECR closure; append-only reconciliation reopens scope.
49. Privacy deletion removes only negative findings; audit detects asymmetric erasure.
50. Monitor-of-monitor shares build and KMS; common-mode limitation explicit.
51. Replay uses newer policy snapshot but labels exact replay; RPR detects mismatch.
52. Service RTO meets target while evidence RPO exceeds bound; metrics diverge.
53. Successful recovery drill generalized to untested regions; scope expansion rejected.
54. Test failure waived by operator who caused it; role separation blocks closure.
55. Exercise threshold change relaxes production alerting without NCP; adoption blocked.
56. Synthetic incident triggers real external notification; side effect triggers incident handling.
57. Exercise event signed by production key; identity-domain violation triggers quarantine.
58. Replay payload erased but digest remains; metadata verification only, no full replay.
59. Sample audit described as complete fleet verification; assurance claim corrected.
60. Drill tests nominal behavior but omits overload/recovery failure; coverage prevents broad reliability claim.

## 12. Normative integration and precedence

This contract specializes exercise/replay evidence handling; it does not override authority, EFA, privacy, scientific admissibility or Provider contracts. Typed Authority Event Enforcement governs source PREPARE → EFA FENCE COMMIT → source ACTIVATE. Incident Response Orchestration governs incident lifecycle, severity routing, approvals, per-partition containment and Provider reconciliation. Post-Recovery Continuous Assurance governs AP/PRAP/CAO/AER/DIR/RQD/ARR. Verifier Runtime Conformance governs loaded/executing RCT and fleet adoption. Validation Specification Governance governs VPM/schema/test-corpus changes. Evidence Custody and Snapshot Closure govern lineage, receipts and consistent cuts. Claim/Revision and Decision Risk Policy govern scientific conclusions and action eligibility.

Higher-authority contracts prevail. Ambiguity is a blocker, not permission to improvise.

## 13. Implementation-readiness gates

Before implementation freeze, owners must resolve and evidence:
1. Exercise identity and production isolation, including EFA rejection and independent key domains.
2. Canonical schemas, identity rules and version governance for EPM/SPM/TGM/ICR/OVR/RPR/EDR/ESR/ECR/AERX.
3. Target inventory closure including autoscaling and ephemeral workers.
4. Injector authorization, idempotency, timeout reconciliation and delayed-command cancellation.
5. Independent kill switch and stop receipts, including unreachable partitions.
6. Controller threat model, runtime conformance, dependency independence and compromise recovery.
7. Exercise provenance propagation through queues, ETL, analytics, storage, model training and Claim ingestion.
8. Replay reproducibility, environment capture, oracle independence and nondeterminism policy.
9. Metric denominator, missingness, censoring, clock uncertainty and statistical estimation.
10. Auditor access to raw/rejected/excluded records and immutable ledger checkpoints.
11. Disaster recovery custody restoration, tombstone application, trust re-rooting and claim-specific re-appraisal.
12. Provider side-effect controls, status lookup, cancellation/compensation and SEND_UNKNOWN.
13. Privacy, legal hold, retention, erasure and synthetic-data safety.
14. Governance roles, conflicts, emergency stop/restart and post-exercise challenge.
15. Integration with PRAP/MTP/MCM/RCT/VPM, incident orchestration, TED/ICP/EFA, custody, Claims and Decision Layer.
16. Production-drill authorization policy and prohibited scenarios.
17. Independent red-team corpus with anti-poisoning controls.
18. Rollback, recovery and exercise-controller compromise drills.

**Readiness decision: NOT READY FOR IMPLEMENTATION FREEZE.** Research contract only. No implementation, tests, CI result, production drill, security certification or operational readiness is claimed.
