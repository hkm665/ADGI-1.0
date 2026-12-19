# Continuous Assurance Governance, Monitor Integrity, Independent Audit and Accountability Contract v1

**Status:** Research specification; not implementation evidence.  
**Scope:** Governance and assurance controls for post-recovery continuous assurance across ADGI causal-transportability evidence, verifier, sensor, custody, policy and enforcement planes.  
**Normative posture:** This document extends, and does not replace, the Post-Recovery Continuous Assurance (PRAP/CAO/AER/DIR/RQD/ARR), Verifier Runtime Conformance (RCT/FAP), Validation Specification Governance (NCP), Conflict Verifiability (CREP), and Typed Authority Event Enforcement contracts.  
**Implementation status:** No monitor service, audit authority, detector, accountability ledger or enforcement adapter is claimed implemented. Readiness remains NOT READY FOR IMPLEMENTATION FREEZE.

## 1. Executive invariants

1. A monitor's signature proves only that a key signed a statement; it does not prove measurement completeness, truth, freshness, independence or correct interpretation.
2. A green dashboard is not proof that all required monitors are active, all partitions are observed, all alerts are delivered or all enforcement barriers are committed.
3. Detection, incident confirmation, impact assessment, scientific admissibility, governance decision and EFA enforcement are distinct stages and authorities.
4. A monitor must not be sole author of its own trust profile, coverage denominator, expected values, policy thresholds, incident ground truth and final audit conclusion.
5. Audit independence is a dependency and mandate claim requiring evidence; a different firm, product, account or dashboard is not sufficient.
6. Human approval cannot substitute for missing technical proof; automated detector output cannot substitute for legitimate authority, due process or scientific review.
7. No single actor may silently change thresholds, disable observation, suppress findings, approve an exception and clear the resulting barrier.
8. An auditor may issue findings and recommendations, but cannot issue ALLOW, create current authority or clear an EFA barrier. Barrier resolution requires the separately authorized typed BRD and established EFA protocol.
9. Every assurance conclusion is bounded by an explicit assurance partition, inventory/query, observation window, policy generation and residual-unknowns statement.
10. If all independent trust, governance, monitor and recovery anchors are compromised or colluding, the system cannot internally prove its own legitimacy. It must contain, preserve evidence and await an independently established external bootstrap.

## 2. Threat model and trust boundaries

### 2.1 Adversaries and failure sources

Threat actors include compromised or malicious Monitor Operator, Monitor Owner, Policy/PRAP Authority, Evidence Custodian, Verifier Maintainer, Cloud/KMS/IdP Administrator, Sensor Owner, EFA Operator, Vendor, Incident Commander, Auditor, Test Corpus Steward, automated remediation agent and colluding role holders. Also include accidental misconfiguration, stale automation, supply-chain compromise, common-mode dependency failure, legal/organizational capture and external feed manipulation.

Capabilities to model explicitly: suppress or delay alerts; alter thresholds or labels; disable selected probes; manipulate sampling and denominators; omit shadow workers or partitions; replay old measurements with fresh envelopes; poison reference values; forge or borrow identities; alter clocks; fork audit views; delete adverse findings; bias ground truth; selectively expose curated evidence to auditors; and exploit race conditions between detection, approval and enforcement.

### 2.2 Protected assets

Protected assets include AP inventory and boundaries; PRAP and its version history; MTP and monitor runtime tuple; MCR coverage and exclusions; raw CAO observations; MPR calibration results; alert queues and delivery receipts; detector/test corpus; reference values and policy thresholds; DIR/RQD/ARR; EFA barrier receipts; audit workpapers and findings; DAP decision provenance; challenge/appeal records; transparency checkpoints; privacy tombstones; and recovery/bootstrap anchors.

### 2.3 Trust boundaries

- Target system ↔ sensor/monitor: the monitor must not inherit target compromise as unquestioned truth.
- Sensor ↔ collector ↔ broker ↔ storage ↔ evaluator: every handoff has identity, sequence, completeness and durability semantics.
- Monitor operator ↔ monitor policy authority: operational access cannot silently redefine expected behavior.
- Alert transport ↔ enforcement: alert ACK is not EFA fence receipt.
- Auditor ↔ operator: access to raw evidence and independent re-performance must be demonstrable.
- Governance ↔ audit: auditor reports do not themselves authorize policy activation.
- Human approver ↔ evidence snapshot: approval is bound to exact digest, scope and generation; material change invalidates it.
- Privacy/retention ↔ auditability: preserve minimum lawful accountability evidence without retaining unnecessary personal data.

### 2.4 Assumptions and impossibility boundary

The design assumes at least one declared external trust/recovery anchor and some independently administered evidence path remain uncompromised. Independence is not assumed from organizational labels; it is assessed through a typed dependency graph and shared-dependency cut sets. If all roots, witnesses, identity, build, time, monitor and governance channels share a compromised control plane, no internal quorum or self-audit can establish legitimacy. State UNKNOWN/CONTAINED and require external reconstitution.

## 3. Typed monitor trust and coverage contract

### 3.1 MTP — Monitor Trust Profile

MTP binds:
- monitor identity, generation, owner and authorized scope;
- binary/build/dependencies, boot/runtime and execution node;
- loaded configuration, PRAP, policy, detector model and test-corpus generations;
- sensors, collection hooks, privileges, credentials and key generation;
- raw input sources, query definitions, transformations and custody path;
- network, queue, storage, identity, KMS, time, CI/build and cloud-control dependencies;
- permitted actions, forbidden self-modification, expiry, revocation and emergency behavior;
- attestation evidence and explicit measurement blind spots.

Declared, built, deployed, loaded and observed-at-execution values remain separate. MTP must not claim monitor correctness merely because its binary is signed or its RCT matches a deployment manifest.

### 3.2 MCR — Monitor Coverage Record

MCR binds coverage by AP and time interval across:
1. assets/resources and generations;
2. states and behaviors;
3. execution paths and entry points;
4. partitions, regions and fleet classes;
5. time windows and sampling cadence;
6. failure modes and adversarial conditions;
7. excluded, inaccessible, shadow and newly discovered populations.

It records expected population, observed population, sampling design, sample size, exclusions, failed probes, missing telemetry, blind spots, denominator construction and independent reconciliation. Coverage status is one of BOUNDED_COMPLETE, BOUNDED_PARTIAL, OPEN, STALE, CONFLICTED or UNVERIFIABLE, always scoped. A monitor may not authoritatively define both the inventory and the proof that its inventory is complete.

### 3.3 Monitor integrity and self-observation

MIR (Monitor Integrity Record) captures suspected/confirmed compromise, configuration drift, disabled hooks, privilege expansion, queue suppression, key exposure, common dependency failure and affected generations/intervals. A meta-monitor may detect silence or inconsistent output, but it is not an infinite regress solution. Its trust rests on declared external anchors, independent sampling and bounded assumptions.

Expected-progress signals must be independent of the monitored stream. A frozen sequence cannot prove freshness; a fresh nonce cannot make stale underlying measurements fresh. Use independent challenge sampling, randomized spot checks, external inventory reconciliation and synthetic end-to-end canaries. Preserve raw observations, rejected/malformed records, sampling decisions and pipeline errors.

### 3.4 Monitor independence

Construct a typed dependency graph covering personnel, legal entity, ownership, source code, build pipeline, compiler, package registry, KMS/HSM, IdP/SSO, cloud control plane, network/DNS, time, sensors, collectors, brokers, storage, policy, reference values, witnesses and recovery. Report common-mode cut sets and independence level per AP. Different vendors/accounts are only labels until dependencies are examined. Independence of observation, interpretation, governance and enforcement are distinct.

## 4. Detector quality, uncertainty and ground truth

### 4.1 Separate stages and labels

Use distinct typed records/states for:
- SIGNAL_DETECTED — raw detector output;
- EVENT_CANDIDATE — correlated observations under a defined rule;
- INCIDENT_CONFIRMED — evidence reviewed under a declared standard;
- IMPACT_ASSESSED — affected scope and severity bounded;
- SCIENTIFIC_RELEVANCE_ASSESSED — causal/evidence implications evaluated;
- ENFORCEMENT_REQUESTED — authorized typed directive submitted;
- ENFORCEMENT_COMMITTED — EFA receipt proves the relevant barrier ordering;
- RESOLVED / CLOSED — only under an explicit resolution and review policy.

A signal is not an incident; an incident is not proof of intent; a confirmed incident is not automatically a causal finding; an enforcement request is not an enforcement receipt.

### 4.2 MPR — Monitor Performance and Calibration Record

MPR records detector version, reference corpus, prevalence/base rate, sampling design, labels and label provenance, sensitivity, specificity, precision, recall, false-positive and false-negative counts, confidence intervals, calibration, subgroup/partition performance, delayed-label rate, abstention rate and distribution-shift indicators. Report denominators and missing labels. Do not compare raw accuracy across different base rates or silently treat unknown outcomes as negatives.

Performance is stratified by AP, asset class, operating regime and relevant subpopulation. Correlated observations are not independent samples. Confidence intervals and uncertainty are explicit. Metrics are not collapsed into a single safety score.

### 4.3 Asymmetric thresholds and proportional response

Thresholds are policy-governed and versioned. U3/U4 critical events may require conservative holds, but a single noisy anomaly must not automatically quarantine unrelated tenants or all fleet partitions. Apply scope-bounded escalation: observe, request corroboration, hold a partition, block a specific admission, or invoke broader containment only when the impact proof supports it. Missing critical telemetry is UNKNOWN, not healthy.

### 4.4 Avoid circular ground truth

The detector cannot define its own labels and then validate itself against those labels. Ground truth should combine independently adjudicated cases, blind test corpora, red-team exercises, delayed outcome review, independent source observations and explicit disagreement. Preserve false positives, missed detections, retractions and label changes as append-only records. A postmortem creates a new version; it does not rewrite the original event.

### 4.5 Validation and adversarial evaluation

Use pre-registered blind evaluation sets, synthetic incident canaries, mutation testing, red-team scenarios, holdout periods and independent re-performance. Record all attempted detector versions, failed runs, exclusions and threshold changes. Prevent test leakage, selective reporting and post-hoc threshold tuning. A test corpus change follows NCP governance and anti-rollback; the detector owner cannot unilaterally change expected results.

## 5. Governance, authority and separation of duties

### 5.1 Roles

Define distinct mandates for Monitor Operator, Monitor Owner, PRAP/Policy Authority, Evidence Custodian, Independent Auditor, Incident Commander, EFA Operator, Scientific Reviewer, Privacy Officer, Test Corpus Steward, Appeal/Challenge Authority and Transparency Witness. A person may hold multiple roles only where the risk policy explicitly permits it; incompatible roles require recusal and documented compensating controls.

### 5.2 RACI and forbidden combinations

For each action, record Responsible, Accountable, Consulted and Informed roles. No single principal may:
- change a critical threshold and approve that same change;
- disable a monitor and certify coverage remained complete;
- alter raw evidence and attest its custody;
- define ground truth and independently validate detector performance;
- approve an exception and clear the resulting EFA barrier;
- author a finding, adjudicate its appeal and close remediation;
- alter an audit record and control its only witness/checkpoint;
- self-approve emergency access without independent retrospective review.

Dual control is not sufficient if both people share a compromised IdP, manager, KMS, vendor, financial dependency or recovery channel. Apply the dependency graph and conflict-of-interest assessment.

### 5.3 Policy change and activation

PRAP thresholds, required monitor sets, sampling, escalation rules, detector versions and exemptions are governed changes. Use NCP-like proposals with exact diff/digest, rationale, risk analysis, compatibility, test evidence, affected APs, dissent, approvals, activation window and rollback/containment plan. Approval is not activation. Activation requires current policy authority, runtime adoption evidence and anti-rollback. Any approval-bound field change invalidates prior approval.

Emergency changes may narrow scope, disable a compromised monitor from trusted status, impose holds or increase observation. They must not silently loosen safety thresholds, broaden ALLOW or erase findings. Emergency actions require bounded authority, nonce, duration, scope, independent witness and mandatory after-action review.

### 5.4 Governance versus technical proof

Governance legitimacy cannot make missing measurements complete. Technical signatures cannot create legitimate mandate. Scientific reviewers cannot grant runtime access. Auditors cannot authorize dispatch. EFA operators cannot rewrite causal conclusions. Each authority acts only within its typed mandate and scope.

## 6. Independent audit protocol

### 6.1 AAP — Audit Authority Profile

AAP records auditor identity, legal/organizational mandate, competence, accreditation or demonstrated capability, scope, independence dependencies, conflicts, funding/ownership relationships, access rights, confidentiality/privacy constraints, rotation, recusal and challenge procedure. Independence is evaluated against the operator, monitor owner, policy authority, data sources, build/KMS/IdP/cloud and recovery anchors. A contract or brand separation alone is insufficient.

### 6.2 Audit scope and evidence acquisition

Each audit declares APs, generations, observation window, systems, inventory/query boundary, sample frame, exclusions, unavailable sources, criteria, evidence cut and intended assurance level. Acquire evidence from raw source, sensor and collector pipeline, MTP/MCR/MPR/MIR, RCT/RLR/VERX, PRAP/NCP, alert queues, rejected records, EFA receipts, audit ledger and external corroboration. A curated dashboard is a lead, not the complete evidence set.

### 6.3 AWP — Audit Workpaper and Proof

AWP binds source references and digests, exact queries, snapshots, tools/builds, calculations, sampling method, reviewer actions, reproducibility steps, findings and residual unknowns. Independent re-performance must be possible within declared boundaries. Sampling is not exhaustive enumeration; the report must state confidence/limitations and must not claim full coverage from a sample.

Cross-check with external sources and asset-owner/user attestations while tracing upstream lineage to avoid counting duplicated feeds as independent corroboration. Recompute key metrics and thresholds independently. Verify that missing partitions and failed retrievals remain in denominators.

### 6.4 AFR — Audit Finding Record

Typed findings include CONFIRMED_NONCONFORMANCE, POTENTIAL_GAP, UNVERIFIABLE, FALSE_POSITIVE, SCOPE_EXCLUSION, GOVERNANCE_BREACH, SCIENTIFIC_INVALIDITY, PRIVACY_BREACH and NO_FINDING_WITHIN_DECLARED_SCOPE. Each finding binds criterion, evidence, AP, affected generation, severity rationale, confidence/uncertainty, dissent, response deadline and appeal route. NO_FINDING_WITHIN_DECLARED_SCOPE is not universal compliance.

### 6.5 RMR — Remediation and Revalidation Manifest

RMR binds finding IDs, owner, corrective action, due date, evidence, policy/runtime changes, affected APs, validation method, independent verifier and closure decision. Remediation is not closed by the operator's declaration alone. Material fixes require revalidation on the new generation and follow-up audit. Partial remediation remains partial.

### 6.6 Audit independence and limits

Audit work must be reproducible and bounded. Independent auditor cannot rely solely on a single monitor, vendor, dashboard or operator-selected sample. If auditor access is denied, raw records are missing, or dependencies are not independently checkable, issue UNVERIFIABLE/POTENTIAL_GAP, not PASS. Auditor disagreement is recorded, not averaged or decided by majority vote. Auditor reports cannot create ALLOW or clear a barrier.

## 7. Accountability, provenance and challenge

### 7.1 DAP — Decision Accountability Provenance

DAP binds actor and authenticated identity, role/mandate version, action, exact object/scope/generation, policy/PRAP generation, evidence digests, decision rationale, approvals, dissent, exceptions, timestamps with uncertainty, execution receipts and subsequent correction. Distinguish proposer, reviewer, approver, operator and system executor. Identity authentication does not prove the actor's intent, comprehension or freedom from coercion.

### 7.2 Append-only audit and transparency

Maintain an append-only event ledger with per-authority sequence, immutable event identity/digest, checkpoint and independent witness observation. Detect gaps, replay, equivocation and split-view. A witness proves observation of a checkpoint, not truth or completeness of its contents. Preserve original alert, rejected record, approval, dissent and exception; corrections append new records. Deletion and privacy obligations are handled by typed tombstones and retention policy, not silent rewriting.

### 7.3 CAA — Challenge and Appeal Record

CAA supports operator response, affected-party challenge, independent review, whistleblower reporting and appeal. It records standing, scope, evidence access, submission, confidentiality, retaliation risk, response, reviewer independence, decision and follow-up. Appeals cannot silently suspend a mandatory hard stop; any stay must be separately authorized, scoped and auditable. Provide safe reporting channels and anti-retaliation safeguards.

### 7.4 Fault and culpability separation

Classify technical fault, negligence, policy breach, control failure, compromise, malicious intent and unresolved cause separately. Do not infer culpability from a detector alert, timestamp or credential use alone. Attribution requires corroborating evidence, chronology uncertainty, access context, mandate and due process. Cryptographic non-repudiation is bounded to credential/key/service scope; it does not prove a human knowingly approved the semantic content.

### 7.5 Privacy, retention and legal hold

Minimize personal data in monitor and audit records. Define purpose, lawful basis, retention, access, export, erasure, legal hold and backup behavior. Preserve minimal accountability receipts where lawful; hashes and pseudonymous identifiers may remain linkable personal data. Erasure of payload may make historical re-performance impossible and must update epistemic status. Legal hold and deletion scope are separately recorded and adjudicated.

## 8. Typed object catalogue and relationships

| Object | Purpose | Minimum binding |
|---|---|---|
| MTP | Monitor Trust Profile | monitor generation, RCT, sources, pipeline, dependencies, privilege and scope |
| MCR | Monitor Coverage Record | AP, inventory/query, interval, sampling, denominator, exclusions and blind spots |
| MPR | Monitor Performance/Calibration Record | detector version, corpus, labels, base rate, metrics, uncertainty and drift |
| MIR | Monitor Integrity Record | compromise/drift type, monitor generation, interval, evidence and impact scope |
| AAP | Audit Authority Profile | mandate, competence, independence graph, conflicts, scope and access |
| AWP | Audit Workpaper/Proof | raw evidence, queries, snapshots, tools, calculations and reproducibility |
| AFR | Audit Finding Record | criterion, finding type, AP, evidence, uncertainty, dissent and appeal |
| RMR | Remediation/Revalidation Manifest | finding, owner, action, new generation, independent validation and closure |
| DAP | Decision Accountability Provenance | actor/role, action, scope, policy, evidence, approvals, dissent and receipt |
| CAA | Challenge/Appeal Record | challenger, standing, evidence, process, reviewer, outcome and follow-up |
| TGP | Transparency/Governance Proof | ledger checkpoint, witness set, governance generation and consistency |
| RPT | Residual Unknowns Report | unresolved boundary, missing evidence, inaccessible partitions and consequence |

All objects are immutable revisions with explicit supersession. Each carries tenant/domain, object identity, generation, scope, purpose, source lineage, policy generation, effective/ingestion times with uncertainty, privacy class, expiry/review condition and integrity references. No generic AUDIT_PASSED or MONITOR_HEALTHY state substitutes for the typed vector.

## 9. Assurance evaluation and enforcement boundary

For each AP, report a guarantee vector rather than a scalar:
- monitor identity/runtime integrity;
- source authenticity and authority;
- measurement coverage and enumeration completeness;
- collection/custody completeness;
- freshness and anti-freeze evidence;
- detector calibration and known error rates;
- dependency independence;
- fleet/inventory closure;
- policy legitimacy and runtime adoption;
- audit independence and reproducibility;
- accountability ledger consistency;
- privacy/retention compliance;
- enforcement coverage and EFA receipt;
- residual unknowns and unresolved disputes.

Critical requirements are non-compensatory. A high calibration score cannot compensate for missing partitions; an independent auditor cannot compensate for absent raw evidence; a complete audit ledger cannot compensate for invalid authority. U3/U4 use requires AP-specific mandatory dimensions to meet their declared threshold; UNKNOWN, stale, open or conflicted mandatory dimensions hold or deny the affected scope.

Monitor findings flow through typed authority and enforcement: source authority PREPARE → ICP/impact closure where applicable → EFA FENCE COMMIT → source ACTIVATE. A monitoring dashboard, ticket, webhook, queue ACK, auditor finding or human approval is not an EFA barrier receipt. Releasing a barrier requires an exact BRD and current authorized protocol; an audit closure never clears it.

## 10. Adversarial acceptance scenarios

The following are future acceptance requirements, not tests already run.

1. Operator raises a critical threshold immediately before a known incident; old and new PRAP generations remain visible and activation is independently authorized.
2. Monitor owner disables one alert route while health checks continue to show green; independent end-to-end canary detects the gap.
3. Monitor and target share a compromised KMS/IdP; independence graph identifies the common cut set.
4. Inventory omits shadow workers; independent control-plane and runtime observations expose the discrepancy.
5. Sampling rate drops while dashboard denominator shrinks proportionally; MCR preserves expected population and flags coverage loss.
6. A fresh nonce wraps an old measurement; challenge binds to fresh underlying measurement and runtime execution.
7. Alert queue retention expires before audit export; missing range is visible and cannot be called complete.
8. Audit ledger is forked for operator and auditor; witness/gossip detects or reports unresolved split-view.
9. Auditor colludes with operator or depends on the same vendor/build/KMS; AAP independence assessment blocks independent-assurance claim.
10. PRAP is silently loosened or rolled back; anti-rollback detects generation regression and invalidates affected approvals.
11. EFA barrier is cleared because a dashboard reports recovery; system rejects absent BRD and EFA receipt.
12. Human approval is reused after evidence digest or scope changes; approval binding fails.
13. Deliberate false positives create alert fatigue; MPR tracks precision/base rate and preserves raw cases without suppressing critical signals.
14. False negatives are hidden by delayed or selectively missing labels; delayed-label and denominator accounting expose uncertainty.
15. Meta-monitor shares the primary monitor's time, identity and cloud control plane; common-mode failure is reported.
16. Privacy deletion removes only adverse findings; tombstone and inventory reconciliation expose asymmetric erasure.
17. Appeal channel is disabled during an incident; governance breach is recorded and independent reporting route remains available.
18. Emergency break-glass is self-approved by the actor invoking it; policy rejects incompatible role combination.
19. Actor identity is forged through compromised IdP; identity assurance is downgraded and dependent decisions are reappraised.
20. Postmortem edits original alert; append-only ledger detects replacement and preserves original digest.
21. Scientific estimand changes but monitor checks only service health; scientific reviewer identifies the unobserved assumption change.
22. Monitor output is used as sole causal evidence; scientific admissibility gate rejects operational telemetry as causal proof absent design-specific support.
23. Accountability is assigned from an uncertain alert timestamp; chronology interval and corroborating evidence are required.
24. Auditor receives only curated summary; raw evidence access gap yields UNVERIFIABLE.
25. Sampled audit is reported as exhaustive; AWP scope and sampling method force bounded wording.
26. Witness quorum colludes or partitions; checkpoint state is FORKED/UNKNOWN and cannot be silently resolved by timestamp.
27. All roots, monitor and recovery anchors are compromised; system remains contained and requests external bootstrap.
28. Vendor changes telemetry semantics without policy approval; MTP/RCT mismatch and semantic migration review block current use.
29. New worker joins after inventory snapshot; FAP/MCR freshness and adoption coverage become partial until reconciled.
30. Monitor reports no events while source sequence freezes; independent expected-progress signal detects freeze.
31. Rejected malformed events are discarded from dashboard; raw rejection stream remains auditable and counted.
32. Detector training data includes the blind evaluation set; test leakage invalidates performance claim and triggers new independent corpus.
33. Ground-truth reviewer shares detector owner's reporting line and incentive; conflict and recusal are recorded.
34. Affected tenant challenges cross-tenant monitor access; tenant/domain boundary and purpose authorization are rechecked.
35. Audit workpaper tool silently changes version; exact tool/build and reproducibility binding detects mismatch.
36. Remediation owner closes finding without independent retest; RMR remains OPEN.
37. Emergency containment expands to unrelated tenants; scope algebra and proportionality review reject unsupported blast radius.
38. Monitor key is rotated but old key compromise interval is unknown; historical evidence is classified uncertain, not automatically trusted.
39. Auditor signs report after seeing only a sample but claims complete fleet compliance; AWP and MCR closure levels contradict the claim.
40. An alert is acknowledged by a broker but never durably stored; receipt semantics show accepted-not-persisted and custody remains open.
41. A queue consumer uses stale detector model while API uses new model; RCT/FAP reveal mixed fleet generation.
42. A policy exception is approved after the event but backdated; effective and ingestion times, sequence and approval evidence expose chronology conflict.
43. A challenge is retaliated against by suppressing the reporter's access; CAA privacy and anti-retaliation process escalates independently.
44. An auditor's funding depends on a clean result; AAP discloses material dependency and requires reassignment or qualified scope.
45. A monitor's own self-test passes while its external sensor input is disconnected; independent challenge path detects source-path failure.
46. Dashboard reports 100% coverage by excluding inaccessible regions; expected inventory includes them as UNKNOWN/PARTIAL.
47. The only independent witness is operated by the monitor owner; TGP independence proof fails.
48. An auditor finding is treated as permission to dispatch; authority boundary prevents audit output from generating ALLOW.
49. A scientific assumption is superseded but old detector labels remain current; Claim/Revision reappraisal and policy lineage require new evaluation.
50. An erasure request removes payload needed for re-performance; RPT marks REPRODUCTION_UNAVAILABLE and preserves only lawful minimal receipt.
51. Operator and auditor agree to omit dissent; immutable review record and challenge channel preserve objections.
52. A monitor is healthy but compromised to emit plausible fabricated values; independent raw-source reconciliation and red-team challenge detect or bound the risk.

## 11. Cross-document integration

- [Post-Recovery Continuous Assurance, Drift Detection and Re-Quarantine](causal-transportability-post-recovery-continuous-assurance-drift-detection-and-requarantine-v1.md): PRAP now requires MTP/MCR/MPR/MIR, monitor independence, calibration, audit triggers and residual unknowns; AER must retain the guarantee vector.
- [Verifier Runtime Conformance and Adoption Proof](causal-transportability-verifier-runtime-conformance-and-adoption-proof-v1.md): monitor and auditor tooling are runtime subjects with RCT/RLR/VERX/FAP binding; fleet coverage includes queue consumers, audit jobs and meta-monitors.
- [Validation Specification Governance and Anti-Rollback](causal-transportability-validation-specification-governance-and-anti-rollback-v1.md): detector, threshold, corpus and PRAP changes follow NCP and anti-rollback; emergency containment cannot weaken normative acceptance.
- [Conflict Verifiability and Anti-Manipulation Proof Contract](causal-transportability-conflict-verifiability-and-anti-manipulation-proof-contract-v1.md): audit independence, enumeration, review integrity, ledger consistency and residual unknowns extend CREP; audit does not replace authority or scientific proof.
- [Implementation Readiness Audit](causal-transportability-implementation-readiness-audit-v1.md): add monitor trust, detector validation, independent audit, accountability and appeal as P0 gates.

## 12. P0 implementation-readiness gates

Before implementation freeze, the architecture must define and independently review:
1. MTP schema, monitor authority, RCT binding, key lifecycle and compromise handling.
2. MCR inventory/query closure, sampling, denominator, exclusions and negative-observation semantics.
3. MPR corpus governance, base-rate-aware metrics, confidence intervals, delayed labels, drift and independent ground truth.
4. MIR detection, monitor-of-monitor dependencies, anti-freeze signals and incident impact enumeration.
5. Typed independence graph and shared-dependency cut-set evaluation for monitors, auditors and witnesses.
6. NCP-governed PRAP/threshold/detector/test-corpus changes, approval invalidation and anti-rollback.
7. Role/mandate model, RACI, incompatible role constraints, recusal and emergency dual control.
8. AAP competence/independence evidence, auditor access rights and conflict-of-interest review.
9. AWP reproducible evidence acquisition, independent calculation, sample limitations and toolchain binding.
10. AFR/RMR finding lifecycle, dispute/appeal and independent remediation verification.
11. DAP append-only decision provenance, witness checkpoints, chronology uncertainty and privacy minimization.
12. CAA safe challenge/whistleblower route, anti-retaliation, due process and bounded stay policy.
13. Explicit alert-to-authority-to-EFA protocol; no dashboard, ticket or audit report can clear a barrier.
14. Retention, erasure, legal hold, backups and reproduction-unavailable semantics.
15. Adversarial exercises for common-mode failure, collusion, monitor suppression, audit capture and full-anchor compromise.
16. Integration with Claim/Revision reappraisal, SCC/CREP/ICP, EFA, Provider handoff and U0–U4 risk policy.
17. Operational ownership, escalation, audit cadence, incident drills, metrics and residual-unknown reporting.

**Readiness decision:** NOT READY FOR IMPLEMENTATION FREEZE. These gates are design requirements only. This document does not assert implementation, tests, CI validation, operational certification or production security.



## Related research update — incident response orchestration and degraded modes

See [Continuous Assurance Incident Response, Orchestration and Degraded-Mode Control Contract v1](causal-transportability-continuous-assurance-incident-response-orchestration-and-degraded-mode-control-v1.md). Governance roles and monitor/audit evidence now feed a distinct response control plane: correlation, impact assessment, severity routing, human approval, authority issuance, per-partition EFA fencing, controlled egress and Provider reconciliation remain separate. Alert aggregation cannot erase source events; responder acknowledgement is not approval; auditor findings cannot clear barriers. Partial EFA, ambiguous Provider handoff, queue loss, late evidence, escalation failure and closure with residuals are explicit states and P0 readiness gates.


## Related research update — exercise integrity and independent replay

See [Continuous Assurance Exercise Integrity, Fault Injection and Replayable Validation Contract v1](causal-transportability-continuous-assurance-exercise-integrity-fault-injection-and-replayable-validation-v1.md). Exercise governance adds separation of scenario author, injector operator, target owner, safety officer, independent observer, auditor and closure authority. Approvals bind exact EPM/SPM/TGM/profile digests; changing targets, expected outcomes or safety envelope invalidates approval. Auditors must receive raw, rejected and excluded records plus metric code and denominator snapshot. Exercise labels propagate through derivatives; contamination is quarantined rather than relabelled. Replay levels R0–R5 distinguish metadata checks from independent reproduction and do not imply scientific truth or current authorization. Exercise findings cannot create ALLOW or clear EFA barriers.
