# Continuous Assurance Incident Response, Orchestration and Degraded-Mode Control Contract v1

**Status:** Research specification only.  
**Scope:** Alert-to-response orchestration for continuous assurance across Assurance Partitions (APs), monitors, incident governance, authority services, EFA partitions, controlled egress and Provider handoff.  
**Normative dependencies:** Post-Recovery Continuous Assurance; Continuous Assurance Governance and Monitor Integrity; Typed Authority Event Enforcement; ASC Dispatch Runtime Boundary; State Interlock Audit; Decision Risk Policy; Implementation Readiness Audit.  
**Implementation status:** No incident orchestrator, alert router, escalation engine, EFA adapter, on-call system or automated response is claimed implemented.

## 1. Executive invariants

1. **Detection is not response; response request is not enforcement.** A signal, alert, ticket, page, operator acknowledgement, queue acknowledgement or incident declaration cannot itself create ALLOW, clear a barrier or prove a fence.
2. **The response unit is a bounded AP and typed impact scope**, not a dashboard, service name or organization-wide status label.
3. **Severity, confidence, urgency, blast radius and action authority are independent dimensions.** Do not compress them into one priority score.
4. **Deduplication must not erase evidence.** Alert aggregation may create a parent incident, but each source event, affected AP and per-partition disposition remains traceable.
5. **Escalation is monotonic for unresolved hard constraints.** A lower-severity duplicate, stale dashboard or operator acknowledgement cannot downgrade an active hard block.
6. **Partial availability is not global success.** EFA partition results are reported individually; partial fence, unknown fence and unreachable partition remain explicit.
7. **Human and automated responders race under the same authority protocol.** A faster automation cannot bypass policy, and a later human approval cannot overwrite a committed fence.
8. **Approval binds exact evidence and scope.** Any material change to evidence digest, AP, policy generation, action, provider route or target invalidates the approval.
9. **Timeout means outcome unknown unless the protocol proves otherwise.** Never blind-retry an ambiguous EFA commit, dispatch or Provider handoff.
10. **Containment and recovery are separate workflows.** A barrier does not expire into ALLOW; recovery requires new evidence and an exact authorized resolution.
11. **U3/U4 fail closed for mandatory unknowns, while containment remains proportional.** Do not expand one partition's incident into unrelated tenants without impact proof.
12. **Every response decision preserves dissent, uncertainty, rejected actions, race outcomes and residual unknowns.**

## 2. Response control-plane model

### 2.1 Plane separation

The orchestration model has distinct planes:
- **Observation plane:** sensor/monitor/collector, CAO, MCR, MPR, MIR, raw event custody.
- **Correlation plane:** event identity, deduplication, causal/temporal correlation, AP mapping, impact hypothesis.
- **Incident governance plane:** severity assessment, incident commander, scientific/privacy/security review, human approval and challenge.
- **Authority plane:** source authority and typed event issuance, signed bounded directives, impact completeness evidence.
- **Enforcement plane:** EFA partition fencing, Admission/Dispatch ordering, controlled egress and receipts.
- **Provider plane:** external acceptance, status lookup, cancellation/compensation and receipt.
- **Audit plane:** immutable incident ledger, DAP, AFR/RMR, witness checkpoints and post-incident review.

A plane may provide evidence to another plane but cannot silently inherit its authority. In particular, correlation does not grant authority; incident command does not create EFA permission; EFA receipt does not prove source evidence truth; Provider acknowledgement does not prove downstream completion.

### 2.2 Typed objects

| Object | Purpose | Required bindings |
|---|---|---|
| RCE — Response Correlation Event | normalized event candidate | source event IDs/digests, AP candidates, time interval, detector and schema versions |
| ICM — Incident Case Manifest | stable incident case identity | tenant/domain, incident generation, AP set, evidence cut, scope and status |
| IAP — Impact Assessment Package | bounded affected scope | selector, inventory snapshot, ICP/coverage proof, inclusions, exclusions and unknowns |
| SPM — Severity Profile Manifest | severity policy | harm classes, impact dimensions, thresholds, policy generation and use tier |
| RDM — Response Decision Manifest | chosen response | exact action, AP, evidence, authority, approval, expiry and rollback/compensation limits |
| EAM — Escalation Assignment Manifest | on-call and role routing | role, mandate, rotation generation, delivery attempts, acknowledgement and fallback |
| RAR — Response Action Receipt | action lifecycle | idempotency key, authority sequence, EFA receipt, provider receipt and result |
| PDR — Partition Degradation Record | partial/unavailable EFA state | partition, epoch, request range, fence status, retry/reconcile cursor and residual risk |
| HCR — Human Control Record | human intervention | identity/role, exact digest, action, rationale, approval expiry, dissent and conflicts |
| RCR — Recovery/Closure Record | resolution and closure | barrier IDs, BRD, revalidation, residual unknowns, postmortem and independent review |
| RPT — Response Residuals Report | unresolved response facts | inaccessible partitions, ambiguous handoffs, missing receipts and unverified effects |

All records are append-only revisions, typed and scoped. A stable incident ID does not imply the evidence or response generation is unchanged.

## 3. Event identity, correlation and alert-storm control

### 3.1 Preserve source events; aggregate views only

Every source event retains its own event identity, source authority, monitor generation, raw digest, AP mapping, sequence and observation/ingestion times. RCE may link events into a correlated incident, but must not replace source records or merge conflicting assertions into one synthetic fact.

Deduplication key is a policy-defined tuple such as source identity + source event ID + generation + content digest. Similar text, same alert title or nearby timestamps are insufficient. Same ID with different digest is an event conflict; same digest from different sources may be duplicate lineage, not independent corroboration.

### 3.2 Correlation dimensions

Correlate only with explicit evidence:
- shared asset/resource generation or AP;
- causal dependency or custody lineage;
- common detector, monitor or dependency failure;
- overlapping bounded impact selector;
- compatible event semantics and schema;
- temporal overlap with clock uncertainty;
- source independence and known duplication lineage.

Correlation confidence is not incident severity. A low-confidence correlation can still justify narrow containment if the potential harm is high and the action is reversible; a high-confidence low-impact signal does not justify broad fleet quarantine.

### 3.3 Alert storm and overload

When event rate exceeds capacity:
1. preserve raw events durably or record an explicit loss range;
2. prioritize routing without deleting lower-priority evidence;
3. aggregate notifications while retaining per-event identities and AP links;
4. reserve capacity for hard-stop, privacy, security and EFA/Provider ambiguity events;
5. expose queue lag, dropped/invalid records, backpressure and storage saturation as first-class incidents;
6. prevent retry storms with bounded backoff, jitter and idempotency;
7. never lower critical thresholds or discard dissent automatically to restore dashboard health.

If durable intake is unavailable, emit a bounded custody gap and degrade affected APs to UNKNOWN. A dashboard that silently truncates alerts is a control-plane failure.

### 3.4 Event ordering

Within one authority partition, use its monotonic generation/sequence and causal links. Across authorities, do not infer a total order from timestamps. Store effective time, observed time, ingestion time and clock uncertainty separately. A late event may reopen impact enumeration and trigger a new incident revision; it cannot rewrite the prior incident snapshot.

## 4. Severity, priority and response selection

### 4.1 Independent assessment vector

SPM evaluates at least:
- potential harm magnitude and reversibility;
- affected AP count and tenant/domain scope;
- confidence in detection and impact evidence;
- exposure duration and time sensitivity;
- scientific/causal relevance;
- privacy/legal obligations;
- operational blast radius of response;
- uncertainty and missing telemetry;
- U0–U4 use tier;
- EFA/Provider execution state and in-flight work.

Do not combine these into a single scalar. A policy may derive a routing tier, but must preserve the underlying vector and explain hard constraints.

### 4.2 Routing priority versus action authority

Priority determines who is paged and how quickly; it does not determine which action is authorized. A P0 page does not authorize global shutdown. A low urgency event may still require an immediate narrow admission hold if a mandatory trust root is revoked. Response action must pass authority, scope, risk and EFA checks independently.

### 4.3 Response classes

- **OBSERVE:** preserve and enrich evidence; no permission change.
- **REQUEST_CORROBORATION:** obtain independent observations or human review.
- **HOLD_NEW_ADMISSION:** block new use for a specific AP while preserving in-flight state.
- **FENCE_SCOPE:** commit typed barrier for a bounded AP/scope.
- **QUARANTINE_EVIDENCE:** prevent evidence from supporting new claims; preserve historical audit.
- **PAUSE_DISPATCH:** stop not-yet-handed-off actions where the controlled egress can prove it.
- **CANCEL_OR_COMPENSATE:** invoke provider contract only where cancellation semantics are proven.
- **RESTRICT_TO_HISTORICAL:** allow only clearly marked U0 historical inspection.
- **REVALIDATE_OR_REDERIVE:** create new Claim/Revision or analysis under current evidence.
- **EXTERNAL_ESCALATION:** request regulator, provider, customer or independent recovery authority action under its mandate.

Actions have explicit scope, reversibility, preconditions, expiry/review condition and residual effects. No action silently broadens scope.

## 5. Escalation, on-call and human control

### 5.1 EAM and role routing

EAM binds the on-call schedule generation, role mandate, eligible principals, contact channel, delivery receipts, acknowledgement deadline, fallback chain and conflict-of-interest exclusions. An acknowledgement proves only that a channel reports receipt, not that a human understood or accepted responsibility.

If no eligible responder acknowledges:
- escalate to the next independent role/rotation;
- preserve attempts and delivery failures;
- invoke only pre-authorized bounded containment;
- do not convert silence into approval;
- do not let the alerting operator self-approve a privileged exception.

### 5.2 Incident commander boundaries

Incident Commander coordinates the case, assigns work and recommends response. The role cannot alter source authority, rewrite scientific findings, waive mandatory U3/U4 proof, clear EFA barriers or approve its own conflict. Separate Security/Privacy/Scientific/Legal reviewers are engaged according to typed impact.

### 5.3 Human-in-the-loop binding

HCR must bind exact ICM/RDM digest, AP set, evidence cut, SPM/PRAP generation, action, target, provider route, expiry and any conditions. Evidence, scope, policy or route change invalidates approval. A human may choose a narrower action or defer, but cannot turn UNKNOWN into PASS or override a hard stop. Record dissent and rationale.

### 5.4 Automation limits

Automation may:
- normalize and correlate events;
- calculate impact candidates;
- page eligible roles;
- request independent evidence;
- execute pre-authorized reversible holds within a bounded AP;
- submit typed directives through authorized services;
- reconcile receipts and surface unknown states.

Automation may not:
- mint authority or broaden its own scope;
- alter policy thresholds/corpus;
- self-approve break-glass;
- infer incident intent or culpability;
- clear barriers based on dashboard health;
- retry ambiguous non-idempotent actions blindly;
- claim global completion from partial partition results.

## 6. EFA partial availability and degraded modes

### 6.1 Partition outcomes are explicit

For each EFA partition, record one of:
- FENCE_COMMITTED;
- FENCE_PENDING;
- FENCE_UNKNOWN;
- FENCE_FAILED;
- PARTITION_UNREACHABLE;
- NOT_IN_SCOPE_WITH_PROOF.

Aggregate states:
- FENCED_ALL — all required partitions have verified receipts;
- PARTIALLY_FENCED — some committed, others not;
- FENCE_PENDING — work is still in progress;
- FENCE_UNKNOWN — outcome cannot be established;
- FENCE_FAILED — required action definitively failed;
- SCOPE_INCOMPLETE — required partition inventory is not closed.

Never call PARTIALLY_FENCED or FENCE_UNKNOWN “contained”. Report which requests/partitions may still proceed.

### 6.2 Safety during EFA outage

When EFA is unavailable:
1. stop issuing new high-impact admissions/dispatches for affected APs if local enforcement can safely do so;
2. preserve a signed source PREPARE intent and its exact scope;
3. mark enforcement as pending/unknown; do not activate source-side claim that revocation is complete;
4. reconcile EFA partition generation, sequence and receipt after recovery;
5. continue containment only within independently proven local controls;
6. keep non-affected partitions available only if partition isolation and scope closure are proven;
7. if cross-partition atomicity is required but unavailable, return CROSS_PARTITION_ATOMICITY_UNAVAILABLE and do not simulate success with sequential best effort.

A control-plane outage must not cause fail-open. But indiscriminate global shutdown is not automatically safer; use AP-bounded controls and record residual exposure.

### 6.3 Multi-authority revocation and retries

Follow typed source PREPARE → EFA FENCE COMMIT → source ACTIVATE. If any stage times out, determine whether the operation committed using its stable idempotency key and authoritative status lookup. If outcome remains unknown, preserve FENCE_UNKNOWN and reconcile; do not create a new logical revocation or issue a contradictory activation.

### 6.4 Dispatch race and controlled egress

Admission and dispatch must be ordered against revocation in the relevant EFA/egress authority domain. A worker cannot bypass controlled egress using direct Provider credentials. A paused stale worker must be fenced at the protected resource; lease expiry alone is insufficient. SEND_UNKNOWN requires Provider status lookup or reconciliation, never blind retry.

If Provider has already accepted the request, an EFA barrier cannot recall it. Record Provider request ID, payload digest, idempotency scope, receipt, cancellation capability and downstream uncertainty. Escalate compensation separately.

### 6.5 Degraded mode matrix

| Dependency state | U0 historical | U1/U2 interpret/advice | U3/U4 high impact |
|---|---|---|---|
| Monitor missing, independent source available | historical with warning | bounded review if evidence supports | hold affected AP until mandatory coverage restored |
| Monitor and independent source both missing | historical-only if preserved | UNKNOWN | deny/hold |
| EFA partition unavailable | no current authorization claim | no claim of committed containment | hold/deny affected AP; reconcile |
| Witness unavailable | preserve local evidence, mark checkpoint stale | qualified review | hold if witness is mandatory |
| Auditor unavailable | preserve records; audit pending | limited operation per policy | no bypass of mandatory independent review |
| Provider status unknown after handoff | report historical handoff | no duplicate dispatch | reconcile; no blind retry |
| Inventory closure incomplete | bounded known subset only | scope-narrowed | hold unknown partitions |

This matrix is a policy template, not an automatic universal rule. Each AP's PRAP and U0–U4 policy must specify mandatory dependencies.

## 7. Idempotency, deadlines, SLO and race safety

### 7.1 Idempotency domains

Use distinct stable keys for:
- source event ingestion;
- incident case creation/revision;
- authority directive issuance;
- per-EFA-partition fence commit;
- dispatch admission;
- Provider handoff;
- cancellation/compensation;
- audit finding/remediation.

A single generic idempotency key across these domains is unsafe. Each key binds action type, tenant/domain, AP, generation, scope, payload digest and expiry/replay horizon.

### 7.2 Deadlines and timeout semantics

Record deadline policy and timeout stage. Timeout outcomes are NOT_STARTED only when proven, COMMITTED only with authoritative receipt, otherwise UNKNOWN. Retrying is permitted only where the recipient contract guarantees durable idempotency across the full retry horizon and supports status lookup. Clock uncertainty is included in deadline evaluation.

### 7.3 Race arbitration

Concurrent human and automated actions serialize through the same authority/EFA ordering domain. Define deterministic conflict handling:
- deny/block wins over allow for the same scope where policy is deny-overrides;
- narrower action may coexist with broader block but cannot clear it;
- stale approval loses to changed evidence/policy digest;
- later timestamp alone does not win;
- contradictory same-generation directives become conflict/unknown until authority resolves;
- action already accepted by Provider is recorded as in-flight/external, not pretended cancelled.

### 7.4 Operational SLO versus safety proof

Measure detection latency, durable intake latency, escalation latency, EFA commit latency, Provider reconciliation latency, alert delivery, queue lag, dropped events and on-call response. Keep denominators fixed to expected AP/event population; missing telemetry cannot improve SLO. SLO attainment is not proof of monitor integrity, scientific validity, authority or enforcement coverage.

## 8. Incident lifecycle and closure

Lifecycle:
1. DETECTED — preserve source records.
2. CORRELATING — create RCE and candidate APs.
3. IMPACT_ASSESSING — establish IAP, coverage and residual unknowns.
4. TRIAGED — assign SPM routing tier and incident roles.
5. RESPONSE_PROPOSED — create RDM and exact action.
6. AUTHORITY_PENDING — source authority validates mandate and scope.
7. FENCE_PENDING — EFA per-partition ordering and commit.
8. PARTIALLY_CONTAINED / CONTAINED / CONTAINMENT_UNKNOWN — derived only from receipts and closure proof.
9. MONITORING — observe effects and late evidence.
10. REMEDIATION — create RMR and new generations.
11. REVALIDATION — independent evidence and Claim/Revision reassessment.
12. RESOLUTION_PROPOSED — exact BRD where barrier resolution is requested.
13. RESOLUTION_COMMITTED — EFA receipt proves only the specified barrier resolution.
14. CLOSED_WITH_RESIDUALS — RCR/RPT state remaining uncertainty and follow-up.

No state transition is based only on an operator changing a dashboard field. Closure does not erase original event or incident records. Reopened incidents create a new revision linked to the prior case.

## 9. Metrics and governance safeguards

Track:
- event intake completeness and rejected/lost ranges;
- correlation false merges and missed links;
- AP inventory closure and unknown partition count;
- alert queue saturation and routing delivery;
- time-to-human acknowledgement, distinct from time-to-understanding;
- time-to-authority decision and per-partition EFA receipt;
- partial/unknown fence duration;
- Provider ambiguous handoffs and reconciliation backlog;
- false positive/negative outcomes and label delay;
- approval invalidation frequency and stale approval rejection;
- scope expansion/narrowing and residual exposure;
- remediation age and independent revalidation;
- audit findings, dissent, appeal outcomes and retaliation reports.

Do not reward responders solely for low incident counts, fast closure, green dashboards or low quarantine duration. Such incentives encourage under-reporting, scope shrinking, false closure and threshold manipulation. Metrics require independent denominator and lineage.

## 10. Adversarial acceptance scenarios

These are future requirements, not tests already run.

1. Alert storm overwhelms intake; system records durable gap and protects critical reserve capacity.
2. Correlator merges two unrelated tenants because alert text matches; AP boundary prevents merge.
3. Duplicate feed is counted as independent corroboration; lineage graph exposes shared upstream source.
4. Same event ID arrives with a different digest; event enters conflict rather than overwrite.
5. Late event changes affected interval; new incident revision reopens impact assessment without rewriting old snapshot.
6. Alert priority is manipulated upward to obtain broad shutdown; severity and action authority remain separate.
7. Critical low-frequency event is hidden by aggregation; per-event traceability and reserved routing preserve it.
8. Queue lag rises while dashboard remains green; expected-progress monitor raises control-plane incident.
9. On-call channel ACKs but responder is unavailable; acknowledgement is not treated as understanding/approval.
10. All eligible responders are unavailable; only pre-authorized bounded containment runs.
11. Incident commander attempts to clear EFA barrier; authority boundary rejects it.
12. Human approval is reused after AP scope changes; digest binding invalidates approval.
13. Automation races with human deny; both serialize through the same authority ordering.
14. Automation attempts to override a human hard stop; policy rejects.
15. Human attempts to override missing scientific evidence; system remains UNKNOWN/blocked.
16. One EFA partition commits while another is offline; aggregate state is PARTIALLY_FENCED.
17. EFA timeout occurs after commit; status lookup reconciles without duplicate logical directive.
18. EFA timeout occurs before commit but cannot be proven; state remains FENCE_UNKNOWN.
19. Cross-partition atomicity is required but unavailable; system returns explicit unavailable outcome.
20. Sequential best-effort fences are incorrectly reported as atomic; acceptance rejects claim.
21. Local worker stops dispatch but direct Provider credential bypasses egress; architecture test fails.
22. Paused stale worker resumes after lease expiry; protected resource fencing rejects stale token.
23. Provider accepted request before revocation; record external in-flight state and do not claim recall.
24. SEND_UNKNOWN triggers automatic retry; retry is blocked absent Provider idempotency/status contract.
25. Provider status endpoint unavailable; residual ambiguity remains and operator escalation begins.
26. A cancellation request is acknowledged but not executed; receipt stages distinguish request from completion.
27. A lower-severity duplicate attempts to downgrade an unresolved hard block; monotonic constraint remains.
28. Alert storm causes operator to lower threshold without NCP; policy activation is rejected.
29. Queue retention expires before event archival; custody gap blocks completeness claim.
30. An AP is removed from dashboard to improve SLO; fixed expected denominator detects omission.
31. A responder closes incident to meet SLA while remediation remains unverified; RCR remains open.
32. Recovery certificate expires; barrier does not automatically clear.
33. A late revocation arrives after closure; new incident revision and impact reappraisal occur.
34. Audit report says “passed” but omits inaccessible partition; closure is scope-limited/UNVERIFIABLE.
35. Human and automation issue contradictory same-generation directives; conflict is preserved, not resolved by timestamp.
36. Break-glass user self-approves and clears own barrier; role constraints reject.
37. Incident action broadens to unrelated tenants without IAP proof; scope algebra blocks.
38. A narrow hold is available but broad global shutdown is proposed; proportionality review requires rationale.
39. Monitor and EFA share compromised identity plane; common-mode failure degrades both assurances.
40. Witness is unavailable during response; stale checkpoint is explicit and mandatory-use policy applies.
41. Audit/response tools deploy mixed RCT generations; runtime conformance blocks trusted operation.
42. Human responder changes target/provider route after approval; approval invalidates.
43. A dashboard status is manually set to CONTAINED; derived state ignores the mutable field.
44. A late Provider receipt proves acceptance before a fence; chronology is reconciled with uncertainty, not rewritten.
45. One partition's recovery is mistaken for fleet recovery; FAP/AP coverage prevents global closure.
46. Response SLO denominator excludes dropped events; MCR and intake ledger expose mismatch.
47. A false-positive flood is deliberately generated to distract responders; prioritization retains independent hard-stop signals.
48. Appeal request arrives during active incident; challenge is recorded without silently suspending mandatory barrier.
49. Affected party reports an omitted resource; inventory reopens and impact is re-enumerated.
50. An incident is closed while SEND_UNKNOWN remains; RPT forces CLOSED_WITH_RESIDUALS or keeps case open.
51. A source authority PREPARE is recorded but EFA commit is absent; source activation cannot claim revocation complete.
52. EFA commits fence but source activation fails; fence remains and reconciliation continues.
53. A queue retries directive with a new idempotency key; duplicate action risk is flagged and no blind retry occurs.
54. A responder's identity is valid but mandate expired; EAM/AAP role check rejects action.
55. An automation model recommends action based on a superseded PRAP; RDM binds current policy and blocks stale result.
56. Operator suppresses alert to protect uptime metric; immutable intake and independent audit expose suppression.
57. An outage leads to fail-open for U4; mandatory dependency rule denies.
58. Global shutdown is triggered from one AP signal; proportional scope proof is required and absent scope remains unaffected.
59. Provider cannot cancel an accepted request; system records non-recallable side effect and compensation path.
60. All independent response, witness and recovery anchors are compromised; system remains contained and requests external bootstrap.

## 11. Cross-document integration

- **Post-Recovery Continuous Assurance:** CAO/AER/DIR feed RCE/ICM; RDM actions produce typed RQD; ARR does not imply current response readiness.
- **Monitor Integrity and Independent Audit:** MTP/MCR/MPR/MIR govern observation trust; AAP/AWP/AFR/RMR audit response; DAP/CAA/TGP/RPT preserve accountability and challenge.
- **Typed Authority Event Enforcement:** all hard response directives use source PREPARE → EFA FENCE COMMIT → source ACTIVATE; ICP bounds impact; no alert or ticket is a fence.
- **ASC Dispatch Runtime Boundary:** Admission/Dispatch and controlled egress serialize against revocation; stale workers are fenced; SEND_UNKNOWN is reconciled.
- **State Interlock Audit:** response lifecycle must respect approval binding, cache separation, Admission Fence and in-flight state.
- **Decision Risk Policy:** SPM/RDM preserve U0–U4 use tiers, identified sets and robust risk; operational urgency cannot replace decision risk.
- **Implementation Readiness Audit:** add response orchestration, partial EFA, queue integrity, Provider ambiguity, race arbitration, on-call authority and closure-with-residuals gates.

## 12. P0 implementation-readiness gates

Before implementation freeze, define and independently review:
1. RCE/ICM identity, revision and source-event preservation.
2. Correlation semantics, duplicate lineage, cross-authority chronology and event conflict handling.
3. Durable intake, overload/backpressure, loss-range accounting and reserved critical capacity.
4. SPM vector, response class mapping, proportionality and U0–U4 hard constraints.
5. EAM role/mandate, acknowledgement semantics, fallback and on-call independence.
6. HCR approval digest binding, invalidation and dissent preservation.
7. Automation capability limits and common authority ordering with human actions.
8. Per-partition EFA outcomes, partial/unknown semantics and multi-authority reconciliation.
9. Cross-partition atomicity detection and explicit unavailable response.
10. Stable idempotency domains, timeout/status lookup and no-blind-retry policy.
11. Controlled egress enforcement, worker fencing and Provider contract completeness.
12. In-flight Provider acceptance, cancellation/compensation and SEND_UNKNOWN handling.
13. Incident lifecycle, late evidence, reopen, closure-with-residuals and BRD resolution.
14. Immutable RAR/DAP/AWP/RPT records, witness checkpoint and privacy/retention.
15. SLO denominator integrity and incentive/alert-fatigue safeguards.
16. Adversarial drills for alert storms, collusion, partial EFA outage, queue loss, stale worker and all-anchor compromise.
17. End-to-end integration with PRAP, MTP/MCR/MPR/MIR, ICP, TED, ASC, Admission, Dispatch, Claim/Revision and Provider receipts.

**Readiness decision:** NOT READY FOR IMPLEMENTATION FREEZE. This document is a research contract only. It does not assert implementation, tests, CI validation, production operation or security certification.


## Related research update — exercise integrity, fault injection and replayable validation

See [Continuous Assurance Exercise Integrity, Fault Injection and Replayable Validation Contract v1](causal-transportability-continuous-assurance-exercise-integrity-fault-injection-and-replayable-validation-v1.md). Incident response exercises now have explicit EPM/SPM/TGM/ICR/OVR/RPR/EDR/ESR/ECR/AERX records; exercise and production identity/authority are disjoint; stop commands require per-target cessation receipts; rollback is not time reversal; and Provider ambiguity remains subject to status reconciliation. Exercise class, target inventory closure, safety envelope, denominator rules and late evidence are part of the evidence package. Synthetic, injected and replayed records cannot silently become production events or scientific Claims. Sixty adversarial scenarios and 18 readiness gates are specified. Research-only; no drill controller or replay engine is claimed implemented.
