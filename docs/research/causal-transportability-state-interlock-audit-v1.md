# Causal Transportability State Interlock Audit v1

Status: research-only cross-specification audit. This document consolidates the decision-risk policy, causal evidence lifecycle, SCC assurance, OGM runtime compatibility, and Admission Fence constraints. It does not claim that any enforcement mechanism is implemented.

## 1. Audit scope and outcome

Audited documents:
- `causal-transportability-framework-v1.md`
- `causal-transportability-target-data-and-sensitivity-v1.md`
- `causal-transportability-evidence-lifecycle-ogm-governance-v1.md`
- `causal-transportability-cross-source-snapshot-closure-v1.md`
- `causal-transportability-ogm-runtime-compatibility-audit-v1.md`
- `causal-transportability-decision-risk-policy-v1.md`

The documents can be made mutually consistent, but they currently describe separate axes and lifecycle fragments rather than one executable interlock contract. The primary design risk is not a single wrong enum; it is an unsafe composition in which each subsystem returns a locally valid result while the combined action is no longer authorized or scientifically admissible.

The audit establishes five independent state dimensions and one request lifecycle. They must not be collapsed into a single status field or confidence score.

## 2. Canonical state vector

For a requested action, evaluate the following vector against one exact ClaimIdentity, RevisionManifest, SCC, DecisionPolicy, subject, purpose, target scope, and payload:

```text
EvaluationStateV1 = {
  identification_status,
  estimation_status,
  precision_status,
  transport_assessment,
  scc_closure_status,
  scc_trust_assurance,
  operational_availability,
  use_class,
  decision_risk_result,
  authorization_epoch_vector,
  admission_request_state
}
```

### 2.1 Scientific evidence axes (preserve existing definitions)

- `identification_status`: POINT_IDENTIFIED / PARTIALLY_IDENTIFIED / UNIDENTIFIED / NOT_ASSESSED.
- `estimation_status`: NOT_ESTIMATED / ESTIMATED / PARTIALLY_ESTIMATED / ESTIMATION_FAILED.
- `precision_status`: ADEQUATE / INADEQUATE / NOT_ASSESSED.
- `transport_assessment`: TRANSPORTABLE / CONDITIONALLY_TRANSPORTABLE / NON_TRANSPORTABLE / PARTIALLY_TRANSPORTABLE / INSUFFICIENT_EVIDENCE / CONFLICTED / NOT_ASSESSED.

These are not mutually substitutable. In particular:
- point identification does not imply adequate precision;
- estimation success does not imply identification;
- `INSUFFICIENT_EVIDENCE` does not mean `NON_TRANSPORTABLE`;
- `PARTIALLY_TRANSPORTABLE` must resolve to a named restricted estimand or an explicit identified set for the original estimand;
- `CONDITIONALLY_TRANSPORTABLE` requires its condition set to be carried into every downstream evaluation.

### 2.2 SCC closure and trust axes

Keep two separate groups:

**Closure:** `CLOSED_STRONG`, `CLOSED_STAGGERED_CONDITIONAL`, `CLOSED_COMPONENTS_ONLY`, `OPEN_DEPENDENCY`, `TEMPORALLY_INCOMPATIBLE`, `ESTIMAND_INCOMPATIBLE`, `LEAKAGE_SUSPECTED`, `UNVERIFIABLE`.

**Trust assurance:** integrity, authenticity, authority, validator assurance, scientific review, revocation freshness, scope match, and use-class authorization. Each field must be independently represented as PASS / FAIL / UNKNOWN / NOT_APPLICABLE with supporting evidence reference and evaluated-at time. Avoid a single `trusted=true`.

A closure status is not a signature verdict; a valid signature is not scientific adequacy. `CLOSED_COMPONENTS_ONLY` means components are individually fixed, not that the formula's transitive dependencies or cross-source compatibility are closed.

### 2.3 Runtime and governance axes

- `operational_availability`: ACTIVE / RESTRICTED / SUSPENDED / SUPERSEDED / ARCHIVED / FROZEN.
- `use_class`: U0 / U1 / U2 / U3 / U4, bound to an immutable DecisionPolicyV1.
- `decision_risk_result`: FAVORABLE_ROBUST / FAVORABLE_EXPECTED_ONLY / AMBIGUOUS / UNFAVORABLE_ROBUST / RISK_LIMIT_EXCEEDED / UTILITY_UNSPECIFIED / NOT_EVALUATED.
- `authorization_epoch_vector`: policy epoch, dependency epoch, trust/revocation epoch, decision-policy version, and any relevant tenant/domain scope epoch.
- `execution_request_state`: PREPARED / EVALUATED / HUMAN_PENDING / APPROVAL_COMMITTED / ADMISSION_COMMITTED / DISPATCH_COMMITTED / SENT / PROVIDER_ACK / SEND_UNKNOWN / COMPLETED, with explicit CANCELLED / EXPIRED / QUARANTINED / FAILED_BEFORE_HANDOFF branches.

## 3. Interlock precedence: hard deny before risk optimization

The evaluation order is a safety ordering, not a claim that the underlying computations must always run serially.

1. **Identity and scope:** exact claim, revision, target estimand, target population, action scope, tenant/domain, purpose, and payload must match.
2. **Integrity and dependency closure:** manifest and certificate digests verify; all mandatory dependencies are pinned; no unresolved mandatory dependency.
3. **Trust and freshness:** signer authority, validator provenance, revocation state, trust-root version, and freshness satisfy the use-class policy.
4. **Scientific admissibility:** identification, transport, support, measurement, intervention, graph, leakage, sensitivity, and precision conditions satisfy the requested use.
5. **Decision admissibility:** the exact policy's loss/utility, ambiguity set, risk criterion, risk bounds, subgroup constraints, and fallback are present and pass.
6. **Governance approval:** required independent reviews and one-time human approvals are valid for this exact revision, policy, scope, and action.
7. **Admission Fence:** current authorization and dependency epochs are atomically checked at request admission; only then may the action/request cross into the execution queue.

A failure at an earlier hard gate cannot be compensated by a favorable downstream utility calculation, a higher estimated confidence, a human signature, or a cache hit.

## 4. Use-class compatibility matrix

The table gives minimum eligibility, not automatic permission. The exact DecisionPolicy may impose stricter requirements.

| State / condition | U0 Audit | U1 Explain | U2 Advisory | U3 Human consequential | U4 Automated consequential |
|---|---|---|---|---|---|
| Unidentified / not assessed | Inspect as explicitly unverified evidence only | Describe uncertainty, no causal conclusion | No causal recommendation; may suggest information gathering | Block | Block |
| Non-transportable for exact scope | Preserve negative finding | Explain failure and scope | No recommendation based on transported effect | Block | Block |
| Insufficient evidence / conflicted | Preserve with conflict labels | Explain competing evidence | No action recommendation unless an independently justified non-causal rule applies | Block | Block |
| Point identified, estimated, inadequate precision | Audit | Explain imprecision | Only if approved decision analysis remains robust under uncertainty; otherwise defer | Normally block unless a domain policy explicitly accepts bounded decision risk | Block unless policy's strict risk and validation criteria independently pass |
| Partial identification | Audit full set | Explain full set | Allowed only if decision is robust across full set or explicitly conditional on a separately named restricted estimand | Same, plus independent review and bounded harm | Only if full-set robust risk limits and all U4 controls pass |
| Conditional transportability | Audit assumptions | Explain conditions | Allowed only with condition propagation and sensitivity | Conditions independently reviewed and bounded | No critical UNKNOWN; conditions machine-enforced and monitored |
| SCC CLOSED_COMPONENTS_ONLY / OPEN / UNVERIFIABLE | Inspect/quarantine | Explain certificate incompleteness, not result as validated | Block | Block | Block |
| SCC CLOSED_STRONG | Allowed | Allowed if scope matches | Necessary but not sufficient | Necessary but not sufficient | Necessary but not sufficient |
| SCC CLOSED_STAGGERED_CONDITIONAL | Allowed | Explain temporal assumptions | Only if approved conditions and sensitivity pass | Same plus independent review | Normally block; only an explicit narrow policy may allow if all conditional assumptions are enforceable and worst-case risk is bounded |
| Integrity FAIL, invalid signature, manifest mismatch | Quarantined metadata only; never trust payload | Block trusted explanation | Block | Block | Block |
| Authority/revocation UNKNOWN or stale | Historical audit with stale marker | Only clearly historical, not current-valid claim | Block | Block | Block |
| Operational RESTRICTED | Only permitted audit view | Only if restriction permits | Block unless exact purpose is expressly allowed | Block unless exact purpose is expressly allowed | Block |
| SUSPENDED / FROZEN / ARCHIVED | Read-only historical view if ACL permits | No current recommendation | Block | Block | Block |
| SUPERSEDED | Historical comparison | Label superseded | Re-evaluate only if policy explicitly permits old revision | Block as current basis absent explicit exception | Block |
| ACTIVE | Still requires all other gates | Still requires all other gates | Still requires all other gates | Still requires all other gates | Still requires all other gates |

**Important:** U0 is not a bypass for access control, cryptographic integrity, or privacy. It permits controlled inspection of historical/quarantined records, not treating an invalid artifact as trusted evidence.

## 5. Hard-stop reason codes and non-overridable transitions

The following conditions produce a terminal deny for the current evaluation tuple:

- `DENY_IDENTITY_SCOPE_MISMATCH`
- `DENY_MANIFEST_OR_DIGEST_INVALID`
- `DENY_REQUIRED_DEPENDENCY_OPEN`
- `DENY_TRUST_OR_AUTHORITY_INVALID`
- `DENY_REVOCATION_STATUS_UNKNOWN` (for use classes requiring current freshness)
- `DENY_ESTIMAND_UNDEFINED`
- `DENY_IDENTIFICATION_BLOCKED`
- `DENY_TRANSPORT_BLOCKED`
- `DENY_REQUIRED_SUPPORT_MISSING`
- `DENY_LEAKAGE_OR_VALIDATION_CONTAMINATION`
- `DENY_CRITICAL_ASSUMPTION_UNKNOWN` (where policy requires it resolved)
- `DENY_SENSITIVITY_LIMIT_EXCEEDED`
- `DENY_RISK_LIMIT_EXCEEDED`
- `DENY_REQUIRED_REVIEW_MISSING`
- `DENY_POLICY_EPOCH_STALE`
- `DENY_DEPENDENCY_EPOCH_STALE`
- `DENY_ADMISSION_FENCE_REJECTED`

A human may submit a new scoped policy exception only where the relevant policy explicitly permits a reviewable exception. Such an exception creates a new immutable approval object and must never mutate FAIL/UNKNOWN into PASS. No human exception can waive invalid integrity, wrong tenant/scope, missing estimand, or a binding legal/safety constraint.

## 6. State transition model

### 6.1 Evidence revision lifecycle

```text
CANDIDATE -> VERIFYING -> EVIDENCE_READY -> REVIEW_REQUIRED -> PUBLISHED
     |           |             |                 |
     +-----------+-------------+-----------------+--> REJECTED / QUARANTINED

PUBLISHED -> SUSPENDED / INVALIDATED / SUPERSEDED / EXPIRED_FOR_CURRENT_USE
```

This is a conceptual lifecycle overlay, not a replacement for existing scientific and operational axes. Publishing a revision does not mean every use class is approved.

### 6.2 Decision evaluation lifecycle

```text
CREATED
  -> INPUTS_PINNED
  -> EVIDENCE_GATES_EVALUATED
  -> RISK_EVALUATED
  -> [HUMAN_PENDING if required]
  -> DECISION_AUTHORIZED
  -> APPROVAL_COMMITTED (when required)
  -> ADMISSION_COMMITTED
  -> DISPATCH_COMMITTED
  -> SENT / SEND_UNKNOWN
  -> PROVIDER_ACK (when provider receipt is available)
  -> COMPLETED

Any pre-dispatch state -> CANCELLED / EXPIRED / QUARANTINED
ADMISSION_COMMITTED but not DISPATCH_COMMITTED -> CANCELLED / EXPIRED / QUARANTINED on relevant epoch change
DISPATCH_COMMITTED -> SENT / SEND_UNKNOWN / FAILED_BEFORE_HANDOFF
SENT or PROVIDER_ACK -> no remote recall is implied
```

A decision authorization is not itself an execution capability. It is an immutable record bound to exact inputs and policy. Admission is a separate, short-lived, atomically fenced event.

### 6.3 One-time human approval

A human approval must bind:
- exact ClaimIdentity and RevisionManifest digest;
- SCC digest and revocation sequence;
- DecisionPolicy digest and use class;
- target population and action scope;
- action parameters and payload digest;
- risk report digest and sensitivity envelope;
- approver identity, authority, rationale, timestamp, expiry, and one-time nonce.

Approval is invalid if any bound object changes. It is not reusable across another person, batch, target cohort, payload, or policy version unless the policy explicitly defines a separately approved batch scope. Human approval must not be treated as an indefinite bearer token.

## 7. Decision and authorization cache audit

### 7.1 Three cache classes, three different semantics

1. **Scientific artifact cache:** may reuse immutable computations only when all input digests, estimator build, graph/formula/assumption versions, and target estimand match exactly. It does not confer current validity or permission.
2. **Decision-result cache:** may reuse a pure computation only when exact evidence revision, policy digest, target population, action set, utility/loss inputs, ambiguity set, subgroup constraints, and calculation build match. It must return the original evaluation time and freshness metadata. It is not an execution authorization.
3. **Authorization/admission:** must be checked against authoritative current policy/trust/dependency epochs at admission. A cached ALLOW is never sufficient to admit a consequential action.

Cache keying cannot replace invalidation. Before using a cached result, compare all relevant epochs and scope. If any authority, revocation, dependency, policy, or freshness source is unavailable, the use class must fail closed as specified. A cache entry from an old policy may remain available for historical audit, but cannot authorize a current action.

### 7.2 Preventing policy cross-reuse

At minimum, decision-result identity includes:
`claim_id + revision_manifest_hash + SCC_digest + decision_policy_digest + use_class + target_scope_digest + action_set_digest + loss_model_digest + ambiguity_set_digest + evaluator_build_digest`.

A decision computed for U2 cannot be promoted to U3/U4. Re-evaluation is required because the higher use class has additional evidence and governance gates.

## 8. Revocation, supersession, and in-flight action semantics

Treat the following as distinct events:
- scientific dependency invalidation;
- SCC signer/key/authority revocation;
- trust-root or validator defect;
- governance policy change;
- operational suspension/freeze;
- user/tenant ACL revocation;
- decision-policy supersession;
- request cancellation.

Each event increments its authoritative monotonic epoch or sequence in its own namespace. Do not overload one global version counter.

On an event:
1. append the immutable event with exact subject/digest, reason, effective time, discovery time, scope, and prospective/retroactive semantics;
2. advance the relevant authoritative epoch;
3. block new decision evaluations or admissions using stale epochs;
4. identify affected decisions and queued requests through reverse dependencies;
5. cancel or quarantine not-yet-sent requests;
6. record SENT/SEND_UNKNOWN requests as potentially disclosed/executed; do not claim remote recall;
7. recompute or re-review affected revisions before republishing;
8. preserve historical audit views with explicit current-validity status.

### 8.1 Admission Fence binding

An admission record must bind at least:
- request ID and one-time nonce;
- subject, tenant, domain, purpose;
- claim, revision, manifest and SCC digests;
- decision-policy digest and use class;
- decision-result digest and human-approval digest (if any);
- target scope and action/payload digest;
- policy epoch, dependency epoch, trust/revocation sequence, and relevant governance epoch;
- admission timestamp, decision and reason;
- state transitions and provider idempotency key (if supported).

The admission gate must atomically compare the presented epoch vector with authoritative current epochs and the request's exact binding. If revocation linearizes first, admission fails. If admission linearizes first, the documented in-flight cancellation policy applies. A post-check outside the atomic gate is not an adequate substitute.

## 9. Cross-document inconsistencies and decisions

| Potential collision | Audit finding | Canonical resolution |
|---|---|---|
| Transport status vs identification status | Different questions | Keep orthogonal; no status coercion |
| SCC closure vs signature/trust | Closure and trust are independent | Keep closure enum and multi-axis trust evidence |
| ACTIVE vs U4 permission | ACTIVE is runtime availability only | Always re-run use-class decision gates |
| Human sign-off vs identification | Approval cannot create identification | Treat as governance evidence only |
| Decision authorization vs Admission | Approval may become stale before execution | Separate decision record from atomic admission |
| Cache hit vs current permission | A cached ALLOW can outlive revocation | No cached ALLOW may authorize consequential admission |
| Revision supersession vs historical truth | New revision does not erase old evidence | Historical audit allowed with explicit superseded marker |
| U0 audit vs corrupt evidence | Audit access is not trust | Quarantine invalid payload; permit only controlled metadata/forensic access |
| Partial transport vs restricted population | Scope narrowing can silently alter estimand | New ClaimIdentity/estimand or explicit derived-from mapping |
| Revocation vs invalidation | Different causal and governance semantics | Separate event types and epochs |

No direct contradiction was found that requires redefining ClaimIdentityV1 or the existing scientific status axes. The missing piece is a normative cross-layer composition contract; this document supplies the proposed contract.

## 10. Required future verification scenarios

These are acceptance scenarios for the eventual unified implementation; they are not tests run in this research phase.

1. Point-identified but low-precision effect cannot enter a use class whose precision gate fails.
2. UNIDENTIFIED cannot be converted to NON_TRANSPORTABLE by a generic deny mapper.
3. A partially identified interval that crosses the decision threshold returns AMBIGUOUS or DEFER, not a point-estimate recommendation.
4. CLOSED_STRONG with invalid signer authority is rejected.
5. CLOSED_STAGGERED_CONDITIONAL without approved temporal sensitivity bounds is blocked from U2+.
6. ACTIVE revision with stale revocation sequence is blocked from current use.
7. U2 decision result cannot be reused as U3/U4 authorization.
8. Human approval bound to an old policy/revision/payload is rejected after any digest changes.
9. Cache hit after policy epoch advancement cannot pass admission.
10. Cache fill racing with dependency invalidation cannot repopulate an old usable decision.
11. ACL revocation before Admission Gate prevents ADMISSION_COMMITTED; revocation before Dispatch Gate prevents DISPATCH_COMMITTED.
12. Admission before revocation follows the declared in-flight cancellation rule.
13. Revocation after SENT records non-recallable disclosure boundary.
14. Provider timeout with uncertain receipt yields SEND_UNKNOWN and avoids blind retry absent idempotency semantics.
15. Duplicate/out-of-order revocation events are idempotent and monotonic; older events cannot roll back current state.
16. Cross-tenant or cross-purpose replay of SCC, DecisionPolicy, human approval, or admission record is rejected.
17. Superseded evidence remains available only as historical evidence and cannot silently power a current action.
18. Trust/revocation service outage blocks high-consequence use while allowing appropriately marked historical audit.
19. Missing or undefined policy-engine response is not interpreted as ALLOW.
20. A policy exception cannot mutate a scientific FAIL/UNKNOWN predicate into PASS.

## 11. Implementation boundary and unresolved design choices

This audit is a proposed specification, not implementation evidence. Repository documentation currently describes a local SQLite reference runtime and does not establish distributed cache coordination, atomic cross-store transactions, external actor authorization, a production policy decision point, SCC signing/revocation services, or Admission Fence enforcement.

Before implementation, owners must still decide:
- authoritative store and transaction boundary for each epoch;
- exact scope hierarchy and epoch fan-out rules;
- freshness bounds by use class;
- whether U3/U4 require independent reviewer quorum and how quorum identities are governed;
- exact semantics for policy exceptions and emergency break-glass;
- revocation drain semantics for ADMISSION_COMMITTED-but-not-DISPATCH_COMMITTED requests;
- provider idempotency/cancellation capabilities and SEND_UNKNOWN recovery;
- retention/privacy policy for decision and admission logs;
- loss-function elicitation and subgroup fairness constraints for each domain.

Do not pick defaults silently. Where a required authority, epoch, or policy value is unavailable, the applicable high-consequence action must fail closed.

## 12. References and evidence boundary

- NIST AI Risk Management Framework 1.0: GOVERN, MAP, MEASURE, MANAGE are lifecycle-spanning and iterative risk-management functions; the framework emphasizes risk governance, measurement, monitoring, and management rather than one-time approval. https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf
- NIST AI RMF Playbook, Measure: recommends measuring human oversight, overrides, complaints, adjudication, exceptions, and accountable go/no-go decisions. https://airc.nist.gov/airmf-resources/playbook/measure/
- NIST AI RMF Playbook, Manage: recommends risk response, monitoring, appeal/override, decommissioning, incident response, and recovery. https://airc.nist.gov/airmf-resources/playbook/manage/
- Open Policy Agent documentation: separates policy decision-making from policy enforcement; decision logs can bind policy bundle revision, input, result, decision ID, and trace ID. OPA is an architectural reference, not a requirement to adopt OPA and not proof of ADGI enforcement. https://www.openpolicyagent.org/docs/management-introduction https://www.openpolicyagent.org/docs/management-decision-logs
- Open Policy Agent operational readiness: an undefined policy result is not a valid allow decision and must be handled explicitly. https://www.openpolicyagent.org/docs/operations

These references support lifecycle risk governance and auditable policy decision architecture. They do not prove causal identification, SCC validity, or correctness of this proposed interlock design.

---
Freeze: research-only audit. No source code, tests, CI, PR, merge, or deployment changes.


## Related research update — post-recovery continuous assurance

See [Post-Recovery Continuous Assurance, Drift Detection and Re-Quarantine](causal-transportability-post-recovery-continuous-assurance-drift-detection-and-requarantine-v1.md). RAC is only a scoped activation-time decision; ongoing eligibility requires AP-bound PRAP/CAO/AER, drift classification, freshness/freeze detection, fleet adoption and monitor independence. Re-quarantine must use typed authority and EFA ordering; monitoring alerts and SLOs are not enforcement proofs.


## Related research update — incident response state machine and race arbitration

See [Continuous Assurance Incident Response, Orchestration and Degraded-Mode Control Contract v1](causal-transportability-continuous-assurance-incident-response-orchestration-and-degraded-mode-control-v1.md). Extend interlock review to RCE/ICM/IAP/SPM/RDM/HCR/RAR/PDR and the incident lifecycle from detection through impact assessment, authority pending, per-partition fence, partial containment, remediation, revalidation and closure-with-residuals. Human and automated actions must serialize through the same authority ordering; approval binds exact digest/scope/policy/route; timeouts remain UNKNOWN absent authoritative lookup; stale approval and blind retry are rejected. Dashboard fields cannot drive state transitions.
