# Causal Transportability Unified State, Transaction, and Recovery Contract v1

Status: research-only normative consolidation. This document resolves terminology and ordering conflicts across the current causal transportability research specifications. It does not claim that the proposed distributed authorities, epoch vector, admission/dispatch gates, or recovery protocol are implemented.

## 1. Purpose and normative precedence

The research set now contains separate specifications for scientific evaluation, SCC closure/trust, decision risk, OGM persistence, authorization epochs, and request dispatch. Their state names must not be interpreted as one combined state machine.

This document establishes the following precedence:

1. This document is the normative cross-document contract for state dimensions, request lifecycle, transaction ordering, retries, and recovery.
2. The Epoch/Revocation/Admission Ordering v1 document is normative for epoch authorities, scope inheritance, revocation ordering, batch semantics, expiry, and break-glass.
3. The State Interlock Audit v1 document remains normative for EvaluationStateV1 dimensions, use-class compatibility, and hard-gate order, except where its legacy request-state aliases are explicitly superseded here.
4. The OGM Runtime Compatibility Audit v1 remains normative for Claim/Revision/Run/Handle identity, local transaction boundaries, outbox/inbox, and cache behavior, except where its legacy admission-to-send sequence is explicitly superseded here.
5. The Decision-Risk Policy v1 remains normative for DecisionPolicyV1, loss/ambiguity semantics, U0–U4 use classes, and non-waivable hard stops.
6. Earlier framework, identification, target-data, SCC and evidence-lifecycle specifications remain applicable to their respective scientific and evidence domains. Nothing here upgrades a scientific assumption into a verified fact.

If a lower-level document uses a legacy term inconsistent with this contract, interpret it using the mapping in Section 10. Before implementation, the source documents should be edited to point to this precedence rather than independently redefining the request lifecycle.

## 2. Four distinct object families

Do not collapse these into one status column.

### 2.1 Scientific evidence object

The scientific object is a Claim plus immutable Revision and its dependency closure. It answers what target estimand is being evaluated, against which evidence and assumptions. Its identity is ClaimIdentityV1 + RevisionManifest hash. It is not a request and cannot itself authorize a use.

### 2.2 Evaluation snapshot

EvaluationStateV1 is an immutable, version-pinned evaluation result over a specific claim/revision and scope. It contains orthogonal axes:

- scientific: identification, estimation, precision, transport;
- closure: SCC closure status;
- trust assurance: integrity, authenticity, authority, validator assurance, scientific review, revocation freshness, scope match, use-class authorization;
- operational: evidence availability and suspension/supersession state;
- use/decision: U0–U4, exact DecisionPolicy result and risk outcome;
- authorization snapshot: EpochVectorV1 and its consistency/authority proof.

EvaluationStateV1 is a structured record, not a lifecycle enum. A new dependency, policy, trust, target scope, or use class creates a new evaluation snapshot or invalidates the old one; it does not mutate historical evaluation results in place.

### 2.3 Decision record

A decision record binds one evaluation snapshot to a specific action set, loss model, ambiguity set, target population, policy version, risk result, and any human approval. A decision is not an admission permit. A cached decision result cannot authorize dispatch. Approval rejection is a terminal `APPROVAL_REJECTED` request outcome, not a return to evaluation.

### 2.4 Execution request

An execution request is a one-time attempt to perform a precisely bound action. It has its own lifecycle in Section 5. It references—but does not replace—the scientific revision, evaluation snapshot, decision record, approval, and epoch vector.

## 3. EvaluationStateV1 and EpochVectorV1 binding

A consequential evaluation must bind the following tuple:

```text
EvaluationEnvelopeV1 = {
  claim_id,
  revision_id,
  revision_manifest_hash,
  target_scope_hash,
  graph_formula_assumption_mapping_protocol_digests,
  SCC_digest,
  decision_policy_id,
  decision_policy_version,
  use_class,
  evaluation_result_digest,
  EpochVectorV1,
  epoch_vector_digest,
  epoch_consistency_proof_id,
  evaluator_build_digest,
  created_at,
  expires_at
}
```

All fields are immutable for that evaluation envelope. A new value in any field that affects scientific validity, authorization, purpose, decision semantics, or execution route requires a new evaluation/decision binding.

### 3.1 Epoch vector is not automatically a consistent snapshot

Seven authorities may advance independently. A vector sampled by reading them one after another can contain a combination that never coexisted. Merely hashing the vector does not fix that problem.

For consequential admission, one of these consistency contracts is required:

**A. Single coordinator transaction:** all required authority versions are read/validated under a documented serializable transaction or equivalent consistent snapshot. This is preferred when the stores share one transaction domain.

**B. Coordinator-issued Admission Snapshot Certificate (ASC):** a trusted coordinator obtains version-bound responses from every authority, verifies causal dependencies and scope closure, then signs an immutable certificate binding:
- exact authority identities and epoch entries;
- each authority's signed/read-consistency token or checkpoint;
- required causal ordering constraints between epochs;
- coordinator sequence and snapshot digest;
- issue/expiry bounds and policy/use scope.

The coordinator must not invent a global order between independent authorities. If no common consistent cut or verifiable causal dependency proof can be established, the combination is UNKNOWN and consequential admission is denied.

**C. Authority-local admission:** permitted only when all required decisions and data dependencies are genuinely controlled by one authority/transaction domain. Do not label a collection of local checks as globally atomic.

Vector clocks alone can describe causal relationships but do not create a total order or prove that independent versions were simultaneously visible. A coordinator-issued certificate proves only the declared snapshot/consistency protocol, not scientific adequacy.

## 4. Authoritative state ownership and transaction matrix

The table defines the normative writer and linearization point. Implementations may choose different technologies, but must preserve these semantics.

| Object / transition | Unique authoritative writer | Linearization point | Atomic writes required | Retry rule |
|---|---|---|---|---|
| Claim creation | Claim Registry | unique-key transaction commit | claim identity + idempotency record | same key/payload returns same claim; key/payload mismatch conflicts |
| Revision candidate registration | Revision Registry | unique (claim, manifest hash) commit | immutable revision + manifest + outbox | same manifest idempotent; altered manifest creates a new revision |
| Evidence evaluation result | Evaluation Registry | immutable evaluation record commit | envelope + evaluator digest + dependency references | same exact input digest may return existing result; changed input creates new evaluation |
| SCC sealing/attestation | SCC/Trust service | signed envelope and sequence commit | exact certificate digest + signer/role/scope + trust sequence | same digest/idempotent; conflicting payload at same sequence quarantines |
| SCC verification | Approved verifier service | immutable verification result commit | verifier build/input/output digests + result axes | deterministic rerun may create linked verification; never mutate prior result |
| Decision record | Decision Registry | immutable decision commit | evaluation digest + policy + loss/ambiguity + action + result | exact replay returns same record; changed action/policy creates new decision |
| Human approval | Approval Authority | one-time approval nonce consumption commit | approver identity/quorum + exact binding + expiry + nonce | nonce replay denied; changed binding requires new approval |
| Epoch mutation | Owning epoch authority | authority transaction commit | policy/dependency/trust/etc. mutation + monotonic epoch + outbox | idempotency key returns same mutation; never decrement/reuse |
| Epoch snapshot certificate | Snapshot Coordinator | certificate issuance commit | full vector + consistency proof + expiry + sequence | exact request may return same certificate if still valid; no silent refresh |
| Admission | Admission Authority | atomic compare-and-transition commit | current epoch comparison + nonce consumption + request state | same request ID/nonce returns existing state; no second admission |
| Dispatch | Dispatch Authority / controlled egress | atomic dispatch fence commit immediately before egress handoff | epoch recheck + dispatch nonce + payload/route digest + irreversible-boundary record | same dispatch ID must not create a second handoff unless provider idempotency is verified |
| Provider receipt | Provider, observed by egress adapter | provider acknowledgement or authoritative response | receipt metadata stored locally after observation | timeout is SEND_UNKNOWN, not safe-to-retry |
| Event projection | Each consumer's own store | inbox + projection local transaction commit | event ID/sequence + projection update | at-least-once delivery; dedupe and sequence validation |
| Cache materialization | Cache is never authority | no security linearization point | payload + exact input digest + epoch metadata | stale fill discarded; cache hit still requires current authorization |

There is no global transaction across unrelated authorities, object stores, message brokers, caches, and external providers unless an explicit distributed transaction protocol is actually implemented and its failure semantics are proven. The default design is immutable records, per-authority transactions, consistent-snapshot proof, outbox/inbox, and fail-closed gates.

## 5. Normative execution request state machine

### 5.1 States and legal transitions

```text
PREPARED
  -> EVALUATED
  -> HUMAN_PENDING (only if approval is required)
  -> APPROVAL_COMMITTED
  -> ADMISSION_COMMITTED
  -> DISPATCH_COMMITTED
  -> SENT
  -> COMPLETED

PREPARED / EVALUATED / HUMAN_PENDING / APPROVAL_COMMITTED
  -> CANCELLED | EXPIRED | QUARANTINED

ADMISSION_COMMITTED
  -> CANCELLED | EXPIRED | QUARANTINED
     (only before dispatch commit)

DISPATCH_COMMITTED
  -> SENT | SEND_UNKNOWN | FAILED_BEFORE_HANDOFF

SENT
  -> COMPLETED | FAILED | SEND_UNKNOWN
```

Forbidden transitions:
- no transition from APPROVAL_REJECTED, CANCELLED, EXPIRED, or QUARANTINED back to an executable state;
- no direct transition from ADMISSION_COMMITTED to SENT;
- no worker dispatch based solely on queue visibility or cached ALLOW;
- no automatic retry from SEND_UNKNOWN without verified provider idempotency or receipt reconciliation;
- no transition that erases the fact that DISPATCH_COMMITTED occurred.

### 5.2 Transition contract

| From → To | Unique writer | Required preconditions | Linearization point | Retry / recovery | Irreversible boundary |
|---|---|---|---|---|---|
| none → PREPARED | Request Registry | unique request ID; exact subject/scope/purpose/action/payload digest; nonce | request row commit | idempotent create by request ID + payload digest | none |
| PREPARED → EVALUATED | Evaluation/Policy Orchestrator | complete EvaluationEnvelope; current required authorities; no hard stop | immutable evaluation binding commit | exact-input replay reuses result; changed input creates new request/evaluation | none |
| EVALUATED → HUMAN_PENDING | Request Registry | approval required; exact approval challenge generated | challenge record commit | challenge ID idempotent; expired challenge replaced, not extended | none |
| HUMAN_PENDING → APPROVAL_REJECTED | Approval Authority | authorized rejection bound to exact approval challenge | rejection record commit | idempotent by challenge ID; cannot be converted to approval | terminal for this request |
| HUMAN_PENDING → APPROVAL_COMMITTED | Approval Authority + Request Registry | valid quorum approval or explicit rejection; approval binds exact payload/revision/policy/target/action/epochs/expiry/nonce | approval consumption + request transition transaction, if same authority; otherwise signed approval receipt then request CAS | approval nonce one-use; timeout remains pending/expired, never implicit approve | approval is consumed once |
| APPROVAL_COMMITTED (or EVALUATED when approval is not required) → ADMISSION_COMMITTED | Admission Authority | all hard gates pass; current ASC/vector; valid decision; approval if needed; request nonce unused; not expired | serializable transaction/CAS comparing epochs and consuming nonce while committing state | same request/nonce returns existing admission; epoch mismatch requires fresh evaluation and new request/nonce | request enters admitted queue but is not yet allowed to send |
| ADMISSION_COMMITTED → CANCELLED/EXPIRED/QUARANTINED | Request/Admission Authority | cancellation, expiry, relevant epoch mismatch, authority/trust failure or policy suspension before dispatch | authoritative state CAS | idempotent terminal transition; preserve reason and event sequence | terminal for this request |
| ADMISSION_COMMITTED → DISPATCH_COMMITTED | Dispatch Authority / controlled egress | immediately re-check all current relevant epochs, expiry, cancellation, execution epoch/kill switch, payload digest, provider route and dispatch nonce | atomic dispatch fence commit directly before controlled network handoff | same dispatch ID is deduped; ambiguous crash is SEND_UNKNOWN unless no handoff is provably possible | **irreversible egress boundary** |
| DISPATCH_COMMITTED → SENT | Egress adapter | handoff completed and evidence of send exists | durable send observation commit | reconcile by provider request ID; do not duplicate send | external bytes may have left |
| DISPATCH_COMMITTED → SEND_UNKNOWN | Egress adapter/reconciler | timeout/crash leaves provider receipt or handoff uncertain | durable uncertainty record commit | query provider receipt; retry only with verified idempotency semantics | possible disclosure |
| DISPATCH_COMMITTED → FAILED_BEFORE_HANDOFF | Egress adapter | provable failure before any bytes/handoff | durable failure record commit | a new dispatch attempt requires explicit policy and new dispatch nonce | no external handoff proven |
| SENT → COMPLETED/FAILED | Response/Execution Registry | provider response or terminal result validated | result record commit | idempotent by provider request ID | disclosure already occurred |
| SENT → SEND_UNKNOWN | Reconciler | receipt/status cannot be established | uncertainty record commit | reconcile; no blind retry | disclosure may have occurred |

### 5.3 Concurrency ordering

Admission Gate and revocation must contend on an authoritative serialization mechanism. Dispatch Gate and revocation must do the same for the relevant scope/epoch set.

- If revocation commits first, a later admission/dispatch comparison fails.
- If admission commits first but revocation commits before dispatch, dispatch fails.
- If dispatch commit linearizes first, egress may proceed; later revocation cannot imply remote recall.
- The system must define whether the dispatch fence and actual network handoff are performed by one tightly controlled component. If a separate worker can pause indefinitely between fence and send, the claimed ordering is weakened. The dispatch permit must be one-shot, extremely short-lived, bound to a single egress process/attempt, and revalidated by that process at handoff.
- If strict ordering between dispatch and revocation is required, both must share the same serialization authority. A local check followed by an uncoordinated network call is not a fence.

## 6. Scientific and governance state transitions remain separate

The following transitions are not request transitions:

| State family | Example transitions | Authority | Effect on request lifecycle |
|---|---|---|---|
| Revision lifecycle | CANDIDATE → VERIFYING → IDENTIFIED/ESTIMATED/CONDITIONALLY_VALID; or UNIDENTIFIED/CONFLICTED/INVALIDATED | Evidence/Revision Registry with scientific validators/review | relevant dependency epoch advances; old not-yet-dispatched requests fail current check |
| SCC lifecycle | DRAFT → SEALED → ATTESTED → VERIFIED → PUBLISHED; side states SUSPENDED/REVOKED/SUPERSEDED/EXPIRED_FOR_CURRENT_USE | SCC/Trust Registry with authorized attestors/verifiers | trust/revocation epoch changes; no request state is silently rewritten |
| Operational availability | ACTIVE / RESTRICTED / SUSPENDED / SUPERSEDED / ARCHIVED / FROZEN | Evidence/Memory Governance authority | may block new evaluation/admission; historical audit remains distinct |
| Decision lifecycle | candidate → evaluated → approved/rejected/deferred/abstained/superseded | Decision Registry / Approval Authority | decision result binds exact evaluation; it does not itself admit or dispatch |
| Authorization lifecycle | grant/restrict/revoke/purpose change | owning policy authority | advances relevant epoch; gate decides affected requests |
| Request lifecycle | Section 5 | Request/Admission/Dispatch authorities | one specific execution attempt |

A scientific invalidation does not equal ACL revocation. A key revocation does not automatically mean the scientific assumption is false. A policy supersession does not rewrite a historical decision. Each event updates its own axis and relevant epoch; the gate recomputes compatibility.

## 7. Event, retry, and compensation contract

### 7.1 Event envelope

Every authoritative state event includes:
- event ID and schema version;
- authority ID and authority generation;
- aggregate ID and aggregate sequence;
- previous/new epoch or state version;
- event type and scope;
- causation/correlation IDs;
- exact object/revision/payload digests;
- effective and recorded time with clock-source metadata;
- actor/service identity and authorization basis;
- canonical event payload digest and signature where required.

### 7.2 Outbox and inbox

- Business state, epoch increment, and outbox row commit in one authority-local transaction.
- Relay is at-least-once; exactly-once delivery is not assumed.
- Consumer writes inbox dedupe marker and local projection update in one consumer-local transaction.
- Consumers apply only valid monotonic aggregate sequences.
- Duplicate event ID with same digest is a no-op; same ID with different digest is a security incident.
- Sequence gap means stale/quarantined aggregate; fetch an authoritative checkpoint or replay missing events.
- A consumer cannot claim current state merely because its queue is empty.

### 7.3 Retry classes

| Failure class | Permitted action | Prohibited action |
|---|---|---|
| Definite pre-commit failure | retry with same idempotency key | create a new logical claim/revision/request accidentally |
| Commit outcome unknown | query authoritative record by idempotency/request ID | blindly repeat a non-idempotent mutation |
| Duplicate event | dedupe | repeat side effect |
| Event gap/out-of-order | quarantine and reconcile | guess missing state or apply later event as if complete |
| Epoch mismatch | re-evaluate and create fresh bound request | refresh only the vector while keeping stale evaluation/approval |
| Approval expired/replayed | request new approval | extend or replay consumed nonce |
| Admission timeout with unknown commit | query Admission Authority | submit a second request nonce until status is known |
| Dispatch timeout/unknown handoff | provider receipt reconciliation; retry only with verified provider idempotency | blind resend |
| Cache fill races with epoch change | discard fill and retry read | expose stale payload as current |
| Authority unavailable | fail closed for consequential use; historical read only under explicit stale policy | default allow |

### 7.4 Compensation is not rollback

After an immutable revision, signed attestation, approval consumption, dispatch commit, or external disclosure, do not erase history to simulate rollback. Use a new compensating event:
- revision supersession/invalidation;
- attestation revocation;
- approval cancellation before dispatch;
- request cancellation before dispatch;
- incident/disclosure record after dispatch;
- provider cancellation confirmation only if independently verifiable.

A compensation cannot undo bytes already received by an external provider.

## 8. Required invariant set

1. Claim identity never changes when evidence snapshots change; a new evidence version is a new revision.
2. Every consequential evaluation binds an immutable revision, SCC, DecisionPolicy and consistent epoch snapshot.
3. EvaluationStateV1 is not a single lifecycle enum.
4. No cached ALLOW is an authorization credential.
5. Every required epoch has one authoritative writer and a defined scope.
6. Missing epoch, missing authority, UNKNOWN consistency, stale trust or sequence gap cannot become ALLOW.
7. Revocation is effective for new admissions only after the authoritative epoch transaction commits.
8. Admission does not authorize dispatch indefinitely.
9. Every external dispatch requires a one-time Dispatch Gate check and nonce.
10. A revocation before Dispatch Gate prevents dispatch; after dispatch commit it cannot promise remote recall.
11. SEND_UNKNOWN is not equivalent to FAILED_BEFORE_HANDOFF and cannot be blindly retried.
12. Outbox/inbox are at-least-once/idempotent mechanisms, not global transactions.
13. Batch atomicity is claimed only when the authority truly commits all item checks/nonces atomically.
14. Break-glass cannot override scientific, integrity, tenant-isolation, legal, privacy or kill-switch hard stops.
15. Historical records remain immutable; supersession/revocation is appended, not destructive rewrite.

## 9. Future acceptance plan (not executed in this research phase)

The unified implementation must eventually prove, under concurrency and crash injection:

- every row in the state/transaction matrix has one writer and a measurable linearization point;
- two concurrent revocations and admissions cannot produce stale admission;
- revocation between admission and dispatch prevents dispatch;
- dispatch-first ordering records the irreversible boundary accurately;
- vector entries sampled from independently advancing authorities cannot pass without ASC/consistent transaction proof;
- authority restart cannot roll back generation or sequence;
- outbox commit/relay/consumer crash windows preserve no-loss + idempotent effects;
- duplicate and conflicting event payloads are distinguished;
- approval and dispatch nonces are one-use under concurrency;
- SEND_UNKNOWN recovery cannot duplicate provider side effects;
- batch partial revocation preserves item-level results;
- cache fill cannot publish a stale epoch payload;
- scientific invalidation, trust revocation, ACL revocation and policy supersession affect only their intended axes and dependent requests.

No tests were run for this document. The above is an acceptance plan, not a pass claim.

## 10. Legacy terminology and document conflict register

The following old statements are superseded for request execution semantics:

| Source document / location | Legacy wording or contract | Problem | Normative replacement |
|---|---|---|---|
| `causal-transportability-state-interlock-audit-v1.md`, §2 / lines around 69 | `PREPARED / POLICY_EVALUATED / HUMAN_PENDING / ADMITTED / SENT ...` | `ADMITTED` conflates queue admission and dispatch authorization | Use Section 5 lifecycle; retain `POLICY_EVALUATED` only as an alias of `EVALUATED` if no distinct immutable state is stored |
| same document, §5 / lines around 156–163 | `ADMISSION_PREPARED → ADMITTED → SENT` | no independent dispatch fence; stale queued worker may send | `PREPARED → EVALUATED → [HUMAN_PENDING] → ADMISSION_COMMITTED → DISPATCH_COMMITTED → SENT/SEND_UNKNOWN` |
| same document, gate ordering §3 | final gate is Admission Fence | does not explicitly require a second atomic fence immediately before external egress | Admission Fence permits queue admission only; Dispatch Fence controls egress |
| `causal-transportability-ogm-runtime-compatibility-audit-v1.md`, §13 / lines around 352–370 | Admission Gate changes request to `ADMITTED`; worker later sends after ordinary status check | status check does not serialize with revoke at egress | replace with Section 5.2 and 5.3; no worker sends without Dispatch Gate |
| same document, §13.1–13.2 | one `policy_epoch` | incomplete for purpose, dependency, trust, decision policy and execution scope | use typed EpochVectorV1 and authority-specific scope |
| same document, §10–12 | local transaction and outbox/inbox contracts | still valid but do not prove cross-authority consistent epoch snapshot | retain; add ASC or same-authority consistent transaction for consequential evaluation |
| `causal-transportability-epoch-revocation-admission-ordering-v1.md`, §5 | split Admission/Dispatch | valid, but needs explicit state writer/retry table and binding to immutable EvaluationEnvelope | use Sections 3–5 here |
| `causal-transportability-decision-risk-policy-v1.md`, U0–U4 and hard stops | decision use classes and non-waivable stops | valid; no change to scientific/decision semantics | retain; execution permission still requires current Admission and Dispatch fences |

### 10.1 Terminology aliases

- `POLICY_EVALUATED` → `EVALUATED` (legacy alias only; do not create two states with identical semantics).
- `ADMITTED` → ambiguous legacy term; must be replaced by either `ADMISSION_COMMITTED` or `DISPATCH_COMMITTED` based on the actual event. Never use bare `ADMITTED` in new schemas.
- `ADMISSION_PREPARED` → `PREPARED` unless a separately persisted, semantically distinct preparation phase is specified.
- `SENT` means evidence of external handoff; `DISPATCH_COMMITTED` means the irreversible local egress fence has been crossed; `SEND_UNKNOWN` means receipt/handoff cannot be established.
- `ACTIVE` is an operational availability label, not a scientific validity, current authorization, or dispatch permission.

## 11. Unresolved decisions that require named owners

Do not invent implementation defaults. Assign owners and resolve before implementation:
- authority topology and whether a shared serializable transaction or coordinator-issued ASC is feasible;
- coordinator trust model, signing keys, causal proof validation and checkpoint recovery;
- exact scope-tree semantics and policy conflict rules for each business domain;
- clock source and uncertainty bounds by use class;
- dispatch fence placement and proof that no uncontrolled pause exists between fence and egress;
- provider idempotency, receipt query, cancellation and retention guarantees;
- break-glass emergency classes, quorum and after-action review;
- maximum batch size and ALL_OR_NOTHING transaction limits;
- audit record privacy, retention and deletion obligations;
- behavior during compromise of an epoch authority or snapshot coordinator.

The recommended ownership split, default partition topology, deny-overrides scope algebra, staged multi-authority revocation, provider contract minimum and future acceptance criteria are specified in `causal-transportability-p0-authority-scope-revocation-contract-v1.md`. The source-event impact classes, PREPARE → EFA FENCE COMMIT → SOURCE ACTIVATE protocol, mandatory pending-directive read barrier and typed supersession/invalidation/revocation semantics are specified in `causal-transportability-typed-authority-event-enforcement-v1.md`. A source authority must not activate a blocking mutation before its EFA barrier is committed; relevant reads during preparation return UNKNOWN if they cannot prove whether a pending directive applies. These are research defaults for owner review, not approved implementation decisions. The readiness gate remains NOT READY until named owners accept the relevant trade-offs and implementation proves the read barriers.

## 12. Research basis and limitations

This consolidation draws on the already documented research references:
- Zanzibar-style causal consistency for authorization freshness;
- OpenFGA consistency modes as an example of cache-vs-authoritative-read tradeoffs;
- Spanner external consistency as an example of a strong transaction-order guarantee;
- TUF monotonic metadata versions, role-scoped authority and expiry for rollback/freeze resistance;
- Transactional Outbox and idempotent consumer patterns for local atomic event recording and at-least-once delivery.

These references do not establish that the same guarantees exist in the current ADGI runtime. They do not prove causal identification, SCC epistemic adequacy, or production readiness.

---
## 16. Enforcement completeness and recovery dependency

The unified request lifecycle must also obey [Enforcement Directive Completeness, Recovery and Blast-Radius Contract v1](causal-transportability-enforcement-completeness-recovery-blast-radius-v1.md): signed impact lists are not completeness proofs; source and EFA sequence namespaces remain distinct; partial partition coverage is never global success; barriers are deny-monotonic and can be resolved only by a scoped, signed resolution directive; stale freshness and unresolved gaps block consequential use. This remains a research proposal, not an implemented runtime guarantee.

Freeze: research-only normative consolidation. No code, tests, CI, PR, merge, or deployment changes.
