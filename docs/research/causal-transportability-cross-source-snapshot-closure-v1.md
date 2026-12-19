# Cross-Source RevisionManifest Snapshot Consistency v1

Status: research specification only. This document defines a future contract; it does not claim implementation, runtime enforcement, or empirical validation.

## 1. Problem statement

A causal transportability revision may depend on independently versioned objects: source and target datasets, extraction jobs, event streams, graph/selection-diagram versions, concept mappings, measurement calibrations, intervention protocols, formula ASTs, assumption sets, estimators, and evaluation artifacts.

Pinning each object to an immutable version is necessary for replay, but it is not sufficient to establish that the collection is a coherent evidence state. A vector such as `{source_A=41, source_B=88, graph=7, mapping=12}` identifies components; it does not prove that:
- source A and B refer to compatible calendar periods or populations;
- a mapping/calibration was valid for the data period to which it is applied;
- an intervention protocol corresponds to the treatment actually recorded;
- a downstream source snapshot includes the upstream events on which it depends;
- the graph and formula were selected without seeing target evaluation outcomes;
- the combined factors estimate the same target estimand.

The design must therefore distinguish **component reproducibility**, **dependency closure**, **causal-time compatibility**, and **statistical/estimand compatibility**. These are separate proof obligations.

## 2. Four consistency layers

### 2.1 C0 — Component reproducibility

Every dependency resolves to an immutable, retrievable object version or a cryptographically verifiable content digest. Required fields include:
- canonical object ID and immutable version ID;
- content digest and serialization/canonicalization version;
- producer identity, producer software/container digest, and creation metadata;
- source-native snapshot/commit ID (MVCC timestamp, table snapshot ID, log offset, immutable file manifest, or equivalent);
- schema/variable-dictionary version;
- retention/availability status and retrieval locator.

C0 answers: “Can we reconstruct exactly which bytes or logical object were used?” It does not answer whether the objects belong together.

### 2.2 C1 — Dependency closure

Every node referenced by the formula/proof is present in the manifest, and every dependency edge resolves to a pinned version. No implicit `latest`, mutable branch head, unversioned schema, floating model alias, or ambient configuration is permitted.

Closure is transitive: if a prepared dataset depends on a raw snapshot, extraction query, code artifact, timezone database, and calibration table, those dependencies must either be pinned in the manifest or be covered by an immutable, content-addressed build artifact whose own provenance is pinned.

C1 answers: “Is the dependency graph complete and immutable?”

### 2.3 C2 — Causal-time and event compatibility

The pinned versions must satisfy declared temporal and causal-order constraints. Each data-bearing dependency should carry, where applicable:
- event-time interval and timezone semantics;
- ingestion/commit time separately from event time;
- source watermark and late-arrival policy;
- CDC/log partition offsets or source-native commit sequence;
- upstream dependency offsets/watermarks;
- effective-time interval for mappings, instruments, protocols, and schema definitions;
- clock uncertainty or ordering guarantees where cross-system timestamps are used.

A version vector can establish component identity and, if its semantics are known, partial-order relations. It does not automatically establish a single global cut, a common population period, or absence of temporal confounding. Wall-clock timestamps alone are not a safe substitute for causal dependencies or source-native commit positions.

C2 answers: “Are the chosen versions temporally compatible for the declared analysis?” The answer is query-specific; it is not a universal property of the vector.

### 2.4 C3 — Statistical and estimand compatibility

Even a perfectly reproducible, dependency-closed, causally ordered set can combine distributions that do not estimate the same target query. The compiler must check:
- exact target estimand identity (population, treatment contrast, outcome, scale, time zero, follow-up);
- source environment and sampling-frame semantics;
- unit of analysis, duplicate/overlap participants, clustering, weights, and dependence across sources;
- concept and measurement mappings valid for each data period;
- intervention protocol/versions and assignment-versus-receipt semantics;
- support/positivity for each formula factor and the cross-factor join variable;
- target population and calendar-time relation required by the transport formula;
- no target-outcome leakage into source fitting, graph selection, formula selection, calibration, or tuning.

C3 answers: “Do these exact components, under the declared graph and assumptions, jointly identify/estimate the same target estimand?”

No lower layer implies a higher one: C0 does not imply C1; C1 does not imply C2; C2 does not imply C3.

## 3. Snapshot semantics: what can and cannot be claimed

### 3.1 Source-native snapshots

Use each source's native consistency mechanism where available:
- MVCC transaction snapshot or database commit timestamp;
- lakehouse table snapshot ID and metadata pointer;
- immutable object/file manifest with content digests;
- CDC offsets, partition watermarks, and schema-registry version;
- immutable export plus extraction query and source cutoff metadata.

The manifest records the native semantics and isolation guarantee, not just a generic timestamp. A database's repeatable/serializable snapshot applies within the guarantees of that database/transaction. It must not be silently promoted to a cross-database snapshot.

### 3.2 Global coordinated snapshot

A true cross-store consistent snapshot requires an explicit mechanism that coordinates version visibility across all participating stores (for example, a transaction coordinator and version-aware reads, or a database with globally ordered commit timestamps and a documented cross-partition snapshot guarantee). The manifest must name the coordinator/protocol, participant set, snapshot token, and failure semantics.

Without such a mechanism, ADGI must not label a collection “globally atomic”, “one instant in time”, or “serializable across sources”. A manifest that merely records the latest version from each source is not a coordinated snapshot.

### 3.3 Causally consistent cut versus statistical joint snapshot

A distributed causal cut can prevent observing an effect without its known causal predecessor, when the system's dependency metadata and protocol support that guarantee. That is a systems consistency property.

It is not the same as a statistically valid joint population snapshot. It does not prove:
- the source cohorts represent the same calendar regime;
- no unrecorded common cause or temporal drift exists;
- source-specific sampling mechanisms are compatible;
- measurements and interventions have the same meaning;
- the combined factors satisfy a causal transport formula.

The compiler must never use “causally consistent snapshot” as shorthand for “causal inference assumptions satisfied”.

## 4. Staggered snapshots: allowed only under explicit compatibility rules

A single common wall-clock cutoff is not always necessary or scientifically desirable. Different sources may have different update schedules, latency, or collection windows. A staggered snapshot may be admitted only when all relevant temporal differences are explicit and justified.

For each formula factor, the compiler records:
1. the source-native snapshot and its event-time interval;
2. the factor's required target period or temporal scope;
3. the mapping/protocol versions effective during that interval;
4. the assumed temporal invariance or the explicit time-transport model;
5. the evidence supporting that assumption and its sensitivity range;
6. the overlap, gap, and late-arrival treatment.

Examples:
- **Potentially admissible:** Source A covers 2024 Q1–Q4 and Source B covers the same period, each pinned to immutable exports, with compatible protocol and measurement versions.
- **Conditionally admissible:** Source A covers 2022 and Source B covers 2025, but a pre-specified temporal transport model and relevant time-varying covariates are available; the result must carry that model's assumptions and sensitivity analysis.
- **Reject:** Source A's factor uses a pre-policy period while Source B's factor uses a post-policy period, the policy affects a mechanism relevant to the formula, and no adjustment/transport model accounts for the shift.
- **Reject:** A mapping calibrated after observing target outcomes is applied retrospectively to source factors without a leakage-safe, predeclared protocol.

Staggered versions are not automatically invalid; they are never automatically compatible.

## 5. Snapshot Closure Certificate (SCC)

Every candidate RevisionManifest must carry a machine-checkable Snapshot Closure Certificate. The certificate is a proof-carrying index of the exact evidence closure, not a scalar confidence score.

### 5.1 Required certificate sections

**A. Root identity**
- claim_id and ClaimIdentityV1 digest;
- revision_id and canonical manifest hash;
- root estimand contract and effect scale;
- certificate schema/version and canonicalization version.

**B. Dependency inventory**
For every node: node type, stable ID, immutable version, content digest, producer, source-native snapshot semantics, schema version, event-time scope, ingestion/commit position, retention locator, and ACL/governance reference.

**C. Dependency edges**
For every edge: parent and child version IDs, edge type (HARD / CONDITIONAL / DIAGNOSTIC), temporal/effective-time constraint, compatibility predicate ID, and validation result. The transitive closure must have no unresolved required parent.

**D. Formula-factor binding**
For each Distribution/FormulaTerm: exact source, environment, snapshot, variable concept IDs, measurement mapping, intervention protocol, conditioning set, target role, support obligation, and proof-step that authorizes the factor's use.

**E. Cross-source constraints**
- common or staggered analysis windows and the declared rationale;
- source overlap/dependence assessment;
- causal-order constraints and upstream offsets;
- mapping/protocol effective-time checks;
- population/estimand compatibility;
- leakage audit and holdout boundary;
- graph-set and formula-AST versions.

**F. Validation evidence**
Each predicate records PASS / FAIL / UNKNOWN, validator identity/version, inputs, result digest, and evaluation time. UNKNOWN is not PASS. A missing validator is not a successful check.

**G. Closure decision**
A typed result with reasons, not a confidence score:
- `CLOSED_STRONG`: C0–C3 obligations pass under a named coordinated snapshot guarantee;
- `CLOSED_STAGGERED_CONDITIONAL`: C0–C3 pass under explicit, accepted temporal/invariance assumptions;
- `CLOSED_COMPONENTS_ONLY`: C0–C1 pass, but cross-source compatibility is not established; not eligible for causal claim activation;
- `OPEN_DEPENDENCY`: required version/edge/artifact missing or mutable;
- `TEMPORALLY_INCOMPATIBLE`: declared time/order constraints fail;
- `ESTIMAND_INCOMPATIBLE`: factors do not align to the root query;
- `LEAKAGE_SUSPECTED`: target evaluation information contaminated construction;
- `UNVERIFIABLE`: source semantics or validator evidence cannot be established.

A certificate is bound to the exact manifest hash. Any change to a dependency, mapping, formula, graph, assumption, estimator, or relevant validation artifact produces a new certificate and revision hash.

## 6. Version-vector semantics and limits

Represent the source state as a typed vector, not a bare map of integers:

`V = {(source_i, native_snapshot_i, commit_position_i, event_watermark_i, schema_i)}`

The vector is only meaningful with a source registry describing the ordering semantics of each component. Numeric values from unrelated sources are not comparable. A vector clock can express partial order only where its update/propagation protocol defines that order; it cannot infer hidden dependencies or synchronize independent clocks.

The manifest should additionally record:
- `observed_at` (when ADGI read the source metadata);
- `committed_at` (source commit time, if authoritative);
- `event_time_range` (time represented by observations);
- `ingestion_watermark` and late-data policy;
- `depends_on_positions` (upstream offsets or source versions);
- `effective_interval` for mappings and protocols.

Do not collapse these into one `timestamp`. In particular, ingestion time is not event time, and commit order is not necessarily causal order between independent systems.

## 7. Formula-level closure for complementary sources

For the graph-specific meta-transportability example:

`P_T(y | do(x)) = Σ_z P_A(z | do(x)) P_B(y | do(z))`

the certificate must bind the two factors independently and then validate their join:
- Factor A: source A snapshot, intervention version for X, measurement/concept definition for Z, support of X and Z, and its graph-specific proof.
- Factor B: source B snapshot, intervention version for Z, measurement/concept definition for Z and Y, support of Z, and its graph-specific proof.
- Join: Z must denote the same causal variable, with compatible measurement/calibration and support semantics; units, time origin, population role, and category coding must align.
- Dependence: if A and B share participants, sites, controls, calibration data, or upstream pipelines, covariance/dependence must be represented in uncertainty estimation.
- Target validity: the two factors must be valid for the same target estimand and temporal regime under the specified selection diagrams.

A source ID difference does not establish independence. A shared column name does not establish a shared concept. A matching concept ID does not establish measurement invariance. A matching measurement mapping does not establish intervention equivalence.

If either factor fails, do not multiply/aggregate the estimates and report a point-identified target effect. Preserve the valid factor as a partial evidence object, and return the appropriate identification/transport status (for example UNIDENTIFIED, INSUFFICIENT_EVIDENCE, or a rigorously derived partial-identification region).

## 8. Leakage and temporal contamination

The closure audit must track whether target data or outcomes influenced:
- graph/selection-diagram choice;
- concept mapping or calibration;
- formula selection;
- hyperparameter/estimator selection;
- threshold setting;
- source inclusion/exclusion;
- stopping decisions or model selection.

Target covariates used for a predeclared standardization step are not automatically leakage; target outcomes used to tune a method and then reported as an untouched evaluation are. The certificate must identify roles (development, calibration, transport estimation, validation, final evaluation) at the dataset and record/participant level where feasible. Overlapping participants or shared site-level information must be detected or explicitly bounded.

If leakage cannot be ruled out for a claimed holdout, mark the validation as contaminated/unknown and do not use it as independent confirmation.

## 9. Invalidation and lifecycle integration

The SCC is an immutable revision dependency, integrated with the existing Evidence Dependency DAG and OGM lifecycle:
- A source snapshot expiration that makes bytes unavailable: `HARD_INVALIDATION` for replayability; scientific status may remain historically recorded but cannot be reverified.
- A new source commit: does not mutate an existing revision; it may trigger `RECOMPUTE_REQUIRED` for a new candidate revision.
- A late-arriving event inside a declared event-time window: recompute or invalidate according to the source's watermark/finality policy.
- A mapping/protocol effective interval change: `REIDENTIFICATION_REQUIRED` or `REVIEW_REQUIRED`, depending on whether the causal meaning changed.
- A changed formula/graph/assumption: new revision and proof rerun; never patch an ACTIVE revision in place.
- An SCC validator bug or compromised validator: invalidate certificates produced by the affected validator version and rebuild the impacted closure.

ACL withdrawal remains a governance/operational event, not evidence that the scientific claim is false. Conversely, a scientifically valid historical revision does not override current read-time ACL checks.

## 10. Compiler decision sequence

1. Resolve the root ClaimIdentityV1 and estimand contract.
2. Freeze graph-set, FormulaAST, assumption set, concept mappings, intervention protocols, estimator and software artifacts to immutable versions.
3. Resolve every source-native snapshot; reject floating aliases and missing retention locators.
4. Build the transitive typed dependency DAG and verify C0/C1 closure.
5. Validate source-specific event-time, watermark, CDC offset, and upstream dependency semantics.
6. Determine whether a coordinated global cut exists. If not, classify the vector as uncoordinated and evaluate the staggered-snapshot compatibility contract.
7. Validate C2 temporal constraints and C3 estimand, measurement, intervention, support, dependence, and leakage obligations.
8. Emit the SCC with per-predicate evidence and typed closure status.
9. Only a CLOSED_STRONG or CLOSED_STAGGERED_CONDITIONAL certificate may proceed to the causal formula evaluator; the latter must carry its assumptions into the result and sensitivity analysis.
10. If any required predicate is UNKNOWN, fail closed for point-identified causal activation. Do not silently downgrade UNKNOWN to PASS or replace missing evidence with model-generated assumptions.

## 11. Research conclusions

1. RevisionManifest needs more than a version vector: it needs a dependency-closed, temporally typed, formula-aware certificate.
2. A global atomic snapshot is a strong systems guarantee, not a universal prerequisite for every valid causal analysis. Staggered snapshots can be admissible only under explicit temporal compatibility/invariance assumptions and sensitivity analysis.
3. Causal consistency of distributed events and statistical compatibility of source populations are distinct. Neither substitutes for the other.
4. The certificate must prove closure of the exact formula factors, not merely list datasets used by a pipeline.
5. Unknown or unverifiable source semantics must block causal activation; a precise-looking version vector is not evidence.
6. This is a proposed design contract. No ADGI implementation or validation is claimed.

## 12. References and evidence boundary

- YDB documentation, *Multi-Version Concurrency Control (MVCC)*: describes MVCC versions and the platform's own global timestamp/transaction guarantees. Those guarantees are specific to YDB and must not be generalized to unrelated stores. https://ydb.tech/docs/en/concepts/query_execution/mvcc
- Google Cloud Spanner, *TrueTime and external consistency*: documents globally ordered timestamps and consistent reads under Spanner's own MVCC/external-consistency design. This is an example of a platform-specific coordinated guarantee, not a property of arbitrary source vectors. https://docs.cloud.google.com/spanner/docs/true-time-external-consistency
- Apache Iceberg, *Reliability* and *Table Specification*: documents per-table snapshots, atomic metadata replacement, serializable isolation and snapshot-based reads within Iceberg. It does not provide a cross-product global snapshot merely because several tables use Iceberg. https://iceberg.apache.org/docs/latest/reliability/ and https://iceberg.apache.org/spec/
- Kraft et al. (2023), *Epoxy: ACID Transactions Across Diverse Data Stores*, PVLDB 16(11), 2742–2754. Presents a specific coordinator-based protocol for cross-store MVCC snapshots and atomic commit; its guarantees depend on the protocol and participating-store assumptions, not on ordinary version pinning. https://www.vldb.org/pvldb/vol16/p2742-kraft.pdf
- Padhye, Rajappan & Tripathi (2014), *Transaction Management using Causal Snapshot Isolation in Partially Replicated Databases*, SRDS. Studies a protocol for causally consistent snapshots in partially replicated MVCC databases; this is a distributed-systems ordering property, not proof of statistical transportability. https://doi.org/10.1109/SRDS.2014.30

---
Freeze: research specification only. No code, tests, CI, PR, merge, or deployment changes are included in this work.


## 13. SCC assurance: evidence classes, attestation, and trust boundaries

A valid signature proves that a key associated with an identity signed particular bytes under a particular cryptographic scheme. It does not prove that the signer had scientific competence, that the signer was authorized for this claim/scope, that the validator was correct, or that the causal assumptions are true.

SCC assurance must therefore keep four propositions separate:

1. **Integrity:** the exact manifest, certificate, validator outputs, and referenced artifacts have not changed.
2. **Authenticity:** the attestation was produced by the identity/key claimed.
3. **Authority:** that identity was authorized, at signing time, for the relevant tenant/domain, claim scope, attestation type, and decision class.
4. **Epistemic adequacy:** the evidence and assumptions actually warrant the scientific conclusion.

Cryptography can strongly support (1) and (2), and policy can constrain (3). Neither cryptography nor role authorization alone establishes (4).

### 13.1 Three evidence classes

Every SCC predicate must be classified before a validator result is considered.

**MACHINE_VERIFIABLE**
Examples:
- content digest matches the retrieved immutable artifact;
- manifest dependency closure has no unresolved required node;
- signature verifies against a pinned trust root;
- validator binary/container digest and schema version match the declared policy;
- a dataset export carries a valid source-native snapshot identifier;
- a source offset is within a declared range and the upstream offset relation is mechanically checkable;
- formula AST parses and passes deterministic type/shape checks;
- the certificate references the exact ClaimIdentity, RevisionManifest, FormulaAST, graph, and dependency versions.

A PASS means only that the specified predicate was checked by the specified verifier over the specified inputs. It does not establish that the predicate is scientifically sufficient.

**ATTESTED_DECLARATION**
Examples:
- a domain expert asserts that two concept mappings are semantically equivalent;
- a researcher declares a selection diagram to be a plausible model;
- a study owner attests that a treatment protocol was followed as described;
- a governance authority declares a particular use to be permitted;
- a subject-matter expert accepts a temporal invariance assumption.

These require signer identity, role, scope, rationale, evidence references, effective interval, expiry/review date, and an explicit statement of what is being attested. They must never be rendered as machine-verified facts. An automated policy may check that a required authorized declaration exists, but that only verifies the declaration's presence and authorization—not its truth.

**UNVERIFIABLE_OR_OPEN**
Examples:
- absence of unrecorded confounding;
- truth of a causal graph in the real world;
- no unobserved selection mechanism;
- semantic equivalence where no calibration/validation evidence exists;
- no hidden data leakage outside observable lineage;
- validity of an expert's substantive judgment;
- absence of undisclosed source-side manipulation.

These remain explicit assumptions, limitations, or unknowns. A model-generated explanation, confidence score, or signature cannot promote them into verified predicates.

Each predicate therefore stores at least:
`evidence_class`, `predicate_id/version`, `result`, `inputs_digest`, `validator_or_attestor`, `authority_policy_version`, `rationale/evidence_refs`, `validity_interval`, and `limitations`.

### 13.2 Proof-carrying attestation envelope

The certificate payload should be canonicalized and content-addressed. The signed envelope binds:
- SCC schema and canonicalization version;
- claim_id and ClaimIdentityV1 digest;
- revision_id and RevisionManifest hash;
- exact graph-set, FormulaAST, AssumptionSet, mapping, protocol, estimator, and source snapshot digests;
- all predicate results and their input digests;
- validator identity, immutable build/container digest, configuration digest, and policy version;
- attestor identity, issuer, role, authorized scope, and attestation type;
- issuance time, validity interval, certificate sequence, and prior/superseded certificate reference;
- signature algorithm/key ID and transparency-log inclusion evidence, where used.

The design follows the useful separation found in attestation formats such as in-toto: predicate content, statement binding to subjects, authentication envelope, and bundle are distinct layers. ADGI must define its own causal-evidence predicate schema; adopting an envelope format does not import scientific semantics.

The signature must cover the canonical payload or its cryptographic digest, not a mutable URL or an unpinned storage pointer. Any change in a dependency, predicate, validator, assumption, or authorization scope requires a new certificate/revision or an explicit superseding attestation. Do not edit a signed certificate in place.

### 13.3 Trust roots and role separation

Define a versioned trust policy with distinct roles, not one universal signing key:

- **Root authority:** approves trust-root changes and role/key delegation.
- **Source attestor:** attests source-native snapshot provenance and extraction metadata; cannot approve causal identification.
- **Validator builder/operator:** identifies the validator build and execution; cannot self-approve the scientific assumptions it evaluates.
- **Scientific reviewer:** approves specified expert declarations and graph/assumption review within an explicit domain/scope.
- **Governance authority:** approves purpose, tenant/domain, sensitivity, and permitted use; cannot certify causal truth.
- **Revision publisher:** activates a revision only after all required independent gates pass; cannot rewrite upstream attestations.

High-impact transitions (trust-root rotation, scientific approval for consequential automated decisions, revocation of a root or validator family) should support threshold approval by independent roles. The policy must prohibit one principal from satisfying multiple nominally independent roles where the threat model requires separation of duties.

Trust-root metadata itself must be versioned, signed, and protected against rollback/freeze. Borrow the relevant security pattern from TUF—role delegation, threshold signatures, metadata version monotonicity, expiration, and a snapshot metadata object that binds a coherent set of metadata versions—without confusing TUF's repository consistency with causal snapshot consistency.

### 13.4 Validator trust and the limits of reproducibility

For each validator execution, retain:
- validator source/build digest and dependency lock;
- runtime/container image digest and execution environment;
- policy/configuration digest;
- input artifact digests;
- deterministic seed and external service responses, if relevant;
- output digest, structured result, and execution log reference;
- identity of the runner and its workload identity;
- whether execution is deterministic, replayable, or merely auditable.

A reproducible validator can reproduce a decision under the same inputs and environment. It does not prove that its algorithm is conceptually correct. A validator can be buggy, malicious, trained on leaked outcomes, or faithfully execute an invalid rule.

For high-impact predicates, require independent validation paths or human review, and define disagreement behavior. Two validators that share the same library, model, data, or operator are not necessarily independent. Independence must be evidenced through distinct failure domains and disclosed common dependencies, not inferred from different names.

A validator update does not silently rewrite old results. It creates a new attestation. If a defect is found in validator version V, an impact analysis identifies every certificate depending on V and marks them REVIEW_REQUIRED or INVALIDATED according to defect scope and severity.

### 13.5 Revocation is a new signed event, not deletion

The signed SCC is immutable historical evidence. Revocation and supersession are separate, append-only governance events that reference the exact certificate digest.

A revocation record must include:
- certificate digest and affected claim/revision/scope;
- monotonically increasing revocation sequence;
- event type: KEY_COMPROMISE, AUTHORITY_WITHDRAWN, VALIDATOR_COMPROMISE, VALIDATOR_DEFECT, SOURCE_PROVENANCE_RETRACTED, SCIENTIFIC_ASSUMPTION_REJECTED, or POLICY_CHANGE;
- effective time or bounded compromise interval, recorded separately from discovery time;
- issuing authority, reason, supporting evidence references, and signature;
- whether revocation is prospective, retroactive, or requires review;
- replacement trust-root/policy/validator version, if applicable.

Do not conflate:
- **key compromise:** authenticity of signatures from a key may be uncertain for a bounded or unknown interval;
- **attestor authority withdrawal:** the signer may no longer issue new approvals, while earlier valid approvals are not automatically scientifically false;
- **validator defect:** outputs from a specific validator build need impact analysis and rerun;
- **scientific retraction:** an assumption, graph, source, or measurement claim has been withdrawn;
- **policy change:** future use may be forbidden even if historical scientific evidence remains unchanged.

Revocation must not erase the original signed record. Readers evaluate the certificate together with the latest applicable revocation/status stream and policy. If current status cannot be obtained within the configured freshness bound, consequential use fails closed; historical audit may display the last known state with an explicit stale-status marker.

### 13.6 Rollback, replay, freeze, and equivocation defenses

The verifier must defend against at least these attacks:

- **Rollback:** presenting an older but once-valid SCC, trust root, validator policy, or revocation state. Persist the highest accepted monotonic sequence/version per trust scope and reject lower versions.
- **Freeze:** withholding newer revocation or trust metadata so that an old certificate appears current. Use short-lived status metadata, explicit expiry, trusted time, and freshness limits. Expiry means status is no longer current—not that the historical signature was invalid at creation.
- **Replay across scope:** copying a valid certificate to another tenant, domain, purpose, claim, target population, or revision. Bind all scope and identity fields into the signed subject and verify exact request-context equality.
- **Replay across validator policy:** reusing an old PASS after the validator, graph, formula, assumption, or policy version changed. Bind those versions and all input digests; require a new attestation.
- **Equivocation:** issuing two conflicting certificates with the same sequence or same revision identity but different payloads. Enforce unique (scope, sequence) registration in the authoritative registry and publish append-only transparency evidence; conflicting payloads quarantine the scope.
- **Clock manipulation:** relying on signer-local wall-clock time alone. Use trusted timestamp evidence where required, preserve clock source/uncertainty, and distinguish signing time, observed time, effective time, and discovery time.
- **Trust-root substitution:** accepting a new root merely because it is self-signed. Require authorization under the previously trusted root and the new root according to a threshold-rotation protocol.

Transparency logs improve detectability and auditability; they do not prove the correctness of logged statements. Monitoring is required to detect unexpected signer activity, and log inclusion/checkpoint verification must be part of the trust policy.

### 13.7 Verification decision and use gating

The verifier returns a structured multi-axis result, never a single `trusted=true`:

- `integrity_status`: VALID / INVALID / UNKNOWN;
- `authenticity_status`: VALID / INVALID / UNKNOWN;
- `authority_status`: AUTHORIZED / UNAUTHORIZED / EXPIRED / REVOKED / UNKNOWN;
- `validator_assurance`: APPROVED_BUILD / REVIEW_REQUIRED / COMPROMISED / UNKNOWN;
- `scientific_review_status`: REVIEWED_WITHIN_SCOPE / NOT_REVIEWED / REJECTED / UNKNOWN;
- `revocation_status`: CLEAR_AS_OF(sequence, time) / REVOKED / STALE / UNAVAILABLE;
- `scope_match`: EXACT / APPROVED_MAPPING / MISMATCH;
- `use_class`: HISTORICAL_AUDIT / RESEARCH_DIAGNOSTIC / EXPLANATORY / ADVISORY / AUTOMATED_DECISION.

A valid signature with an unknown scientific assumption may be usable as an explicitly labelled research artifact, but not as a verified causal fact. Automated decisions require stricter policy: exact scope match, complete SCC, current revocation status, approved validator build, required independent scientific and governance approvals, and no unresolved critical assumptions. The policy must define the false-acceptance loss and require a fail-closed response when any mandatory check is UNKNOWN.

### 13.8 Certificate lifecycle

Use an append-only lifecycle:
`DRAFT -> SEALED -> ATTESTED -> VERIFIED -> PUBLISHED`
with side events:
`REVIEW_REQUIRED`, `SUSPENDED`, `REVOKED`, `SUPERSEDED`, `EXPIRED_FOR_CURRENT_USE`.

These are not interchangeable:
- EXPIRED_FOR_CURRENT_USE means fresh authorization/status is required; it does not rewrite historical truth.
- SUPERSEDED means a later certificate/revision is preferred; it does not imply the old one was false.
- REVOKED means a named authority has withdrawn a specific attestation or trust basis.
- INVALID scientific evidence is a separate scientific lifecycle judgment and must cite the retracted dependency/assumption.

The certificate registry must enforce idempotent publication, unique sequence numbers, immutable payload hashes, and append-only status events. The latest status is a projection; the signed history remains authoritative.

### 13.9 Mandatory threat-model acceptance cases

1. A validly signed SCC contains a false expert assertion: signature passes, declaration remains ATTESTED_DECLARATION, and scientific review does not auto-pass.
2. A validator image digest differs by one byte: validator assurance fails even if the human-readable version string is unchanged.
3. A compromised source-attestor key is revoked with a bounded compromise interval: affected certificates are identified; unrelated roles remain valid.
4. An old SCC is replayed after a newer revocation sequence: rollback/freshness check rejects consequential use.
5. Revocation service is unavailable: research audit may show stale status; advisory/automated use follows explicit fail-closed policy.
6. Two different payloads claim the same scope and sequence: quarantine as equivocation; do not choose last-write-wins.
7. A valid certificate is copied across tenant or purpose: exact scope binding rejects it.
8. A new validator build changes results: old certificate remains immutable; new attestation is created and disagreement triggers review.
9. Transparency log inclusion is valid but the signer is outside its authorized role: authenticity passes, authority fails.
10. A trusted timestamp proves when a certificate was signed, but not when the underlying source data was collected: signing time and source event time remain separate.
11. A reviewer approves a graph but not the resulting automated decision: role/scope mismatch blocks publication for that use class.
12. A certificate expires while historical audit is requested: historical record remains viewable with status annotation; current operational use is blocked pending refresh.

## 14. Research conclusions and unresolved questions

1. SCC assurance is a chain of distinct claims: integrity, authenticity, authority, and epistemic adequacy. No single signature or trust score can replace them.
2. Each predicate must declare whether it is machine-verifiable, an authorized human declaration, or unverifiable/open. Automated checks may validate declaration presence and signer authority, not the underlying truth.
3. The certificate should be immutable and content-addressed; revocation, supersession, validator defects, and policy changes are append-only status events.
4. Trust roots and validator identities require role separation, scoped authorization, monotonic versioning, expiry/freshness, and a documented compromise response.
5. Transparency logs make signing activity auditable and detect equivocation/unauthorized use when monitored; they do not establish causal correctness.
6. Current revocation/status unavailability must not silently be treated as “not revoked”.
7. High-impact automated use requires stricter independent review than historical research or explanatory use.
8. This remains a proposed specification. No cryptographic signing service, trust registry, revocation service, verifier, or SCC enforcement is claimed to exist in ADGI.

### 14.1 References

- in-toto Attestation Framework v1.2: separates predicate, statement binding to subject, envelope authentication/serialization, and bundle. This is a useful attestation architecture pattern; it does not define causal-evidence validity. https://github.com/in-toto/attestation
- Sigstore Security Model: identity-bound short-lived certificates, trust roots, and transparency logs improve artifact authenticity and auditability; its own documentation also identifies residual identity-provider and monitoring risks. https://docs.sigstore.dev/about/security/
- The Update Framework (TUF) Specification v1.0.37: role delegation, threshold signatures, version monotonicity, expiry, and consistent metadata snapshots address rollback/freeze and mixed-metadata attacks in software update systems. These controls are adapted here as trust-management patterns, not as proof of causal snapshot consistency. https://theupdateframework.github.io/specification/latest/

## 17. Common dependency compromise

SCC assurance depends not only on signature validity but also on the identity plane that authorized signers, the build provenance of validators and the time sources used to adjudicate chronology. See [Common-Dependency Compromise: Identity, Build and Time Trust Contract v1](causal-transportability-common-dependency-identity-build-time-compromise-v1.md). If any shared dependency is compromised, affected SCC trust and temporal closure must be downgraded or quarantined according to the CDI scope; a valid signature or timestamp does not independently establish these properties.

## 16. Independent root compromise recovery

Trust-root rotation, emergency re-rooting, independent Recovery Authority custody, witness split-view detection and historical attestation adjudication are specified in [Independent Trust Recovery and Root Compromise Protocol v1](causal-transportability-independent-trust-recovery-root-compromise-v1.md). A valid signature chain alone cannot bootstrap recovery after its own root quorum is compromised; affected SCC trust assurance must remain UNKNOWN/quarantined until an independent recovery path is verified.

---
Freeze: this assurance extension is research specification only. No signing infrastructure, trust registry, revocation endpoint, verifier, code, tests, CI, PR, merge, or deployment is included.


## Related research update — end-to-end evidence custody and cross-system consistent cuts

The [End-to-End Evidence Custody, Receipts, Cross-System Consistency and Audit](causal-transportability-end-to-end-evidence-custody-receipts-cross-system-consistency-and-audit-v1.md) specification adds ETM/ESR/EHR/CSRR/ECCP and C4 to bind cross-system custody, per-authority sequence domains, causal predecessor closure, in-flight transfers and exact query/range proofs. A global digest or timestamp-sorted log concatenation is not a consistent cut; local snapshot consistency does not imply cross-system closure.