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
