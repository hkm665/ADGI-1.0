# Cross-Verifier Semantic Consistency and Reproducible Validation Contract v1

**Status:** Research specification only; NOT IMPLEMENTED; no implementation-freeze authorization.  
**Scope:** Reproducible interpretation of long-lived evidence across verifier builds, schema/canonicalization versions, policy snapshots, runtime environments and incomplete payload availability.

## 1. Problem statement

Long-term proof preservation can retain original bytes, signatures, timestamp/witness chains, schemas and verifier identities. That still does not guarantee two future verifiers will interpret the same evidence in the same way.

Disagreement may arise from:
- parser differences, duplicate-key handling, Unicode normalization, numeric/date coercion or unknown-field treatment;
- schema evolution and lossy migrations;
- different interpretations of signed-field coverage or default values;
- policy snapshot drift or an incorrect policy effective-time interpretation;
- verifier implementation bugs, compromised builds or vulnerable dependencies;
- nondeterministic execution, floating-point behavior, locale/timezone or platform assumptions;
- missing payloads after lawful erasure, where only commitments and partial metadata remain;
- one verifier checking cryptographic bytes while another silently assumes semantic validity.

The objective is not to force every verifier to return the same PASS. It is to make the interpretation contract explicit, reproducible where possible, and disagreements visible and bounded. A verifier disagreement is evidence requiring classification, not a vote.

## 2. Normative invariants

1. **Bytes before meaning:** preserve and identify the exact byte object; semantic parsing never substitutes for byte-integrity verification.
2. **Versioned interpretation:** every result binds schema, canonicalization, parser, verifier, policy, algorithm registry and runtime profile versions.
3. **No implicit defaults:** defaults, coercions, duplicate fields, unknown fields and normalization are explicit normative rules.
4. **No silent lossy migration:** transformations that drop, synthesize or reinterpret fields produce a migration record and may require a new semantic revision.
5. **No majority-vote verification:** two implementations agreeing does not prove correctness if they share code, specification, dependencies, builders or test corpus.
6. **Independent diversity is evidenced:** verifier independence is assessed through typed dependency graphs and shared-control cut sets, not product/vendor labels.
7. **Reference implementation is not oracle:** a reference verifier is a reviewable executable interpretation, not a self-authenticating truth source.
8. **Cryptographic PASS is not semantic PASS:** signature validity, schema validity, authority, scientific meaning and current-use eligibility remain separate.
9. **Missing payload is not reconstructed by inference:** a commitment can authenticate a digest, not recover deleted content or prove its former semantics.
10. **Disagreement fails closed by use tier:** unresolved material disagreement blocks U3/U4 and may narrow or suspend lower-tier conclusions.
11. **Historical reproducibility is bounded:** a replay result is valid only for the archived input set, runtime profile, policy and declared environment.
12. **No retroactive rewrite:** verifier fixes create new validation reports and, where needed, new Claim Revisions; prior reports remain immutable.

## 3. Typed objects

### 3.1 Validation Profile Manifest (VPM)

VPM defines the complete normative interpretation profile:
- object type and schema identifier/version;
- canonicalization algorithm/version and exact signed-field coverage;
- parser behavior for duplicate keys, unknown fields, numeric ranges, Unicode, dates, timezones and encoding errors;
- required/optional fields, defaults, null/absent distinction and extension handling;
- cryptographic algorithms, parameters, certificate/revocation policy and trust-root generation;
- semantic constraints and cross-field invariants;
- policy snapshot ID, effective-time interpretation and use-tier profile;
- deterministic computation requirements, numeric precision/rounding and platform assumptions;
- validation test-vector suite digest and expected result semantics;
- verifier compatibility window and migration rules;
- predecessor VPM digest, monotonic generation and independent checkpoint/witness evidence.

VPM is a normative contract, not a prose hint. Any change to semantics increments its generation. A security-only verifier implementation fix that leaves semantics unchanged may retain VPM but must produce a new verifier build identity and validation report.

### 3.2 Validation Execution Record (VER)

VER binds:
- exact evidence object digest and immutable revision;
- VPM digest and all referenced schema/policy/algorithm versions;
- verifier source/build/container/dependency digests and provenance;
- runtime/OS/architecture/locale/timezone/numeric-library profile;
- input availability manifest (full payload, redacted, commitment-only, or missing);
- validation stages executed and stages skipped;
- raw stage outcomes, error codes, warnings and resource limits;
- deterministic seed and external inputs where relevant;
- output digest, normalized result and detailed interpretation;
- execution timestamp interval and trust/time evidence;
- operator/automation identity and execution authorization context.

VER must distinguish NOT_RUN, NOT_APPLICABLE, BLOCKED_MISSING_INPUT, FAILED and PASSED. Skipping a stage cannot be encoded as PASS.

### 3.3 Validation Result Bundle (VRB)

VRB is the portable, reviewable package containing VPM, VER, test-vector references, relevant original bytes or lawful references, cryptographic proof material, dependency closure and residual unknowns. It must state whether a third party can independently replay:
- exact byte validation;
- cryptographic validation;
- schema/canonicalization validation;
- semantic rule validation;
- scientific computation;
- authority/current-policy validation.

Each replayability dimension has its own status. A single “reproducible=true” flag is prohibited.

### 3.4 Semantic Migration Proof (SMP)

SMP binds source and target schema/VPM digests, source and target object digests, transformation implementation/build, field mapping, units/precision/defaults, dropped/added fields, semantic invariants, round-trip properties, test vectors, reviewer approvals and residual differences.

SMP classifies:
- BYTE_IDENTICAL;
- SEMANTICALLY_EQUIVALENT_WITHIN_DECLARED_DOMAIN;
- SEMANTICALLY_NARROWER;
- SEMANTICALLY_CHANGED_NEW_REVISION_REQUIRED;
- LOSSY_OR_UNPROVEN;
- OPAQUE_HISTORICAL_ONLY.

Semantic equivalence is always relative to a declared domain and invariant set; it is not an unrestricted claim that two encodings mean the same thing in all contexts.

### 3.5 Verifier Disagreement Record (VDR)

VDR records:
- exact object/revision and VPM/policy generations;
- all verifier identities/builds and dependency-independence analysis;
- stage-by-stage results and normalized semantic outputs;
- mismatch category and minimal reproducible input;
- affected Claim/Revision/use scopes and impact closure;
- adjudication rationale, independent review and any dissent;
- resolution, new validation report and supersession links.

VDR is append-only. A later resolution does not erase the original disagreement.

## 4. Validation pipeline and result vector

Validation MUST run in explicit stages:

1. **Object identity:** exact byte digest, encoding and immutable revision.
2. **Envelope integrity:** signature, MAC, Merkle inclusion/consistency and archive renewal checks.
3. **Historical trust:** signer key, role/authority at signing, trust generation, revocation and compromise interval.
4. **Time/chronology:** proof-of-existence, timestamp/witness chain, time uncertainty and ordering limitations.
5. **Syntax/schema:** parser conformance, schema version, canonicalization and field coverage.
6. **Semantic constraints:** units, ranges, invariants, identifiers, estimand, population, intervention and scope.
7. **Dependency closure:** source, mapping, code, model, validator, policy and evidence lineage.
8. **Scientific replay:** formula/analysis reproducibility and sensitivity assumptions where source data lawfully available.
9. **Current admissibility:** current authority, privacy/retention, freshness, use-tier and decision policy.

Each stage returns `PASS`, `FAIL`, `UNKNOWN`, `NOT_RUN`, `NOT_APPLICABLE_WITH_REASON` or `BLOCKED_MISSING_INPUT`, plus evidence references. A later stage cannot overwrite an earlier stage's failure. Current admissibility is a separate decision and is never inferred from historical validation.

The final vector is:

`V = (byte, envelope, historical_trust, chronology, syntax, semantics, lineage, scientific_replay, current_admissibility)`

Do not collapse V into a weighted score. Hard-stop conditions remain hard stops.

## 5. Canonicalization and parser determinism

A VPM must specify, at minimum:
- byte encoding and invalid-sequence behavior;
- Unicode normalization form and whether normalization occurs before signing or only for display;
- duplicate object/map key rejection policy;
- key ordering and whitespace rules for canonical serialization;
- numeric representation, integer overflow, decimal precision, exponent notation, NaN/infinity handling and negative zero;
- date/time format, timezone, leap-second treatment and interval uncertainty;
- absent versus null versus empty semantics;
- unknown field preservation/rejection behavior;
- binary attachment framing and digest scope;
- field-level signature coverage and extension namespace rules.

Canonicalization must be deterministic and versioned. Display normalization must not mutate signed bytes. If two parsers produce different semantic objects from the same bytes, validation enters SEMANTIC_DISAGREEMENT; do not choose whichever parser is newer.

## 6. Verifier diversity and independence

A credible multi-verifier design should combine:
- a normative, testable VPM;
- a small reference verifier with transparent implementation and narrow dependencies;
- at least one independently implemented verifier for consequential proof classes;
- independent build/provenance and artifact distribution where feasible;
- differential validation on common test vectors and adversarial corpora;
- independent review of the specification and test-vector generation;
- dependency graph analysis for shared compiler, libraries, base images, CI, identity, cloud, package registry and test corpus.

Two binaries built from the same source tree by the same builder are not independent. Two vendors using the same upstream parser/library are not fully independent. A reference verifier written by the same author from the same ambiguous prose is not an independent oracle.

Independence levels:
- `VDEP-0`: same implementation/build lineage;
- `VDEP-1`: distinct build, material shared code/dependencies;
- `VDEP-2`: independent implementation, shared critical spec/tooling or control plane;
- `VDEP-3`: independent implementation and critical build/control domains, with residual common dependencies disclosed.

These are dependency descriptions, not quality scores. No VDEP level proves correctness.

## 7. Test-vector and replay contract

A versioned validation corpus should include:
- normative valid examples and minimal invalid examples;
- boundary values and malformed encodings;
- duplicate keys, unknown fields and extension collisions;
- numeric overflow/precision/rounding and timezone cases;
- signature field-coverage mutations and algorithm downgrade attempts;
- schema migration and round-trip cases;
- stale/revoked/compromised key and uncertain timestamp cases;
- witness split-view and broken renewal chains;
- payload-redacted and payload-erased cases;
- dependency closure gaps and conflicting policy snapshots;
- malicious parser differentials and resource-exhaustion inputs.

Each vector binds input bytes, expected stage outcomes, expected normalized semantic representation, rationale, VPM digest and test corpus generation. Expected outputs must be reviewed independently; generating vectors from the implementation under test risks reproducing the same bug.

Property-based and metamorphic checks can supplement examples:
- canonicalization idempotence;
- parse/serialize stability where the schema promises it;
- signature verification fails after covered-byte mutation;
- unknown-field preservation where required;
- semantic invariants preserved by declared lossless transforms;
- scope partition conservation;
- no stage can upgrade UNKNOWN/NOT_RUN to PASS without new evidence.

A passing corpus establishes conformance to the declared test suite, not absence of all bugs.

## 8. Scientific and numerical replay

For causal transportability artifacts, replay must bind:
- estimand definition and scale;
- population and target/source environment definitions;
- causal graph/selection diagram version;
- intervention protocol and treatment versions;
- measurement mapping and missingness assumptions;
- formula AST and identification proof steps;
- data snapshot closure and source lineage;
- statistical software/library/build and numeric precision;
- random seeds, optimization tolerances, convergence diagnostics and failed runs;
- sensitivity parameters and identified-set calculations.

Floating-point differences must be handled by predeclared, scientifically justified tolerances and interval comparisons. Tolerance cannot be widened after observing disagreement merely to force a match. If two outputs differ but both lie within a preregistered tolerance, record numerical equivalence with the tolerance and its rationale; do not claim byte-identical replay.

Where the original payload has been erased, replay stage is BLOCKED_MISSING_INPUT. A retained commitment can validate identity of a known digest, but cannot prove the deleted dataset's semantics or permit a fresh analysis.

## 9. Policy and effective-time consistency

A verifier must not silently apply today's policy to a historical question or historical policy to a current action.

Every report states:
- the historical policy governing the original act;
- policy snapshot used for historical validation;
- current policy used for present admissibility;
- effective-time and ingestion-time intervals;
- whether later corrections, revocations, erasure or algorithm deprecation were applied;
- any conflict between historical and current policy.

Historical validation asks “what can be established under the policy and evidence applicable to that past event?” Current admissibility asks “may this object be used now, for this purpose, by this actor?” They are separate outputs.

## 10. Disagreement classification and resolution

Typed mismatch categories:
- `BYTE_IDENTITY_MISMATCH`;
- `CRYPTO_ENVELOPE_MISMATCH`;
- `TRUST_OR_AUTHORITY_MISMATCH`;
- `CHRONOLOGY_MISMATCH`;
- `PARSER_OR_CANONICALIZATION_MISMATCH`;
- `SCHEMA_VERSION_MISMATCH`;
- `SEMANTIC_RULE_MISMATCH`;
- `POLICY_SNAPSHOT_MISMATCH`;
- `DEPENDENCY_CLOSURE_MISMATCH`;
- `SCIENTIFIC_NUMERICAL_DIVERGENCE`;
- `INPUT_AVAILABILITY_MISMATCH`;
- `VERIFIER_BUILD_OR_COMPROMISE_SUSPECTED`;
- `UNCLASSIFIED_MATERIAL_DIVERGENCE`.

Resolution process:
1. Freeze exact inputs, builds, VPMs, policy snapshots and outputs.
2. Produce VDR and minimal reproducer without exposing unnecessary personal payload.
3. Determine whether mismatch is expected version difference, permitted numerical tolerance, implementation bug, compromised build, ambiguous spec or missing evidence.
4. Obtain independent review from a party outside the implicated shared dependency cut set.
5. If specification ambiguity exists, issue a new VPM generation and migration guidance; do not retroactively claim the old profile was unambiguous.
6. If implementation bug exists, issue new verifier build and rerun affected objects; preserve old VER/HVD and supersede by reference.
7. If evidence cannot resolve the disagreement, retain CONFLICTED/UNKNOWN and restrict use by tier.

No majority vote, latest-version preference or timestamp ordering resolves a semantic disagreement.

## 11. Status model

Object-level validation status:
- `VALIDATED_UNDER_PROFILE`;
- `VALIDATED_WITH_DECLARED_LIMITATIONS`;
- `HISTORICAL_ONLY`;
- `SEMANTIC_DISAGREEMENT`;
- `VERIFIER_DISAGREEMENT`;
- `REVALIDATION_REQUIRED`;
- `BLOCKED_MISSING_INPUT`;
- `UNVERIFIABLE`;
- `REJECTED`.

Independent availability/replay status:
- `FULL_INPUT_AVAILABLE`;
- `REDACTED_INPUT_AVAILABLE`;
- `COMMITMENT_ONLY`;
- `PAYLOAD_ERASED`;
- `DEPENDENCY_UNAVAILABLE`;
- `UNKNOWN_AVAILABILITY`.

These statuses are not mutually substitutable. For example, an object may be VALIDATED_UNDER_PROFILE and PAYLOAD_ERASED, or HISTORICAL_ONLY and FULL_INPUT_AVAILABLE. Current authorization is never encoded in these statuses.

## 12. Use-tier behavior

- **U0:** show historical verifier outputs and disagreement records with provenance and uncertainty.
- **U1:** explain which validation stages passed, failed, were skipped or lacked inputs; never call a cryptographic PASS “proof of truth”.
- **U2:** propagate semantic/numerical disagreement into recommendations and sensitivity bounds; defer where disagreement changes action.
- **U3:** unresolved material disagreement in identity, authority, semantics, lineage or scientific replay is a hard stop.
- **U4:** require independent verifier diversity for critical proof classes, current VPM/policy, reproducible validation evidence, monitoring and tested rollback/quarantine. A human approval cannot waive a hard technical or scientific stop.

## 13. Adversarial acceptance scenarios

1. Two parsers interpret duplicate keys differently; both results are preserved and object is quarantined.
2. Unicode normalization changes a signed identifier; no silent normalization before signature verification.
3. Numeric overflow in one runtime is detected by test vectors and rejected.
4. A schema migration drops an unknown extension field; SMP is LOSSY_OR_UNPROVEN.
5. A new verifier fixes a bug; new VER is appended and old report remains immutable.
6. Two verifiers share a vulnerable parser; dependency graph prevents claiming independent corroboration.
7. Two vendors share a compromised build service; VDEP assessment is downgraded and affected builds revalidated.
8. A reference verifier disagrees with production verifier; no automatic preference for reference or production.
9. A test corpus was generated by the implementation under test; corpus independence is flagged.
10. An implementation passes all vectors but violates an unstated semantic invariant; specification gap is recorded, not concealed by test pass.
11. Current policy differs from historical policy; both historical validation and current admissibility are separately reported.
12. A late revocation arrives after HVD creation; a new HVD is appended and current use reevaluated.
13. A payload is erased but digest retained; replay is BLOCKED_MISSING_INPUT, not PASS.
14. A scientific result differs within preregistered numeric tolerance; bounded equivalence is reported with rationale.
15. A tolerance is widened after observing mismatch; validation is rejected as post hoc.
16. A verifier uses local timezone instead of VPM timezone; chronology/semantic validation fails.
17. A schema parser silently accepts duplicate unknown fields; normative parser profile rejects or preserves exactly as specified.
18. A compromised verifier signs its own output; signature authenticity does not establish verifier correctness.
19. A policy registry rolls back to an older VPM; monotonic generation/checkpoint detects rollback.
20. A witness set presents split views of VPM activation; current profile status becomes UNKNOWN pending reconciliation.
21. An unavailable dependency causes a stage to be skipped; stage is NOT_RUN/BLOCKED, never PASS.
22. A semantic dispute affects only one scope partition; unrelated partitions remain independently adjudicable.
23. An archive renewal is valid but the original signer lacked authority; cryptographic and authority dimensions remain separate.
24. A new trust generation tries to reuse old approval; current PA must authorize the new action independently.
25. Verifiers agree but share a common-mode flaw; agreement is not treated as proof of correctness.

## 14. P0 owner decisions

Before implementation freeze, accountable owners must select:
- normative VPM schema and governance, semantic versioning and backward-compatibility policy;
- canonicalization/parser rules and supported runtime matrix;
- reference verifier ownership, independent verifier count and dependency-independence criteria;
- test-vector generation/review authority and public/private adversarial corpus policy;
- deterministic replay requirements and numeric tolerance policy for each scientific artifact class;
- schema migration classes and semantic-change approval;
- historical versus current policy evaluation rules;
- VDR adjudication, appeals and conflict ledger integration;
- privacy-preserving minimal reproducers and payload-erasure behavior;
- U0–U4 acceptance thresholds and revalidation cadence.

## 15. Normative relationships

- Long-Term Proof Preservation defines EPM/ATPM/ARR/HVD and archive renewal; this contract defines how future verifiers interpret and replay those objects.
- CREP defines bounded proof completeness; this contract defines verifier conformance and disagreement handling, without extending CREP's declared inventory boundary.
- Evidence Lineage/Migration defines dependency closure and quarantine; VER/VDR attach typed verifier and build dependencies to that graph.
- Cross-Generation Revocation defines late corrections/revocations/erasure; historical and current policy evaluations remain separate.
- OGM/Evidence Lifecycle retains Claim/Revision/Run/Handle identity; verifier reports create new immutable revisions where semantics change.
- Decision Risk Policy and Admission/EFA remain authoritative for action; validation reports never issue permission.

## 16. References and limitations

- W3C JSON-LD 1.1 and RDF Dataset Canonicalization (RDFC-1.0): examples of explicit semantic and dataset canonicalization contracts; applicability depends on the actual ADGI data model. https://www.w3.org/TR/rdf-canon/
- RFC 8785, JSON Canonicalization Scheme (JCS): deterministic JSON serialization constraints; it does not solve application-level semantic ambiguity or all numeric-domain issues. https://www.rfc-editor.org/rfc/rfc8785
- NIST SP 800-142, *Practical Combinatorial Testing*: useful background for systematic interaction coverage; does not establish verifier correctness. https://csrc.nist.gov/pubs/sp/800/142/final
- NIST SP 800-218, Secure Software Development Framework: supports build provenance, review and vulnerability handling as process controls, not proof of bug-free software. https://csrc.nist.gov/pubs/sp/800/218/final
- W3C PROV-O: useful model for typed provenance relations and derivation/activity/agent attribution. https://www.w3.org/TR/prov-o/

These references are design inputs only. They do not certify ADGI verifiers, prove semantic equivalence, establish legal compliance or indicate implementation completion.

---

**Freeze:** Research-only. No code, tests, CI, PR, merge or deployment.


## 17. Governance of normative validation profiles

The [Validation Specification Governance and Anti-Rollback Contract v1](causal-transportability-validation-specification-governance-and-anti-rollback-v1.md) governs proposal, review, approval, release and activation of VPM/schema/canonicalization/test-corpus changes. A verifier must pin an approved active digest and anti-rollback checkpoint; version number or witness receipt alone does not establish semantic legitimacy. Historical VER/HVD outputs remain immutable across profile changes.


## 18. Runtime execution binding

The [Verifier Runtime Conformance and Adoption Proof Contract v1](causal-transportability-verifier-runtime-conformance-and-adoption-proof-v1.md) adds RCT and VERX to bind a validation result to the exact verifier artifact, VPM, schema, canonicalization, corpus, policy, configuration and measured runtime dependencies. Runtime attestation is bounded evidence, not proof of semantic correctness or scientific validity.


## 21. Independent appraisal and no-majority disagreement resolution

The [Independent Appraisal and Verifier Disagreement Resolution Contract v1](causal-transportability-independent-appraisal-and-verifier-disagreement-resolution-v1.md) extends VDR with IAP stage-by-stage evidence, IDM shared-dependency cut sets, common-mode contamination analysis, reproducible challenge and relying-party decision rules. It preserves existing VDR identity and history; agreement is not correctness and majority vote is not a resolution protocol.
