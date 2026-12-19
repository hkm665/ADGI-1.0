# Verifier Appraisal Supply-Chain Poisoning and Reference-Value Revalidation Contract v1

**Status:** Research specification only; NOT IMPLEMENTED; no implementation-freeze authorization.  
**Scope:** Supply-chain integrity and semantic trust for verifier appraisal inputs, reference values, appraisal policies, vulnerability intelligence, build materials, and historical impact analysis.  
**Normative relationship:** This document specializes, and does not replace, the Independent Appraisal, Remote Attestation Trust-Chain, Validation Specification Governance, Verifier Runtime Conformance, Trust Recovery, Conflict Verifiability, and Implementation Readiness contracts.

## 1. Executive conclusion

A verifier can be cryptographically correct and still produce a dangerously wrong appraisal because one of its upstream inputs is poisoned. Two independently implemented verifiers can agree because both consume the same malicious reference-value release, compromised firmware advisory feed, incorrect platform applicability mapping, poisoned test oracle, or compromised build input.

Therefore:

1. **Signature validity proves origin under a key, not semantic correctness of the signed content.**
2. **Reproducible build proves correspondence to declared inputs, not that those inputs are benign or authoritative.**
3. **Independent verifier execution is not independent appraisal if critical upstream inputs share a failure domain.**
4. **A “known-good” reference value is a scoped, time-bounded baseline, not a proof of absence of vulnerabilities.**
5. **A corrected current reference value does not retroactively rewrite prior appraisal records.**
6. **No single supplier, registry, advisory feed, build pipeline, or majority vote may silently establish truth for all relying parties.**

The new control objective is *independent reconstruction and bounded validation of appraisal inputs*, followed by typed impact propagation and historical re-appraisal.

## 2. Threat model and protected assets

### 2.1 Assets

- Reference Value (RV) objects and platform applicability mappings.
- Appraisal Policy (AP/APE), policy bundles, deny/allow rules, exception lists and freshness requirements.
- Firmware, bootloader, microcode, TEE TCB, OS, hypervisor, container, runtime and workload measurement baselines.
- Vulnerability/advisory feeds, revocation data, vendor bulletins and end-of-life status.
- Source trees, build recipes, compiler/toolchain, dependencies, builder identities, build attestations and release artifacts.
- Test corpus, expected outcomes, parser/canonicalization libraries and policy conformance suites.
- Verifier deployment and loaded configuration; IAP, VERX, RCT, MCM, IDM and historical appraisal records.
- Trust roots, signing keys, transparency logs, checkpoints and recovery anchors.

### 2.2 Adversary capabilities

Assume an adversary may compromise one or more of: upstream vendor account; firmware or package publisher; source repository; CI runner; builder; compiler or dependency registry; artifact mirror; RVP; advisory feed; policy publisher; test-corpus maintainer; verifier operator; signing key; identity provider; cloud control plane; time source; transparency witness; or an insider with legitimate access.

The adversary may:
- publish a correctly signed but malicious or mistaken reference value;
- target a valid reference value to the wrong product, stepping, configuration or time interval;
- omit a known-bad measurement or vulnerability;
- backdate, delay, replay, fork or selectively distribute metadata;
- create a malicious build whose provenance is internally consistent;
- poison test expectations so independent implementations agree on the same wrong answer;
- exploit emergency update channels to weaken appraisal policy;
- compromise only a subset of recipients, leaving split-view evidence;
- exploit stale caches or disconnected verifiers;
- present a valid historical signature after its signer or source was later compromised.

The model does not assume every supplier is malicious simultaneously. Where all independent roots and out-of-band recovery anchors are compromised, the system must remain quarantined and require external bootstrap; it cannot cryptographically self-certify its way out.

## 3. Typed supply-chain object model

Do not collapse these objects into a generic “trusted metadata” blob.

| Object | Meaning | Required binding |
|---|---|---|
| Source Reference Record (SRR) | Raw vendor/platform/source statement | source identity, original bytes, digest, publication channel, claimed scope/time |
| Reference Value Candidate (RVC) | Proposed measurement baseline | platform model, stepping, firmware/TCB, configuration, measurement algorithm, validity interval |
| Reference Value Release (RVR) | Approved, immutable RV set | RVC digest, provenance graph, independent checks, approval and release generation |
| Appraisal Policy Release (APR) | Normative decision rules | exact policy bytes, semantic diff, policy generation, scope, effective time, approval |
| Supply-Chain Evidence Bundle (SEB) | Evidence for source/build/release chain | materials, products, build recipe, builder, dependencies, attestations, tests, release digest |
| Independent Reconstruction Record (IRR) | Separately obtained/rebuilt comparison | independent source channel, operator, toolchain, inputs, differences and limits |
| Appraisal Input Manifest (AIM) | Exact input closure consumed by one appraisal | RV/AP versions, advisory snapshot, endorsements, schema, verifier and freshness state |
| Poisoning Incident Record (PIR) | Typed incident and known compromise facts | affected object generations, time interval, scope, dependency graph and confidence limits |
| Historical Re-Appraisal Record (HRAR) | New evaluation of a past appraisal | original IAP/VERX, new inputs/policy/verifier, affected scope, result and residual unknowns |

Every object is immutable once released. Corrections create a new generation and explicit supersession/retraction relations. No “edit in place” for previously consumed reference values or policies.

## 4. Provenance is not truth: assurance dimensions

Each RVR/APR must carry an assurance vector, not one confidence score:

1. **Byte integrity:** exact bytes and digest are stable.
2. **Origin authenticity:** signature/key/identity chain is valid for the claimed publisher.
3. **Authority and scope:** publisher is authorized for this platform, product, measurement type and effective interval.
4. **Source independence:** corroborating evidence is not merely mirrored or re-signed from the same upstream.
5. **Build/process integrity:** build inputs and transformation steps are enumerated and attested.
6. **Semantic validity:** the value actually means what the schema and policy claim it means.
7. **Platform applicability:** model, stepping, firmware, configuration and measurement method match the target.
8. **Temporal validity:** publication, effective, observation, expiry and compromise intervals are bounded.
9. **Completeness:** declared source inventory and query boundary are explicit; omissions and unknowns remain visible.
10. **Operational adoption:** the exact release is loaded by the actual verifier fleet and bound into each appraisal.

A pass in one dimension cannot compensate for a hard failure in another. A signed but semantically unvalidated release is not “trusted with lower confidence”; it is unresolved for uses that require semantic validity.

## 5. Reference-value candidate intake and independent reconstruction

### 5.1 Intake

RVC intake MUST preserve original source bytes and record:
- source and publisher identity, authority basis and product scope;
- original publication time, observed time, effective interval, expiry and clock uncertainty;
- platform model, hardware revision/stepping, firmware/TCB, configuration and measurement algorithm;
- exact measured component and measurement boundary;
- whether the value is vendor-asserted, independently measured, derived, or inferred;
- known limitations, exclusions, known-bad states and superseded values;
- source URLs/identifiers as metadata, without treating availability of a URL as proof of authenticity.

A source signature is verified against a pinned trust generation and role scope. A valid signature from an unauthorized or out-of-scope publisher is rejected for that claim.

### 5.2 Independent reconstruction

For critical baselines, obtain a second evidence path that does not simply mirror the first publisher:
- independently acquire the relevant firmware/image from a separately authenticated channel;
- independently measure or reproduce the claimed component under a documented platform configuration;
- verify platform identity and stepping independently;
- compare vendor statement, measured artifact, reproducible build evidence and security advisory state;
- retain raw inputs, tools, operator identities, measurement method, environmental conditions and failed attempts.

Independence is assessed through IDM typed dependency graph and shared-cut analysis. Different URLs, companies, cloud regions, signing keys or verifier products are not enough if they share source control, build service, upstream artifact, ownership, identity, KMS, DNS, administrator, advisory aggregator or hardware supplier.

### 5.3 Reproducibility boundary

A reproducible build or measurement match proves only that the declared inputs and process reproduce the observed output within the declared environment. It does not prove:
- source code is benign;
- compiler/toolchain is uncompromised;
- the reference value is appropriate for the target platform;
- the measured binary has no exploitable vulnerability;
- the source inventory is complete;
- the platform cannot execute unmeasured code.

Record the boundary and residual unknowns in IRR. If an independent reconstruction cannot be performed, mark NOT_RECONSTRUCTED; do not silently substitute “two signatures” for independent evidence.

## 6. Appraisal-policy poisoning and semantic change control

APRs are executable security policy, not ordinary configuration. Each release must bind:
- policy source and canonical bytes;
- parser, schema, evaluator and dependency versions;
- exact RV set and advisory snapshot compatibility;
- required measurement coverage and freshness;
- treatment of UNKNOWN, missing, stale, unsupported and conflicting values;
- exceptions, overrides, allowlists, grace periods and emergency behavior;
- use-tier and scope applicability;
- complete semantic diff from prior release;
- test corpus generation, stable test IDs, expected results and independent challenge evidence.

Policy changes that turn UNKNOWN into PASS, remove a required measurement, widen a platform applicability range, extend an expiry, add an exception, suppress an advisory, or weaken a threshold are security-significant semantic changes. They require the strongest applicable review class under the Validation Specification Governance contract. Emergency channels may add blocks, narrow scope, quarantine or require revalidation; they MUST NOT silently weaken acceptance criteria or expand authorization.

Test-oracle poisoning is a first-class threat. Expected outcomes must not be refreshed solely by the implementation or policy author under test. Preserve historical tests and add adversarial cases; any changed expected result requires a rationale, independent review and a new corpus generation.

## 7. Anti-rollback, anti-freeze and distribution consistency

Apply TUF-style separation of root, targets, snapshot and timestamp roles as a useful pattern, not as a claim that TUF alone solves semantic poisoning. Use:
- threshold-controlled root and delegated role keys;
- monotonically increasing metadata generations;
- expiry and trusted update-start time checks;
- snapshot binding of exact target metadata versions/digests;
- consistent snapshots to prevent mix-and-match;
- persistent client state to detect rollback;
- short-lived freshness metadata and independent monitoring for freeze detection;
- role separation so frequently used online freshness keys do not control long-lived root trust.

Additional ADGI requirements:
- pin accepted RVP/APR generations and their authority scope at the relying party;
- maintain independent witness/checkpoint observations where split-view matters;
- compare recipient observations and preserve evidence of selective distribution;
- treat stale, missing, equivocated or unreachable metadata as STALE/UNKNOWN, not PASS;
- record client update state durably so restart does not erase rollback memory;
- do not accept “higher version” as sufficient evidence of correctness or authority.

A signed metadata chain can be internally consistent while its source is compromised. Anti-rollback protects chronology/integrity properties, not semantic truth.

## 8. Poisoning detection and discrepancy handling

Compare candidate releases across independent dimensions:
- source bytes and signature chain;
- platform applicability and hardware stepping;
- raw measurements and event logs;
- build provenance and reproducibility;
- vendor advisories and independently curated vulnerability data;
- prior RV/APR generations and known-good/known-bad transitions;
- verifier outputs under pinned test vectors;
- recipient-specific release observations and transparency checkpoints.

Classify discrepancies:
- SOURCE_AUTHORITY_CONFLICT
- BYTE_OR_DIGEST_MISMATCH
- PLATFORM_APPLICABILITY_MISMATCH
- MEASUREMENT_METHOD_MISMATCH
- REFERENCE_VALUE_SEMANTIC_CONFLICT
- ADVISORY_OR_REVOCATION_CONFLICT
- POLICY_SEMANTIC_WEAKENING
- BUILD_PROVENANCE_GAP
- TEST_ORACLE_CONFLICT
- DISTRIBUTION_SPLIT_VIEW
- FRESHNESS_OR_FREEZE_UNKNOWN
- INDEPENDENCE_CLAIM_UNSUPPORTED

Do not average conflicting reference values. Do not select the newest timestamp or highest version by default. Preserve both candidates, identify the earliest divergence, partition the affected scope, and keep unresolved partitions CONFLICTED/UNKNOWN. A regulator/vendor statement may have legal or contractual authority for a defined scope, but that does not automatically make its technical assertion epistemically correct; authority and technical validity remain separate.

## 9. Poisoning incident and impact closure

A PIR MUST include:
- incident ID and detection basis;
- poisoned or suspect SRR/RVC/RVR/APR/SEB/toolchain/advisory objects and exact digests;
- affected publisher keys, roles, builders, repositories, dependencies and generations;
- earliest known exposure and latest known good checkpoint, each with uncertainty;
- recipient, verifier, platform, hardware stepping, firmware, workload, tenant, purpose and use-tier scope;
- dependency closure and inventory query boundary;
- evidence completeness level and explicit exclusions;
- all appraisals consuming affected AIMs;
- current EFA barriers and per-partition receipts;
- recovery authority and independent witness evidence;
- residual unknowns and next review deadline.

Impact propagation is typed, not one blanket REVOKED:
- **ORIGIN/AUTHORITY:** publisher or signing key legitimacy affected;
- **BYTE/BUILD:** artifact identity or build provenance affected;
- **SEMANTIC:** reference meaning or policy interpretation affected;
- **APPLICABILITY:** wrong platform/stepping/configuration mapping;
- **TEMPORAL:** effective interval or ordering uncertain;
- **FRESHNESS/DISTRIBUTION:** freeze, rollback or split-view suspected;
- **SCIENTIFIC/APPRAISAL:** prior appraisal conclusions may change;
- **OPERATIONAL:** current admission eligibility or dispatch path affected.

An inventory closure proof only closes the declared systems/query boundary. If the inventory of registries, mirrors, offline caches, backup media, downstream consumers or manually imported files is incomplete, report PARTIAL_IMPACT_CLOSURE. Never infer “no other affected verifier” from an empty search over an incomplete inventory.

## 10. Historical appraisal re-evaluation

When an RVR, APR, builder, compiler, advisory source or trust root is later compromised:
1. Freeze the original IAP, VERX, AIM, RCT, MCM and runtime records.
2. Create PIR and determine compromise interval as a bounded interval, not a guessed point timestamp.
3. Enumerate all appraisals whose input closure intersects affected objects or transitive dependencies.
4. Re-run independent verifiers with the corrected RVR/APR and current evidence, while preserving historical policy context.
5. Compare stage-by-stage outputs and identify the earliest changed appraisal stage.
6. Produce a new HRAR; never overwrite the original appraisal or claim it was never issued.
7. Propagate current operational restrictions through typed TED/ICP/EFA contracts.
8. Keep historical validity and current eligibility separate.

HRAR outcomes:
- **UNCHANGED_WITH_BOUNDED_EVIDENCE:** re-evaluation yields same result within declared scope.
- **RESULT_CHANGED:** new appraisal differs; identify exact stage and reason.
- **HISTORICALLY_UNCERTAIN:** compromise interval overlaps evidence and cannot be resolved.
- **INPUTS_UNAVAILABLE:** required raw evidence or source payload no longer exists.
- **PARTIAL_REAPPRAISAL:** only part of the affected inventory was enumerated or re-run.
- **REJECTED_PRIOR_APPRAISAL:** prior result depended on demonstrably invalid input or policy.
- **NOT_APPLICABLE:** documented reason the incident cannot affect this appraisal.

No HRAR outcome by itself grants current admission. The relying party must re-evaluate scope, freshness, current policy, use tier, authorization epochs and EFA admission fence.

## 11. Recovery and clean reconstitution

Recovery is plane-specific:
- **Publisher/key:** revoke or constrain affected key generation; independently verify authority and historical signature interval.
- **Source/build:** establish clean source baseline; rebuild with independently controlled builders and dependency sources; retain old artifacts for forensics.
- **Reference values:** independently reconstruct affected RVCs; issue new RVR generation with platform-specific applicability and bounded evidence.
- **Appraisal policy:** freeze compromised APR; issue new reviewed generation; rerun complete conformance corpus and semantic-diff review.
- **Advisory/vulnerability intelligence:** preserve original feed snapshot; corroborate with independent sources; document disagreement and coverage.
- **Verifier:** clean-room rebuild and RCT/FAP adoption proof; reappraise historical IAPs.
- **Trust/recovery root:** follow independent RA, governance and witness quorum; if all recovery anchors share compromise, wait for external bootstrap.

A new generation is not automatically trusted because it is newer. Reactivation is scope-limited and requires fresh evidence, independent revalidation, current authorization and EFA coverage. Offline nodes and caches remain quarantined from U3/U4 until reconciled.

## 12. Admission consequences

Appraisal output is an evidence object, not a bearer token. The Relying Party MUST bind the result to:
- tenant, subject/node and workload identity;
- purpose, action and use tier;
- exact AIM, RVR/APR generations and appraisal digest;
- MCM coverage and residual unknowns;
- verifier RCT/VERX and freshness challenge;
- endorsement and revocation state;
- current authorization and EFA partition epoch;
- expiry and replay protection.

A cached PASS cannot authorize a different node, tenant, purpose, policy generation or future execution. New nonce, stale input, changed platform state, changed RVR/APR, newly received revocation, runtime mutation or authority epoch change requires re-appraisal or hard stop. Attestation and appraisal never bypass Admission Fence or controlled egress.

## 13. Adversarial acceptance scenarios

1. A valid vendor signature publishes a malicious RV; authenticity passes but independent reconstruction detects a mismatch.
2. Two RVP mirrors return identical bytes from one poisoned upstream; independence is correctly reported as shared-source.
3. Two different vendors consume the same compromised firmware build; dependency graph exposes common build lineage.
4. A correct RV is applied to the wrong hardware stepping; applicability fails.
5. A platform-specific RV is generalized to all models by a policy change; semantic diff blocks activation.
6. A vulnerability advisory is omitted from one feed; cross-source discrepancy produces UNKNOWN pending review.
7. A builder emits malicious output with valid provenance; clean independent rebuild or source review detects the limit of provenance.
8. A reproducible build reproduces malicious source exactly; system does not equate reproducibility with benignity.
9. A test corpus is modified to accept a weakened threshold; governance rejects silent oracle replacement.
10. An emergency APR turns missing measurement from UNKNOWN to PASS; emergency path blocks the weakening.
11. Metadata is replayed with valid signatures but lower generation; rollback detection rejects it.
12. Metadata is frozen at an old but unexpired state; independent freshness/witness checks mark STALE or UNKNOWN.
13. Different recipients receive different RVRs for the same generation; split-view incident is opened.
14. A stale verifier uses an expired RV/APR while offline; U3/U4 admission is denied.
15. A corrected RV changes historical appraisal; original IAP remains immutable and HRAR records RESULT_CHANGED.
16. Compromise interval is uncertain and overlaps a historical quote; result is HISTORICALLY_UNCERTAIN.
17. An RV is withdrawn but backup and mirror inventory is incomplete; impact closure remains PARTIAL.
18. A compromised RVP key is rotated; rotation alone does not validate old values or restore old appraisals.
19. A new APR is signed by a valid key but exceeds its delegated scope; authority check rejects it.
20. A clean verifier consumes a compromised shared test oracle; independence claim is downgraded.
21. An advisory aggregator and “independent” second feed share the same upstream; no false corroboration is claimed.
22. A new generation is installed on API nodes but not queue workers or disaster-recovery nodes; FAP remains partial.
23. An old appraisal PASS is replayed for another tenant or purpose; relying-party binding rejects it.
24. A vendor withdraws support for a platform; endorsement lifecycle changes do not silently erase historical evidence.
25. All independent recovery anchors are compromised; system remains quarantined and requests external bootstrap.

## 14. Required cross-document consistency

This contract MUST be read together with:
- `causal-transportability-independent-appraisal-and-verifier-disagreement-resolution-v1.md`
- `causal-transportability-remote-attestation-trust-chain-and-measurement-coverage-v1.md`
- `causal-transportability-validation-specification-governance-and-anti-rollback-v1.md`
- `causal-transportability-verifier-runtime-conformance-and-adoption-proof-v1.md`
- `causal-transportability-independent-trust-recovery-root-compromise-v1.md`
- `causal-transportability-common-dependency-identity-build-time-compromise-v1.md`
- `causal-transportability-conflict-verifiability-and-anti-manipulation-proof-contract-v1.md`
- `causal-transportability-implementation-readiness-audit-v1.md`

Normative precedence: hard-block, authority, scope, privacy, and admission-fence rules in the existing enforcement contracts remain controlling. This document cannot create an ALLOW, override a TED barrier, resolve a cross-authority conflict, or authorize deployment.

## 15. Research references and limits

- The Update Framework (TUF) specification: role separation, threshold signatures, version/expiry checks, snapshot consistency, rollback/freeze defenses. These protect metadata update properties; they do not prove semantic correctness of a reference value. https://theupdateframework.github.io/specification/latest/
- TUF roles and metadata overview: https://theupdateframework.com/docs/metadata/
- in-toto specification and getting started: supply-chain layouts, authorized functionaries, materials/products and chained evidence. These provide provenance structure, not proof that declared source inputs are benign. https://in-toto.io/docs/getting-started/ and https://github.com/in-toto/specification/blob/master/in-toto-spec.md
- SLSA provenance model: provenance can bind build definitions, materials and builder identity; assurance remains bounded by the builder and declared process. https://slsa.dev/spec/v1.1/

These references inform design patterns only. This document is a research contract, not a claim of conformance, certification, or implemented security.


## Related research update — vulnerability intelligence and revocation feeds

Field-level vulnerability intelligence, source lineage, feed freshness, firmware/TEE TCB status, late evidence and revocation semantics are specialized in [Vulnerability Intelligence and Revocation Feed Independence](causal-transportability-vulnerability-intelligence-revocation-feed-independence-and-late-evidence-v1.md). RVR/APR provenance must preserve assertion type and source lineage; multiple mirrors are not independent corroboration.
