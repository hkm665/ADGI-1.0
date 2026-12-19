# Asset Identity, SBOM/VEX/CSAF Correlation and Runtime Exposure Proof

**Status:** Research specification / normative proposal
**Version:** 1.0
**Implementation status:** Not implemented; this document defines contracts and future acceptance criteria.

## 1. Purpose and governing principles

Vulnerability intelligence does not establish that a particular deployed asset contains an affected component. Component presence does not establish that vulnerable code is reachable, exploitable, or executed in the asset's current runtime state. A package version match, SBOM entry, VEX statement, scanner result, signed image, successful rollout, or patch ticket is therefore insufficient by itself to prove either exposure or remediation.

This specification defines a typed evidence chain connecting asset identity and lifecycle generation; inventory observations and declared inventory boundaries; build artifacts, deployments, images and SBOMs; component identities and vulnerability assertions; VEX/CSAF applicability statements and authority; runtime-loaded components and execution-context observations; mitigation, patch, restart, boot and rollout evidence; and the final bounded exposure appraisal.

The chain must preserve the distinction between component existence, vulnerability applicability, runtime presence, reachability, exploitability, observed exploitation and effective remediation. These are separate predicates with separate evidence requirements.

### 1.1 Non-negotiable principles

- Asset identity is not a hostname, IP address, package name, cloud label or mutable tag.
- An SBOM is a scoped assertion about a software object, not proof of everything present at runtime.
- A signed SBOM proves neither completeness nor semantic correctness.
- A VEX statement is bounded by issuer authority, product identity, component identity, version, configuration, usage context and effective interval.
- A CVE or advisory match does not prove that a particular asset is affected.
- A vulnerable component being present does not prove that a vulnerable code path is reachable.
- Reachability does not prove execution; execution does not prove exploitation.
- A patch being installed does not prove the running process or booted firmware uses it.
- Absence is provable only within an explicit, authenticated inventory and observation boundary.
- Ambiguous identity joins remain UNKNOWN; fuzzy matching must never silently become ALLOW or NOT_AFFECTED.
- Correlation assurance is a vector of typed binding guarantees, not one score.
- Provenance, technical validity, current authorization and privacy deletion remain independent dimensions.

## 2. Typed asset identity and lifecycle

### 2.1 Asset Identity Record (AIR)

Define an immutable Asset Identity Record containing at least: opaque asset_id; tenant_id and business_domain; monotonically increasing asset_generation; environment; resource_kind; provider/account/project/subscription and region/zone; workload and orchestration identity; hardware/platform identity where lawful and necessary; OS distribution, release, kernel and architecture; immutable image/artifact digest; firmware/bootloader/TPM/TEE identity where relevant; lifecycle state and effective interval; separately typed owner, operator, business criticality and purpose; identity-resolution method; source evidence; verifier/profile version; and residual ambiguity.

An AIR is not mutated in place when the underlying physical or logical asset is replaced. A replacement, clone, reimage that changes security identity, reassignment across tenants, or reuse of a provider identifier creates a new generation or a new AIR linked by an explicit lifecycle event. Historical observations remain attached to the generation they actually observed.

### 2.2 Identity tuple and binding

The effective identity tuple is (tenant, asset_id, asset_generation, resource_kind, provider_scope, immutable_resource_binding, effective_interval). A provider instance ID alone is insufficient if it can be reused. A hostname/IP pair is a locator observation, not an identity. Container tags, deployment names, service names and DNS names are mutable aliases and must resolve through a versioned identity mapping.

Identity binding levels:
- AID-0 DECLARED: supplied by an inventory owner; no independent binding.
- AID-1 SOURCE-BOUND: bound to one authenticated source record and scope.
- AID-2 CROSS-BOUND: corroborated by independent identity-bearing sources with documented shared dependencies.
- AID-3 RUNTIME-BOUND: bound to fresh runtime attestation or equivalent protected runtime identity, within the measured boundary.
- AID-OPEN: collision, missing generation, stale evidence, unresolved ownership or contradictory bindings.

No AID level proves the asset inventory is complete. Identity assurance and inventory closure are separate.

### 2.3 Lifecycle events

The lifecycle ledger must represent ASSET_PROVISIONED, ASSET_CLONED, ASSET_REIMAGED, ASSET_REASSIGNED, ASSET_MIGRATED, ASSET_REPLACED, ASSET_SCALED_OUT, ASSET_SCALED_IN, ASSET_OFFLINE, ASSET_RETURNED, ASSET_DECOMMISSIONED, ASSET_IDENTITY_COLLISION and ASSET_IDENTITY_CORRECTION. Each event records event identity/digest, source authority, asset generation, effective interval, observed time, ingestion time, clock uncertainty, scope, predecessor/successor relation and supporting evidence.

Event-time and ingestion-time must not be conflated. A clone must not inherit the original asset's runtime observations. A reimage must not inherit old process or loaded-module state. A decommissioned asset may retain historical evidence but must not be treated as currently deployed without current evidence.

### 2.4 Ownership and authorization separation

Asset owner, tenant, operator, business criticality, purpose, data classification and authorization subject are distinct attributes. Ownership metadata does not grant access. A scanner's technical visibility does not grant permission to disclose cross-tenant inventory. Correlation must enforce tenant and purpose scope before joining evidence.

## 3. Inventory closure and asset discovery

### 3.1 Inventory-of-Inventories Manifest (IIM)

No single CMDB, cloud API, EDR, orchestrator or scanner should be presumed to enumerate all assets. IIM records inventory source identity, authority, owner and generation; source control plane and common dependencies; query/API scope, filters, pagination, cursor and snapshot semantics; resource classes and regions/accounts covered; known exclusions and permission gaps; freshness and clock uncertainty; source-native identifiers and mapping rules; duplicate/collision handling; completeness evidence; collection errors and rejected records; and offline, ephemeral, shadow and unmanaged asset treatment.

Candidate sources include CMDB, cloud control-plane APIs, hypervisor inventory, Kubernetes/orchestrator state, EDR, endpoint management, network discovery, package management, serverless inventories, firmware registries, build/deployment systems and SBOM repositories. Multiple tools reading the same cloud API or endpoint agent database do not constitute independent inventory confirmation.

### 3.2 Inventory closure levels

- IIC-MACHINE-BOUNDED: authenticated enumeration and completeness proof within a fixed source/query/snapshot boundary.
- IIC-INDEPENDENTLY-ATTESTED-BOUNDED: independent appraisal of the declared inventory boundary and enumeration process.
- IIC-PARTIAL: known gaps, incomplete pagination, unsupported classes, permission gaps or missing regions.
- IIC-OPEN: relevant inventory boundary or source population is not established.
- IIC-CONFLICTED: materially incompatible inventory assertions remain unresolved.

A machine proof cannot establish that the declared source boundary covers every real-world asset. A closed cloud-account query does not prove the absence of shadow IT, unmanaged devices, disconnected edge nodes or workloads in another account.

### 3.3 Ephemeral, offline and completeness handling

Ephemeral nodes require event-driven identity generation and deployment linkage. A short-lived asset that disappears before inventory synchronization must not be silently omitted. Offline assets are not NOT_AFFECTED; they are stale or unknown until a current bounded observation is available. Missing heartbeat is a coverage gap, not proof of absence.

An Inventory Enumeration Proof (IEP) binds IIM digest, source generation, exact query and normalized filters, snapshot/cursor/page sequence, counts of records/duplicates/rejections/malformed entries, partition coverage and authenticated range/ordered-set proof where supported, exclusions and unknowns, collection interval and clock uncertainty, validator identity and independent receipt. A plain list hash or count does not prove matching assets were not omitted. HTTP success does not prove pagination completion. Missing permission to enumerate a region produces PARTIAL or OPEN, never an empty inventory.

## 4. SBOM evidence contract

### 4.1 Representations and preservation

The system may ingest SPDX, CycloneDX, SWID, package-manager manifests, OCI image metadata and vendor component inventories. Every artifact preserves original bytes, digest, media type, schema/profile version, producer identity, signature/attestation material, retrieval metadata and source-native semantics.

Cross-format conversion must not discard relationships, scopes, dependency conditions, package qualifiers, external references or evidence annotations. A lossy conversion emits a Semantic Migration Proof (SMP)-style record identifying what was preserved, narrowed, transformed, dropped or made UNKNOWN. Original bytes remain the historical source artifact.

### 4.2 SBOM Production Record (SPR)

Each SBOM is bound to an SPR containing document digest and immutable artifact identity; format, schema and profile; producer organization, tool, version, build and configuration; source repository/revision and build materials/products where available; target artifact/image digest and platform; creation, observation and ingestion times with uncertainty; declared scope and completeness claim; dependency discovery method and exclusions; signing chain and authority scope; validation profile and execution record; known blind spots and residual unknowns.

Signature validity proves only that particular bytes were signed under a key and validation context. It does not prove producer authority for the target product, component discovery completeness or that the SBOM describes the deployed artifact.

### 4.3 Component identity and dependency coverage

Component matching uses typed identifiers and preserves qualifiers: purl; CPE; SWID; SPDX package/file identifiers and relationships; CycloneDX bom-ref and dependency relationships; OCI manifest/config/layer digests; firmware vendor/product/revision/board/stepping identifiers; distribution package identity including epoch/release/backport metadata; source commit and build artifact digest.

A name/version string is not a stable global identity. purl and CPE are not interchangeable. Alias mappings record source/target vocabularies, qualifiers, mapping rule version, provenance and ambiguity. If a fork, alias, collision or backport cannot be resolved, applicability remains UNKNOWN.

SBOM relationships distinguish direct, transitive, optional, conditional, runtime, development, test, build-only, vendored, statically linked, dynamically loaded, bundled, generated and platform-provided components. Potential omissions include vendored/copied source, static libraries, shaded JARs, native modules, plugins, runtime downloads, mounted files, package caches, generated code, kernel modules, drivers, eBPF, firmware, bootloader, microcode, GPU libraries/kernels and JIT-generated code.

An absent SBOM entry means only that the component was not asserted in that SBOM. It does not prove absence from artifact or runtime.

### 4.4 Build-time versus runtime inventory

Build-time SBOM describes declared or discovered build-artifact scope. Deployed artifact identity proves which immutable artifact was selected. Runtime observation describes what was actually loaded or present in an execution context. These are separate evidence classes and must be linked, not substituted for one another. Mutable tags are insufficient; bind deployment to OCI digest or equivalent immutable identity. If deployed digest differs from SBOM target digest, an explicit derivation/equivalence proof is required.

## 5. VEX and CSAF semantic contract

### 5.1 VEX statement binding

A VEX statement binds issuer identity, authority and signing generation; statement identity and revision; vulnerability identity; product identity and version scheme; component identity and exact SBOM reference where available; configuration and usage context; status and justification; impact statement and supporting evidence; effective interval, publication and ingestion times, expiry/update policy; supersession/retraction relation; schema/profile and original bytes.

Statuses such as affected, not_affected, fixed and under_investigation are not universal booleans. A not_affected statement may be valid only when a specific optional module is disabled, a feature is unreachable, a platform is outside the affected range or a mitigation is active. The exact justification and scope must be evaluated against actual asset configuration and runtime evidence.

A VEX not_affected assertion must not be generalized to another product branch, platform stepping, deployment configuration, tenant, image digest or time interval. Missing VEX data is not not_affected. An expired or superseded statement cannot silently remain current.

### 5.2 CSAF document handling

CSAF ingestion preserves document identity, publisher, tracking ID, revision, status, version, distribution, references, product tree, branches, relationships, vulnerability entries and product status. Product-tree branch semantics and identifiers are resolved through explicit versioned mappings. CSAF product status does not automatically identify every deployed asset or prove a particular runtime is exposed.

### 5.3 Issuer authority and conflicts

Vendor VEX, CNA/ADP records, distribution advisories, product maintainers and local asset owners may have authority over different facts. Authority is evaluated by statement type, product scope, jurisdiction, effective interval and delegation. No universal source ranking or last-write-wins rule is permitted.

Conflicting VEX statements are partitioned by product, component, configuration, platform and time. A late correction creates a new evidence record and historical reappraisal; it does not overwrite the old statement. If conflict affects current asset scope and cannot be resolved, applicability is CONFLICTED or UNKNOWN.

### 5.4 Cross-format mapping

SPDX/CycloneDX component identities, CSAF product-tree identifiers, VEX product identifiers, purl/CPE and vendor product names require explicit mapping records. Each mapping records source/target vocabularies and schema versions; exact values and qualifiers; mapping profile version; evidence and authority; cardinality; ambiguity and information loss; effective interval and supersession; and independent validation where required.

A mapping that drops architecture, edition, platform, feature, configuration or version qualifiers is not semantics-preserving. It must narrow scope or return UNKNOWN.

## 6. Runtime exposure evidence

### 6.1 Runtime Observation Record (ROR)

A ROR binds AIR and asset generation; runtime process/container/pod/function identity; deployed artifact and image digest; host kernel, OS, firmware and platform identity; component/module/library/driver identity and digest where observable; loaded/mapped/mounted/active state; collection method, sensor identity, build, policy and configuration; observation interval, ingestion time, clock uncertainty and freshness; coverage boundary, sampling, exclusions and failure state; attestation/integrity evidence; raw evidence digest and privacy classification.

Observation sources include runtime attestation, package manager, process/module telemetry, EDR, eBPF, orchestrator, filesystem, network, memory instrumentation, firmware measurement and platform APIs. Each has distinct blind spots. Results are not independent if they share an agent, kernel, control plane, parser, database or collection pipeline.

### 6.2 Runtime state dimensions

The appraisal separately reports: artifact deployed; component present in artifact; component present on filesystem/mount; component loaded/mapped into process or kernel; vulnerable code path reachable under current configuration; vulnerable code path executed/observed; exploit preconditions satisfied; exploitation observed; mitigation effective in current execution context.

Loaded-but-not-reachable and reachable-but-not-loaded are different. Loading does not prove a vulnerable function is reachable. Reachability does not prove execution. Execution does not prove exploitation. Absence of observed exploitation does not prove safety.

### 6.3 Reachability and exploitability

Reachability analysis binds exact vulnerable function/component version, call graph or equivalent analysis, feature flags, configuration, permissions, input paths, runtime module state and environment. Static analysis, dynamic tracing and configuration assertions each have limitations. A reachability claim discloses assumptions, unsupported dynamic behavior and unobserved paths.

Exploitability conditions may include attacker position, privilege, network exposure, authentication, user interaction, hardware state, configuration and prerequisite vulnerabilities. These are separate from vulnerability applicability. An exploitation-probability prediction is not evidence that exploitation occurred on the asset.

### 6.4 Freshness and sensor integrity

Freshness is evaluated against asset change rate, observation purpose, collection cadence, maximum tolerated staleness and clock uncertainty. A timestamp alone does not establish freshness. Sensor heartbeat does not prove complete collection. Sampling cannot prove absence outside sampled events.

Sensor disabled, tampered, unhealthy, partially deployed or unable to observe a resource class creates explicit coverage gaps. A revoked or compromised sensor affects observations within its proven impact scope; it must not automatically invalidate unrelated independent evidence.

## 7. Correlation graph and join contract

### 7.1 Typed graph

The graph contains typed nodes for AIR, asset generation, deployment, image/artifact, SBOM, component, advisory, vulnerability, VEX/CSAF statement, runtime observation, mitigation, patch, process, boot event, firmware and validation/appraisal records.

Allowed edge types include BUILT_FROM, PRODUCED_AS, CONTAINS, DEPLOYED_AS, RUNS_ON, LOADED_IN, MAPPED_IN, OBSERVED_ON, AFFECTED_BY, NOT_AFFECTED_UNDER, FIXED_BY, MITIGATED_BY, RESTARTED_AS, BOOTED_FIRMWARE, SUPERSEDES, RETRACTS, DERIVED_FROM, CORROBORATES and CONFLICTS_WITH. Each edge records endpoint identities/generations, evidence digest, authority, mapping/profile version, effective interval, observation/ingestion times, binding level, scope and residual ambiguity.

### 7.2 Correlation binding vector

Do not emit a single correlation confidence. Report asset identity binding; tenant/scope binding; artifact/deployment binding; SBOM-to-artifact binding; component identity binding; advisory-to-component applicability; VEX-to-product/configuration binding; runtime observation-to-asset binding; runtime component binding; reachability adequacy; mitigation-to-runtime binding; freshness; inventory closure; source independence; semantic mapping preservation.

Each dimension has its own typed status such as VERIFIED_BOUNDED, ATTESTED_BOUNDED, PARTIAL, OPEN, CONFLICTED, FAILED or NOT_APPLICABLE_WITH_REASON. A hard failure in one required dimension cannot be offset by high values in another.

### 7.3 Join algorithm and ambiguity handling

Correlation proceeds in this order: enforce tenant/purpose/resource scope; resolve AIR and asset generation; resolve immutable deployment/artifact identity; bind SBOM to exact artifact digest or proven derivation; resolve component identity with qualifiers and mapping profile; evaluate advisory applicability and VEX/CSAF scope; bind fresh runtime observations to exact asset generation and execution context; evaluate reachability/exploitability; bind mitigation/remediation evidence; compute typed exposure appraisal and residual unknowns.

No fuzzy hostname, package-name, version-string or product-name join may automatically produce a positive or negative safety conclusion. Candidate matches may be surfaced for review, but unresolved candidates remain UNKNOWN.

### 7.4 Dependency and independence

The graph includes common dependencies among inventory systems, SBOM producers, scanners, VEX issuers, parsers, runtime sensors, reference values, CI/build, identity, KMS, cloud control planes, time services and storage. Multiple scanners using the same package database or EDR agent are not independent observations. Independence is a typed dependency property, not a count of tools.

## 8. Patch and remediation proof

### 8.1 Remediation stages

A remediation chain distinguishes vendor fix announced; fix version/backport identified; patch downloaded; package installed; immutable image rebuilt; image signed/attested; rollout initiated; all intended instances replaced; old instances drained/terminated; process restarted; active process memory/module state verified; firmware update installed; firmware actually booted; mitigation configuration applied; and effective runtime enforcement observed.

A ticket marked complete or package manager reporting an installed version is not proof of effective remediation.

### 8.2 Runtime replacement cases

Separate evidence is required when a new image is deployed while old pods continue running; a mutable tag points to a new digest while old digest remains active; package is updated on disk but process maps old library bytes; kernel module is updated but old module remains loaded; firmware is staged but device has not rebooted; configuration changes but process has not reloaded; autoscaling creates nodes from an old image; rollback reintroduces vulnerable artifact; or disconnected assets miss rollout.

### 8.3 Remediation Proof Package (RPP)

RPP binds affected asset generation, vulnerability/component scope, expected fix, patch/build artifact digest, deployment manifest, rollout inventory snapshot, per-asset receipts, restart/boot evidence, runtime post-check, exceptions, failed nodes, rollback protection and residual unknowns.

Fleet remediation is COMPLETE only if relevant fleet inventory boundary is sufficiently closed and every in-scope asset has valid effective-remediation proof or separately authorized exclusion. Otherwise report PARTIALLY_REMEDIATED, REMEDIATION_UNKNOWN or PARTIAL_INVENTORY_COVERAGE.

A patched artifact does not remediate an old running instance. A successful rollout-controller response does not prove every node switched. Firmware package installation does not prove the new firmware is booted.

## 9. Asset exposure state model

Typed appraisal outcomes include ASSET_UNKNOWN, IDENTITY_BOUND, INVENTORY_PARTIAL, COMPONENT_PRESENT, COMPONENT_ABSENT_WITH_BOUNDED_COVERAGE, VULNERABILITY_APPLICABLE, APPLICABILITY_UNKNOWN, EXPOSURE_CONFIRMED, EXPOSURE_POSSIBLE, REACHABILITY_CONFIRMED, REACHABILITY_UNKNOWN, EXPLOITABILITY_CONDITIONS_MET, EXPLOITATION_OBSERVED, NOT_AFFECTED_BOUNDED, MITIGATION_DEPLOYED, MITIGATION_EFFECTIVE, PATCHED_BUT_NOT_ACTIVE, STALE_OBSERVATION, CONFLICTED and HISTORICAL_ONLY.

These are not a single linear lifecycle. State transitions are evidence-driven and append-only. A later observation produces a new appraisal/revision; it does not rewrite the prior historical result. NOT_AFFECTED_BOUNDED requires positive bounded evidence for the exact asset, product, component, configuration and interval. A missing component record or absent feed result is insufficient.

Technical exposure state and operational authorization state remain separate. A confirmed exposure may trigger policy actions, but the appraisal is not a bearer authorization token. NOT_AFFECTED_BOUNDED cannot bypass ACL, trust, freshness or admission controls.

## 10. Historical re-evaluation and late evidence

Late SBOMs, runtime observations, vulnerability advisories, VEX corrections, package backport corrections, sensor revocations and asset lifecycle changes are appended with separate effective, publication, observation and ingestion times.

Historical reappraisal binds original AIR and asset generation; original deployment/artifact digest; original SBOM and component mapping revisions; original vulnerability/VEX/CSAF evidence; original runtime observation and sensor generation; original appraisal profile and verifier runtime; newly received evidence and authority; affected time interval and scope; reappraisal result and unresolved gaps.

Possible outcomes are RESULT_UNCHANGED, RESULT_CHANGED, HISTORICALLY_UNCERTAIN, INPUT_MISSING, PARTIAL_REAPPRAISAL or CONFLICTED. Original appraisals remain immutable. A new appraisal revision records changed evidence and reasoning.

Asset reassignment must not transfer old tenant authorization or current exposure status. Decommissioning does not erase historical evidence. Privacy erasure follows its own deletion DAG and legal/purpose constraints; a retained minimal audit receipt must not reconstruct deleted payload or claim that reproduction remains possible.

## 11. Privacy and security boundaries

SBOMs and runtime telemetry can expose software architecture, customer-specific components, internal hostnames, process arguments, file paths, environment variables, secrets, proprietary code, business capabilities and exploitable topology.

Controls include tenant isolation and purpose-bound access; least-privilege collection/disclosure; redaction of secrets, tokens and sensitive process arguments; minimization of raw memory/filesystem capture; encryption and key separation; retention limits and deletion propagation; access logging and independent review; explicit treatment of linkable hashes and pseudonymous identifiers; restricted sharing; and separation of evidence custody from authorization to act.

Hashing sensitive data does not automatically anonymize it. A digest may remain linkable or reveal known content. Deletion of payload and retention of a legally permissible minimal receipt are separate decisions. Deletion evidence does not prove every uncontrolled plaintext copy has been removed.

## 12. Failure handling and hard-stop rules

Return UNKNOWN, PARTIAL or CONFLICTED rather than infer safety when asset identity/generation is ambiguous; tenant scope cannot be established; inventory pagination or partition coverage is incomplete; SBOM target digest differs from deployed artifact; component identity depends on unresolved alias/backport mapping; VEX authority or scope is not established; product/configuration qualifiers are missing; runtime observation is stale or sensor coverage incomplete; process memory/loaded-module state is unknown; remediation rollout has unresolved instances; firmware boot state is unverified; source conflict or late correction remains unresolved; cross-format conversion is lossy; or required evidence has been erased or cannot be replayed.

For U3/U4 uses, missing identity, inventory closure, current runtime evidence, required authority, semantic binding or effective-remediation proof is a hard stop for the affected scope. No manual approval, confidence score or unrelated evidence may override a hard scientific/technical or security boundary. Lower-tier uses may display bounded historical information with explicit warnings but cannot silently upgrade it to current authorization.

## 13. Adversarial acceptance scenarios

Future implementation and verifier suites must include at least:

1. Mutable container tag points to a new image while an old pod runs the previous digest.
2. SBOM omits a vendored or statically linked vulnerable library.
3. Compromised SBOM producer signs an incomplete but syntactically valid document.
4. purl/CPE aliases resolve to the wrong package because qualifiers were dropped.
5. Distribution backport makes a version string appear vulnerable despite a vendor fix.
6. VEX not_affected applies only when an optional module is disabled.
7. Image digest is deployed, but a runtime mount injects a different library.
8. Dynamic plugin, JIT module, eBPF program or native library is absent from build SBOM.
9. GPU driver, user-space runtime and firmware versions are mismatched.
10. Firmware update is installed but not booted.
11. Patch is installed on disk while process still maps old memory bytes.
12. Ephemeral cloud instance is absent from CMDB snapshot.
13. Hostname or IP is reused by a different asset generation.
14. Cloud instance is cloned and both clones inherit the same copied agent identity.
15. Runtime sensor is disabled, tampered with or sampling only a subset of processes.
16. Runtime observation is stale after deployment rollout.
17. Old containers continue running after new image rollout is reported successful.
18. Cross-tenant correlation leaks asset identity or component inventory.
19. Decommissioned asset remains in historical evidence and is incorrectly treated as current.
20. Backup restore reintroduces records after a deletion tombstone.
21. Unknown runtime state is incorrectly converted into NOT_AFFECTED.
22. Advisory says product is affected, but exact asset configuration is outside affected condition.
23. Multiple scanners share one package database and are incorrectly counted as independent.
24. SBOM conversion loses dependency relationship semantics or platform qualifiers.
25. Vendor VEX correction supersedes a prior statement but arrives late.
26. Compromised inventory source omits shadow workloads from enumeration.
27. Patch rollback reintroduces a vulnerable image digest.
28. Partial fleet rollout is reported as global remediation completion.
29. Proof of absence is asserted beyond the declared sensor/query boundary.
30. Offline node is treated as not affected because no current observation exists.
31. Process loads a library from a writable mount after image verification.
32. Kernel module is updated on disk while old module remains active.
33. Runtime sensor and scanner share the same compromised kernel or agent.
34. CSAF product-tree mapping drops edition or architecture qualifiers.
35. VEX issuer is valid but lacks authority for the relevant product branch.
36. CVE feed is current at HTTP level but has a missing pagination page.
37. Asset changes tenant ownership while cached evidence retains previous tenant scope.
38. Provider reuses an instance identifier after termination and resolver merges two generations.
39. Autoscaler creates a new node from a vulnerable base image after fleet patch campaign.
40. Firmware rollback reintroduces a vulnerable TCB after a prior successful boot measurement.

Each test specifies input evidence, identity and scope, expected typed result, prohibited inference, audit record and whether the failure is hard-stop, partial or diagnostic-only. Include negative and ambiguous cases, not only successful correlation.

## 14. Integration with existing ADGI specifications

This document extends and does not replace:

- Vulnerability Intelligence and Revocation Feed Independence: source authority, feed snapshots, applicability, conflicts, late evidence and revocation semantics.
- Verifier Appraisal Supply-Chain Poisoning and Reference-Value Revalidation: producer/build/reference-value trust, independent appraisal and historical re-evaluation.
- Cross-Source Snapshot Closure: component reproducibility, dependency closure, causal-time and estimand compatibility.
- Evidence Lineage Migration and Quarantine Closure: typed lineage, inventory-of-inventories, quarantine import and claim-specific recovery.
- Cross-Generation Revocation and Late Evidence Lineage: no authority resurrection and typed impact propagation.
- Cross-Authority Conflict Resolution: scope partitioning, non-total-order conflicts and evidence reconciliation.
- Typed Authority Event Enforcement: source prepare, EFA fence commit and source activation.
- Verifier Runtime Conformance and Adoption Proof: deployed/loaded/executing runtime binding and fleet adoption closure.
- Implementation Readiness Audit: this is a research contract only and does not change NOT READY FOR IMPLEMENTATION FREEZE.

The implementation must reuse existing typed authority, lineage, proof, verifier and admission primitives. It must not create a parallel generic confidence field, generic revocation state or bypass path.

## 15. Normative precedence and implementation boundary

Where this document is silent, existing normative contracts for authority, trust, lineage, snapshot closure, conflict handling, privacy erasure, verifier runtime and admission remain controlling. Where an apparent conflict exists, preserve the stricter safety boundary and record a specification issue rather than silently choosing a permissive interpretation.

This document does not assert that AIR, IIM, IEP, SPR, ROR, RPP, correlation graph or exposure states are implemented. It does not authorize code changes, deployment, fleet scanning or collection of additional customer telemetry. Before implementation freeze, the readiness audit must map every object and transition to schemas, authority, storage, lifecycle, ACL, failure behavior, test corpus, runtime verifier and operational ownership.

## 16. Reference standards and semantic anchors

Relevant standards are format/protocol anchors, not proof that an ADGI implementation is compliant:

- SPDX specifications and profiles: https://spdx.dev/
- CycloneDX specifications: https://cyclonedx.org/specification/overview/
- SWID tags, ISO/IEC 19770-2.
- Common Platform Enumeration: https://csrc.nist.gov/projects/security-content-automation-protocol/specifications/cpe
- Common Security Advisory Framework: https://www.csaf.io/
- OpenVEX: https://openvex.dev/
- OCI image and distribution specifications: https://opencontainers.org/
- NIST SP 800-161 Rev. 1, Cybersecurity Supply Chain Risk Management Practices.
- IETF RATS architecture, RFC 9334: https://www.rfc-editor.org/rfc/rfc9334

Format conformance is not evidence completeness. A valid SPDX/CycloneDX/CSAF/VEX document does not establish asset identity, runtime exposure, issuer authority, inventory closure or effective remediation without the additional bindings defined above.

## Related research update — runtime sensor evidence integrity and negative observation

The [Runtime Sensor Evidence Integrity, Coverage and Multi-Source Independence](causal-transportability-runtime-sensor-evidence-integrity-coverage-and-independence-v1.md) specification supplies the detailed contracts behind ROR coverage, sensor trust, collection completeness, freshness, independence and bounded absence. Asset-level NOT_AFFECTED_BOUNDED or COMPONENT_ABSENT_WITH_BOUNDED_COVERAGE must not be derived from NO_RECORD or NOT_OBSERVED unless the exact sensor/MCM/stream boundary, event completeness and integrity conditions are satisfied.