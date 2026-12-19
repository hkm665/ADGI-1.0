# Evidence Lineage, Migration Quarantine and Closure Proof Contract v1

**Status:** Research-only normative proposal. Not implemented, tested or security-certified.
**Branch:** `chatgpt/causal-transportability-spec-20261219`
**Depends on:** Clean-Room Trust Reconstitution and Contamination-Free Bootstrap Protocol v1; Common-Dependency Compromise: Identity, Build and Time Trust Contract v1; Enforcement Completeness/Recovery/Blast-Radius Contract v1; Cross-Source Snapshot Closure v1; Typed Authority Event Enforcement v1.
**Purpose:** Define how historical evidence, identities, policies, artifacts and checkpoints are exported, preserved, assessed, mapped and selectively reactivated after common-dependency compromise without treating migration integrity as evidence validity or silently importing old authority.

## 1. Core decision: migration is not trust transfer

A clean destination does not make imported material clean. A byte-perfect copy proves only that the copied bytes match the declared source bytes under the checked digest. It does not prove:
- the source was authentic, complete or uncompromised;
- the source inventory included every relevant object;
- the object's original issuer had authority;
- the object's semantic claim was true;
- its dependencies were outside the compromise closure;
- its timestamp or ordering claim is reliable;
- its former authorization remains valid in the new generation.

Therefore, migration MUST be split into distinct operations:
1. **Preservation:** capture source bytes and source metadata as historical material.
2. **Quarantine:** prevent imported objects from becoming current authority or consequential-use inputs.
3. **Lineage reconstruction:** establish origin, transformations, dependencies and trust generation.
4. **Claim-specific revalidation:** evaluate each claim under the new trust basis and current scope.
5. **Re-derivation:** create a new immutable revision where dependencies or computation must be rebuilt.
6. **Scoped activation:** admit only explicitly validated objects for explicitly permitted use tiers.

No import, digest match, successful parser run, signature check or migration receipt alone advances an object to active trust.

## 2. Four independent properties of migrated evidence

Every migrated object MUST retain separate assessments:

- **Byte integrity:** do received bytes match the captured export digest?
- **Origin authenticity:** can the claimed producer/source and acquisition path be authenticated?
- **Authority validity:** was that producer authorized for this object, scope, purpose and time interval?
- **Epistemic validity:** are the object's assumptions, data, methods, measurement mappings and causal semantics still sufficient for the intended claim?
- **Dependency closure:** are all material upstream dependencies enumerated and assessed to the required assurance?
- **Freshness/currentness:** is the object still current for the requested use and policy generation?

These dimensions MUST NOT be collapsed into one confidence score. For example, an object may have byte integrity and authentic origin but invalid authority; or authentic authority but unresolved epistemic validity. A valid signature does not establish truth. A valid scientific result does not establish permission to use it now.

## 3. Typed lineage graph

### 3.1 Nodes and edges

Represent every imported object as a node in a typed, versioned lineage graph. Node classes include:
- raw source data, derived datasets, labels and measurement mappings;
- causal graphs, assumptions, estimands, formula ASTs and identification proofs;
- Claim, Revision, Evaluation, Decision and Execution records;
- identity/role/credential assertions and approval artifacts;
- source code, build inputs, binaries, validators, policy bundles and deployment records;
- time evidence, checkpoints, witness statements and transparency metadata;
- trust roots, revocation records, authority events, ACL/purpose decisions and EFA receipts;
- export packages, migration manifests, transformation jobs and destination records.

Typed edges include:
- DERIVED_FROM, MEASURED_BY, LABELLED_BY, TRANSFORMED_BY;
- COMPUTED_BY, VALIDATED_BY, SIGNED_BY, AUTHORIZED_BY;
- DEPENDS_ON, SNAPSHOT_OF, SUPERSEDES, REVOKES, NARROWS_SCOPE;
- EXPORTED_IN, IMPORTED_AS, RECONCILED_TO, REVALIDATED_AS;
- TIME_ORDERED_BY, WITNESSED_BY, DEPLOYED_AS.

Each edge records issuer, authority generation, source object digest, relationship semantics/version, effective-time interval, observation time, evidence references and verification status. Unknown edges are explicit, not silently absent.

### 3.2 Preserve identity distinctions

Do not merge:
- source object ID and destination object ID;
- Claim identity and Claim Revision identity;
- original issuer and current verifier;
- historical authority and current authority;
- event time, observation time, ingestion time and migration time;
- source generation and destination trust generation.

A migration mapping is a typed relation, not identity equivalence. Equal IDs, names, filenames or payload digests do not prove that two records have the same authority or lifecycle.

## 4. Export manifest and bounded source inventory

Every export campaign MUST bind an immutable Export Manifest (EM):
- campaign ID, one-time nonce and recovery epoch;
- source tenant/domain and explicitly bounded resource/time scope;
- source system identifiers, generations, snapshot/checkpoint identifiers and acquisition method;
- canonical selector, query version, schema version and inclusion/exclusion rules;
- per-class object counts, byte totals, ordered-set roots and partition/range coverage;
- source cursor/checkpoint before and after export, where supported;
- export tool, build digest, operator and acquisition environment;
- known gaps, inaccessible partitions, tombstones, retention limits and residual unknowns;
- digest of every package/chunk and the complete ordered package set;
- destination identity and expected import policy version.

A signed manifest plus a Merkle root proves consistency of the committed set only if the set's enumeration is itself complete and its source snapshot is authentic. It cannot prove that the source query omitted no objects, that an unlisted source system does not exist, or that a compromised administrator did not hide a partition.

### 4.1 Inventory-of-inventories

Closure assurance MUST start from an explicit inventory-of-inventories, not merely from the objects returned by one API. Reconcile, where applicable:
- application registries and authoritative object catalogs;
- database catalogs, schemas, partitions, change logs and tombstones;
- object-store buckets, versions, retention/legal-hold inventories and replication targets;
- identity directories, federation relationships, SCIM provisioning and privileged-role stores;
- source repositories, forks/mirrors, release registries and package/dependency registries;
- build systems, artifact stores, deployment controllers and runtime inventories;
- backup catalogs, snapshots, restore points and disaster-recovery replicas;
- audit, transparency, witness and external evidence-retention systems;
- tenant/domain ownership records and cross-system integration registries.

For each inventory source, record its authority, control plane, snapshot method, completeness guarantee, retention window and compromise exposure. Independent reconciliation is required across materially different control planes. If all inventories derive from the same compromised control plane, their agreement is not independent evidence.

### 4.2 Closure assurance levels

Use explicit bounded levels:
- **ELC-MACHINE-BOUNDED:** fixed authenticated snapshots, complete query/range semantics, independently verified ordered-set/range proofs, and independent inventory reconciliation for the declared boundary.
- **ELC-ATTESTED-BOUNDED:** a named source authority attests to query and inventory completeness, with independent review; source completeness still rests on that authority.
- **ELC-PARTIAL:** some partitions, classes, retention windows or transitive dependencies are inaccessible or not independently reconciled.
- **ELC-OPEN:** inventory authority, selector semantics, snapshot, or completeness cannot be established.

No level proves completeness outside its declared system boundary. Even ELC-MACHINE-BOUNDED means machine-verifiable completeness relative to specified authenticated inventories and query semantics, not proof that the organization has discovered every system that exists. U3/U4 MUST NOT rely on ELC-PARTIAL or ELC-OPEN for claims whose validity depends on omitted history or dependencies.

## 5. Migration pipeline and quarantine boundary

The required lifecycle is:

`SOURCE_FROZEN → EXPORT_PREPARED → EXPORT_SEALED → IMPORT_QUARANTINED → LINEAGE_RECONCILED → CLAIM_REVALIDATED / RE_DERIVATION_REQUIRED → SCOPED_ACTIVATION`

Failure and uncertainty states include:
- EXPORT_INCOMPLETE
- SOURCE_SNAPSHOT_UNVERIFIABLE
- PACKAGE_INTEGRITY_FAILED
- IMPORT_REPLAY_DETECTED
- LINEAGE_GAP
- AUTHORITY_UNRESOLVED
- DEPENDENCY_CLOSURE_OPEN
- TIME_ORDER_AMBIGUOUS
- VALIDATION_DIVERGENCE
- REVALIDATION_REJECTED
- QUARANTINED_PERMANENTLY

Rules:
1. Source freeze and export use a fixed source snapshot or explicitly bounded multi-snapshot protocol; do not imply a global snapshot where none exists.
2. Each package is content-addressed, bound to the EM digest, and transferred over an authenticated channel whose trust is independently assessed.
3. Import writes only to a quarantine namespace with no implicit ACL grants, active aliases, dispatch rights, or current-authority indexes.
4. Import is idempotent on `(campaign_id, package_digest, destination_generation)`; replay into a different campaign or generation requires explicit reconciliation.
5. Partial import is recorded per partition/chunk. A successful subset never upgrades the whole campaign to complete.
6. Destination parsing/normalization creates new derived objects with transformation provenance; original bytes remain immutable.
7. Activation requires a separate signed activation manifest referencing exact source/destination digests, lineage closure, validation reports, scope, use tier and expiry.
8. No worker, cache, search index or model context may treat quarantined content as current trusted evidence merely because it is retrievable.

## 6. Taint propagation and typed impact

A compromised dependency taints only the claims and properties that depend on it, but the dependency closure must be complete before narrowing the blast radius.

Examples:
- compromised IdP: signer identity/role/approval assertions are affected; raw scientific observations are not automatically false;
- compromised builder/compiler: validator outputs and artifacts produced through that build path are affected; source observations are not automatically false;
- compromised time authority: chronology and freshness claims may become uncertain; content bytes are not automatically altered;
- compromised object-store administrator: integrity, completeness, deletion and rollback claims for stored evidence are affected; independent external copies may remain usable after validation;
- compromised source dataset lineage: downstream estimates, identification claims and decisions depending on it require re-evaluation; unrelated datasets need not be globally invalidated.

Each taint edge MUST declare the affected property set, temporal scope, resource scope and propagation rule version. A blanket global REVOKED state is prohibited. Conversely, an incomplete dependency graph cannot justify a narrow impact claim.

Use distinct impact outcomes:
- HARD_INVALIDATE
- REVALIDATE_REQUIRED
- RE_DERIVE_REQUIRED
- CHRONOLOGY_UNKNOWN
- AUTHORITY_UNRESOLVED
- SCOPE_NARROWED
- HISTORICAL_ONLY
- DIAGNOSTIC_ONLY

## 7. Historical evidence versus current authorization

Migration MUST NOT carry forward:
- old grants, ACL decisions or role assignments;
- approvals, admission permits, dispatch permits or cached ALLOW decisions;
- old validator trust, root trust, provider-route permission or break-glass capability;
- old "current" status, freshness claims or policy applicability.

These may be retained as historical evidence with explicit status and provenance. Any new consequential use requires current authority, current scope and current epoch evaluation under the new trust generation.

A historical signature may remain useful as evidence that a key asserted a statement, but its authority and time validity must be separately adjudicated against the compromise interval. Where chronology is uncertain, do not infer that the signature predates compromise.

## 8. Claim-specific revalidation and re-derivation

For each Claim Revision, construct a dependency closure from:
- source data and extraction query;
- labels, measurement models and mapping versions;
- causal graph and graph uncertainty set;
- estimand, effect scale and target population;
- intervention protocol and treatment-version mapping;
- formula AST, proof steps and software implementation;
- snapshot closure certificate and time/selection assumptions;
- validator and build generations;
- authority, trust and governance evidence.

Then classify:
- **REVALIDATE_AS_IS:** all material dependencies are intact and compatible under the new trust generation; create a new validation report, not a mutable rewrite.
- **RE_DERIVE:** source data remain admissible but a compromised validator, mapping, code path or assumption requires recomputation into a new Claim Revision.
- **PARTIAL_IDENTIFICATION_ONLY:** missing or compromised information widens the identified set; preserve the widened set rather than substituting a point estimate.
- **HISTORICAL_ONLY:** useful for audit but not current inference or action.
- **REJECTED:** evidence or assumptions fail the claim's required conditions.
- **UNKNOWN:** missing dependency or ambiguous chronology prevents adjudication.

A revalidated claim is a new immutable revision bound to new evidence and trust generations. Never edit the old revision in place or retroactively rewrite its provenance.

## 9. Cross-plane certificate binding

The migration evidence package MUST bind:
- RCM and CDI identifiers/digests;
- EM digest and ELC level;
- contamination closure graph digest and inventory-of-inventories version;
- source snapshots, per-partition coverage and package roots;
- destination generation and quarantine namespace;
- transformation tool/build/policy digests;
- lineage graph digest and unresolved edge set;
- claim-specific validation/re-derivation reports;
- time interval and chronology evidence;
- independent verifier identities/builds and their failure-domain analysis;
- EFA coverage/barrier receipts;
- activation scope, use tier, validity and review trigger.

Certificate signatures establish who signed which package under a stated key. They do not prove inventory completeness, source truth or independence unless the corresponding claims are independently verified.

## 10. Adversarial acceptance scenarios (not executed)

1. Export has a valid Merkle root but omits an entire source bucket: inventory reconciliation detects the missing inventory or closure remains OPEN.
2. Source API returns all rows but hides tombstoned versions: retention/tombstone inventory mismatch blocks completeness.
3. Two inventory systems agree because both are populated by the same compromised control plane: they count as one dependency domain.
4. Export is replayed into a new recovery campaign: campaign nonce/generation binding rejects silent reuse.
5. Import succeeds for 9 of 10 partitions: campaign remains partial; omitted partition is explicit.
6. File digest matches but issuer key was compromised: byte integrity passes, origin/authority remains unresolved.
7. Signature validates but signer role depended on compromised IdP: authority fails pending re-proof.
8. A timestamp lies inside an uncertain compromise interval: chronology remains ambiguous.
9. New search index exposes quarantined objects as current evidence: activation boundary violation.
10. A copied ALLOW cache entry survives migration: destination rejects it as non-authoritative historical state.
11. Source and destination object IDs match but generations differ: mapping is not identity equivalence.
12. Transformation normalizes records and drops unknown fields: original bytes remain preserved and transformation is flagged for review.
13. Old causal estimate depends on compromised validator but clean source data: RE_DERIVE creates a new revision; old report remains historical.
14. Missing measurement mapping widens the estimand's identified set: partial identification is retained, not collapsed to a point.
15. A dependency graph is complete only for one cloud account while cross-tenant integrations are omitted: scope cannot be described as global.
16. External backup exists but shares the same admin and deletion credentials: it is not independent preservation evidence.
17. Validator A and B share one vulnerable parser: independence is downgraded and disagreement is not majority-resolved.
18. Export package is intact but source snapshot was not frozen: source consistency remains unverifiable.
19. An object was created before the alleged compromise but its time interval overlaps the boundary: classify chronology UNKNOWN.
20. A destination operator tries to reactivate an object by editing its status field: only the signed activation manifest and policy gate can change its use status.
21. An imported policy contains a broader scope than the RCM: reject activation and require a new RCM/approval.
22. A source authority cannot enumerate inaccessible partitions: report ELC-PARTIAL/OPEN, never "zero missing objects".
23. A historical provider receipt is imported: it proves only the recorded historical interaction under its original evidence status, not a new provider action or current permission.
24. A new root signs the old evidence bundle without independent revalidation: no trust upgrade occurs.

## 11. Owner decisions

- Which systems constitute the authoritative inventory-of-inventories for each tenant/domain?
- Which independent evidence source can detect hidden partitions, tombstones, forks and unregistered integrations?
- What retention and export completeness guarantees are contractually available from each source?
- Which object classes may be revalidated as-is, and which require mandatory re-derivation?
- What ELC level is required for U0-U4 and for each claim class?
- Who owns quarantine namespace isolation and the only activation path?
- Which transformation formats are permitted, and how are lossy transformations handled?
- What external retention/witness system remains independent of primary storage and cloud administration?
- What is the approved process for permanently quarantining evidence whose lineage cannot be closed?

No source inventory, ELC threshold, retention period or owner is selected here. These are explicit owner decisions.

## 12. Normative relationship

- Clean-Room Trust Reconstitution defines the campaign, bootstrap, new generations and scoped recovery gates. This document specializes evidence/data/policy migration and claim lineage; it does not replace RCM, RAQ, TWQ or EFA.
- Common-Dependency Compromise defines CDI and common-mode taint sources. This document defines how their impact propagates through migrated evidence.
- Enforcement Completeness governs impact enumeration and barrier coverage. An export manifest does not substitute for ICP or EFA receipts.
- Cross-Source Snapshot Closure governs scientific source snapshot compatibility. A migration snapshot is not automatically a causal-time-compatible SCC.
- Evidence Lifecycle/OGM governance continues to govern Claim/Revision/Run/Handle identity, ACL rechecks, dependency invalidation and materialization boundaries.
- Decision Risk Policy governs whether a revalidated Claim Revision is adequate for a use tier. Migration success never implies decision approval or execution authorization.
- All certificates are evidence records, not bearer permissions or direct dispatch permits.

## 13. Research references and limits

- NIST SP 800-204D, Strategies for the Integration of Software Supply Chain Security in DevSecOps CI/CD Pipelines: trust must be re-established across inputs, outputs, repositories and handoffs throughout the pipeline; attestations do not automatically make artifact managers trustworthy. https://csrc.nist.gov/pubs/sp/800/204/d/final
- in-toto specification and verification documentation: signed layouts, functionary link metadata, material/product rules and threshold verification provide a structured way to describe and verify supply-chain steps; verification still depends on trusted layout keys, declared steps and key/authority policy. https://github.com/in-toto/specification/blob/master/in-toto-spec.md https://in-toto.readthedocs.io/en/latest/command-line-tools/in-toto-verify.html
- TUF specification: version, expiration, snapshot and consistent-snapshot metadata help detect rollback, freeze and mix-and-match attacks; they do not prove that an organization's inventory of all source systems is complete. https://github.com/theupdateframework/specification/blob/master/tuf-spec.md
- NIST SP 800-57 and the Clean-Room Trust Reconstitution references remain applicable to compromise handling, key lifecycle and historical evidence preservation.

These sources support component-level controls only. They do not prove ADGI's future inventory completeness, migration correctness, independence or implementation.

---
**Freeze:** Research-only. No code, tests, CI, PR, merge or deployment.

## 14. Late events after migration

Initial migration closure does not end lineage obligations. The [Cross-Generation Revocation, Late Evidence and Lineage Continuity Contract v1](causal-transportability-cross-generation-revocation-late-evidence-lineage-v1.md) governs late compromise evidence, source corrections, authority/route revocations, privacy erasure, retention expiry and revision supersession after scoped recovery. Retired-generation events are evidence candidates only; current-generation bridge policy must validate historical issuer authority, chronology, sequence continuity and impact closure. Deletion tombstones and scientific impact propagation are separate DAGs. Restores must replay authenticated tombstones before activation; incomplete tombstone history means quarantine. Historical revisions remain immutable.


Cross-source lineage and quarantine are complemented by the [Cross-Authority Conflict Resolution and Evidence Reconciliation Contract v1](causal-transportability-cross-authority-conflict-resolution-and-evidence-reconciliation-v1.md). Migration closure alone does not resolve concurrent authority claims or scientific disagreement; the new contract requires scope-partitioned conflict records, typed dependency/independence analysis and claim-specific reconciliation.


## 18. Long-term preservation and erasure-aware lineage

The [Long-Term Proof Preservation, Cryptographic Agility and Erasure Contract v1](causal-transportability-long-term-proof-preservation-crypto-agility-and-erasure-v1.md) adds EPM/ARR/HVD records for long-term validation and explicitly separates original payload, linkable metadata, tombstones, validation material and archive envelopes. Deletion may make scientific reproduction unavailable; historical Claim records must be downgraded honestly rather than retaining payload solely for reproducibility.


## Related research update — custody receipts and cross-system evidence lineage

The [End-to-End Evidence Custody, Receipts, Cross-System Consistency and Audit](causal-transportability-end-to-end-evidence-custody-receipts-cross-system-consistency-and-audit-v1.md) specification defines stage-level ETM/ESR/EHR, reconciliation CSRR, closure ECCP, audit checkpoints and custody exception records. Every transformation is a first-class derived object with exact parent EOIs, build/config/schema, loss semantics, output digest and residual unknowns. Custody continuity proves only the declared chain, not source truth or real-world inventory completeness.

## Related research update — evidence-chain incident recovery

See [Evidence Chain Incident Containment, Reconstruction and Historical Re-Appraisal](causal-transportability-evidence-chain-incident-containment-reconstruction-and-historical-reappraisal-v1.md). ECIM/EQD/RBM/ECRR/HERR/RAC specialize incident orchestration, scoped quarantine, reconstruction and historical re-appraisal. Typed lineage taint and Claim-specific recovery remain authoritative; original evidence and prior appraisal records are never overwritten.