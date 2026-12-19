# Clean-Room Trust Reconstitution and Contamination-Free Bootstrap Protocol v1

**Status:** Research-only normative proposal. Not implemented, tested or security-certified.
**Branch:** chatgpt/causal-transportability-spec-20261219
**Depends on:** Independent Trust Recovery and Root Compromise Protocol v1; Recovery Quorum/Collusion/Witness Intersection v1; Common-Dependency Compromise: Identity, Build and Time Trust Contract v1; Enforcement Completeness/Recovery/Blast-Radius Contract v1; Epoch Snapshot Protocol v1.
**Purpose:** Define how ADGI can re-establish identity, software, verifier, time and governance trust after a shared dependency compromise without silently inheriting the compromised dependency's state or authority.

## 1. Core decision

Replacing a compromised provider is not trust recovery. A replacement is trustworthy only to the extent that its initial state, operators, bootstrap credentials, software, dependencies, time basis and authorization lineage are independently established.

This protocol distinguishes:
- **Containment:** prevent the suspect trust domain from authorizing new consequential use.
- **Reconstruction:** create replacement components from independently established inputs.
- **Reconciliation:** map old identities, artifacts, checkpoints and claims to new generations without silently importing trust.
- **Revalidation:** independently assess each old assertion under the new trust basis.
- **Scoped reactivation:** permit only the explicitly revalidated scope and generation.

A clean-room claim is not a single Boolean. It is a typed, scoped, time-bounded assurance package. If the bootstrap authority, source inputs or dependency closure cannot be independently established, the correct state is UNKNOWN/QUARANTINED, not "clean by replacement".

## 2. Trust reconstitution object model

### 2.1 Reconstitution Manifest (RCM)

Every recovery campaign MUST have an immutable RCM binding:
- incident ID, CDI IDs and affected trust domains;
- recovery campaign ID, one-time nonce and monotonic recovery epoch;
- declared compromise interval(s), including UNKNOWN bounds;
- old and replacement component identities, generations and digests;
- canonical dependency-closure graph digest and inventory version;
- contamination propagation policy version and scope;
- independent bootstrap anchors and their provenance;
- identity, build, validator, time and governance evidence package references;
- reconstruction actions, operators, tool versions and execution evidence;
- unresolved dependencies, exclusions and uncertainty;
- required RAQ, Governance Authority, TWQ and EFA receipts;
- allowed reactivation scope, use tier and expiry/review condition.

The RCM is immutable once any approval signature is collected. Any change to scope, trust root, dependency closure, evidence, partition coverage or permitted use creates a new RCM revision and invalidates approvals over the previous digest.

### 2.2 Trust Generation

Every reconstructed plane receives a new trust generation. Generation numbers are scoped to an authority and must not be compared across unrelated authorities.

A replacement generation binds:
- predecessor generation(s), even when predecessor is explicitly untrusted;
- new root/identity/build/time anchor digest;
- bootstrap evidence digest;
- dependency closure digest;
- activation checkpoint and recovery epoch;
- issuing authority and policy version.

A new generation is not automatically more trustworthy than its predecessor. It is merely a new identity until its evidence is independently validated.

### 2.3 Contamination graph and closure

Construct a typed directed graph whose nodes include people, identity providers, role stores, keys, authenticators, devices, operating systems, source repositories, build systems, compilers, dependencies, registries, release systems, validators, time sources, DNS/network, cloud control planes, backups, logs, witnesses and governance authorities.

Edges represent authentication/federation, authorization/role provisioning, signing/key custody, build/dependency consumption, deployment/configuration, time synchronization, storage/backup/restore, monitoring/evidence collection, and legal/organizational control.

For each compromised node, compute its transitive dependent closure under typed propagation rules. A node is not "clean" merely because it was not directly compromised; it must either be shown independent of affected paths or revalidated.

Closure proof must state:
- graph snapshot and schema version;
- enumeration method and source snapshots;
- included/excluded node classes;
- query/selector and traversal semantics;
- count and authenticated ordered-set/root;
- pagination/range completion;
- independent verifier identity/build;
- residual unknown nodes and edges.

An incomplete graph produces CONTAMINATION_CLOSURE_OPEN. No amount of signatures can convert missing dependency inventory into proof of absence.

## 3. Bootstrap root and constitutional boundary

### 3.1 Pre-established recovery anchors

The bootstrap trust basis must be established before the incident and kept outside the operational trust domains it may need to replace. At minimum distinguish:
- Recovery Authority anchors and custody;
- Governance legitimacy/appointment evidence;
- independent transparency witness policy and checkpoints;
- offline/out-of-band client bootstrap material;
- EFA enforcement authority and partition receipts.

The recovery anchor must not be learned from the compromised Operational Trust Root, IdP, CI pipeline, cloud account or online package registry.

### 3.2 No self-authenticating clean-room claim

A recovery statement signed by a new key does not prove that the new key is legitimate. A new validator does not prove its own correctness. A new IdP does not prove its own operator identities. A new time server cannot establish its own absolute-time origin.

The bootstrap chain therefore requires independent evidence for:
1. who is authorized to establish the replacement trust basis;
2. how those people and roles were independently identified;
3. how the replacement software and configuration were produced;
4. how initial state and checkpoints were anchored;
5. how clients receive and pin the replacement trust material.

If all pre-established independent recovery anchors are lost or captured, ADGI cannot autonomously decide who is the legitimate authority. Remain quarantined pending external governance/bootstrap. This is a hard boundary, not a missing automation feature.

### 3.3 Bootstrap ceremony

The ceremony must:
- be convened under the pre-incident governance policy or an independently authenticated external successor process;
- verify each participant through an identity channel outside the suspect IdP/federation;
- bind every approval to one canonical RCM digest and one-time nonce;
- display scope and consequences in an independently trusted interface;
- collect RAQ authorization, governance legitimacy attestation and TWQ checkpoint evidence separately;
- commit EFA containment/recovery barriers before activating new trust;
- publish a client-verifiable bootstrap package over at least one independently authenticated out-of-band channel;
- preserve full ceremony evidence and dissent.

No operator may both alter quorum membership/policy and approve the resulting recovery under the same transaction. No recovery participant may approve their own appointment or validate their own sole evidence.

## 4. Identity-plane reconstitution

### 4.1 Do not import compromised identity state as authority

A replacement IdP must not blindly import existing administrator accounts or group membership, SCIM-provisioned roles from the suspect directory, recovery destinations whose control was not re-established, existing refresh tokens/sessions or device trust assertions, or delegated federation trust from the compromised issuer.

Old directory records may be retained as evidence, but are not authoritative membership proof.

### 4.2 Re-establish principal and role separately

For each RA, governance, witness, EFA, source-authority and build operator:
1. resolve the real-world principal using independent identity proofing appropriate to role risk;
2. verify control of a newly bound authenticator/key using a separately trusted ceremony;
3. re-establish role appointment from an independent governance record and current conflict-of-interest review;
4. assign least-privilege, transaction-specific capability with explicit scope, effect, quorum contribution and expiry;
5. notify the principal through independently verified channels;
6. revoke old sessions/tokens and record old/new principal mapping as an evidence relation, not automatic equivalence.

A prior identity proofing record may be reused only if its issuer, evidence store, operators, capture devices, time basis and retention path are outside the compromise closure and its assurance is still valid. Otherwise repeat proofing.

### 4.3 Identity reconciliation states

Use distinct per-principal states:
- IDENTITY_REPROOFED
- ROLE_REAPPOINTED
- CREDENTIAL_REBOUND
- IDENTITY_PARTIAL
- IDENTITY_UNRESOLVED
- IDENTITY_DISPUTED

Only the conjunction of required identity, role, credential and transaction-capability checks authorizes a signer for the specified ceremony. None is a global claim about the person outside that scope.

## 5. Source, build and validator reconstitution

### 5.1 Source integrity precedes reproducible build

A build is not clean if its source commit, repository administrator, review approvals, dependency lockfiles, release tags or specification were controlled by the compromised domain.

Before building:
- identify a last-known-good source snapshot using evidence independent of the compromised repository control plane;
- preserve commit/tree digests, signed review records, issue/change history and external mirrors;
- inspect the compromise interval for unauthorized source, workflow, branch protection, dependency and release changes;
- independently review security-critical changes and build scripts;
- freeze exact source, spec, toolchain and dependency snapshots in the RCM.

If no independently authenticated source snapshot exists, mark SOURCE_BASELINE_UNKNOWN; do not claim clean rebuild.

### 5.2 Builder bootstrap

A replacement builder must have an independently established hardware/software/control-plane root, operators, signing key, network policy, dependency mirror and provenance service. Its builder identity must identify the transitive trust base actually relied upon, not merely a product name.

Build inputs must be content-addressed and pinned. Disable unreviewed network fetches during hermetic builds or record and verify every fetched input. A provenance statement is accepted only from a signer-builder pair explicitly authorized by policy.

### 5.3 Independent reconstruction strategies

For high-impact validators and recovery tools, require more than a second CI project:
- independently administered build platforms with distinct control planes and operators;
- independently acquired or verified source/dependency snapshots;
- diverse toolchains or independent compiler verification where feasible;
- reproducible output comparison;
- separate semantic/code review against the normative specification;
- adversarial test corpus and differential behavior review;
- deployment digest verification at the runtime boundary.

Reproducible output equality is evidence of build agreement, not source correctness. If two builds share the same source, compiler, dependency registry, build template or administrator, disclose that common dependency. Where compiler trust is itself in scope, consider diverse double compilation or a separately implemented verification path; document assumptions and limitations rather than treating a technique name as proof.

### 5.4 Validator independence

A validator used to verify another validator's provenance or recovery evidence must not inherit the same unexamined trust path. Record verifier source, build, configuration, policy bundle, runtime environment and operator. Independent validation requires separation across the failure domains relevant to the specific claim.

Disagreement between validators produces VALIDATION_DIVERGENCE; it is not resolved by simple majority if implementations share dependencies or interpret the same specification ambiguously.

### 5.5 Software reconstitution states

- SOURCE_BASELINE_VERIFIED
- BUILD_INPUTS_CLOSED
- BUILDER_RECONSTITUTED
- ARTIFACT_REPRODUCED
- INDEPENDENT_VALIDATION_PASSED
- VALIDATION_DIVERGENCE
- BUILD_CLOSURE_PARTIAL
- SOURCE_BASELINE_UNKNOWN
- BUILDER_TRUST_UNKNOWN

These are evidence milestones, not one linear status that can be asserted without their individual proof objects.

## 6. Time and chronology reconstitution

### 6.1 No fabricated absolute origin

If the former time authority is compromised, a replacement time service cannot simply declare its current timestamp to be the true historical origin. Establish a new time generation with source identities and independent ownership, protocol and key generation, measured offset and uncertainty, holdover/drift characteristics, independent hardware or external reference where available, nonce-bound time responses, witnessed checkpoint linkage, and activation ceremony/out-of-band publication.

A new time generation supports future bounded chronology. It does not retroactively repair ambiguous old event times.

### 6.2 Interval chronology

For every relevant old event, preserve original time evidence and classify:
- ORDER_ESTABLISHED
- TIME_INTERVAL_BOUNDED
- ORDER_AMBIGUOUS
- TIME_EVIDENCE_COMPROMISED
- TIME_UNVERIFIABLE

When old compromise intervals overlap an event's uncertainty interval, classify it as uncertain; do not select a convenient timestamp or infer pre-compromise validity.

### 6.3 Relative order can survive loss of UTC

Authenticated append-only sequence and independently witnessed checkpoints may preserve relative ordering even if UTC time is uncertain. This is not equivalent to knowing the event's absolute time. Preserve separate fields for source sequence, EFA sequence, witness checkpoint, monotonic clock domain and wall-clock interval.

Freshness after reconstitution requires new nonce-bound evidence and independently observed checkpoint progression. A new clock's current response cannot prove that a stale checkpoint was never frozen before bootstrap.

## 7. Data, policy and state reconciliation

### 7.1 Preserve old state as evidence, not authority

Do not overwrite old identity directories, build artifacts, trust roots, logs, checkpoint roots, role assignments or policy versions. Preserve immutable copies and classify each item:
- accepted as historical evidence only;
- revalidated under new trust generation;
- invalidated within a proven compromise scope;
- uncertain due to overlapping compromise interval;
- unverifiable due to missing provenance/closure.

### 7.2 Explicit mapping, no implicit migration

Every old-to-new mapping states old object ID/generation/digest, new object ID/generation/digest, mapping relation/reason, evidence for equivalence or non-equivalence, scope/effective boundary/reviewer, and whether mapping is informational, operational or authorization-relevant.

Never carry old grants, approvals, signer roles, validator trust or ALLOW decisions forward merely because an identifier matches.

### 7.3 Re-evaluate dependent artifacts

Recompute all artifacts whose dependency closure intersects affected components: SCC, ICP, ABR, ASC, recovery certificates, approval records, decision outputs and provider dispatch eligibility. Do not mutate historical revisions; issue new revisions with new provenance and trust generation.

## 8. Activation gates and partial recovery

A trust plane may be activated only when its required evidence package is complete for the declared scope. Overall recovery is a conjunction, not an average.

Required gates:
1. containment coverage and unresolved partitions are explicit;
2. contamination graph closure is independently verified to required assurance;
3. bootstrap anchors and governance legitimacy are independently established;
4. identity and role reconstitution passes for all required signers;
5. source and build input closure is verified;
6. validator independence and runtime artifact identity are verified;
7. time generation and chronology bounds meet policy;
8. old/new state mappings are explicit and no old grant is implicitly inherited;
9. clients have reconciled and pinned the new trust generation;
10. EFA barrier resolution is committed through existing BRD protocol;
11. use-tier-specific independent review and monitoring are active.

Possible campaign outcomes:
- CONTAINED
- RECONSTITUTION_IN_PROGRESS
- RECOVERY_PARTIAL
- RECOVERED_SCOPED
- RECOVERY_BLOCKED_EXTERNAL_BOOTSTRAP
- RECOVERY_ABORTED

No state implies global trust recovery. RECOVERED_SCOPED enumerates exact tenant/domain/resource, component generations, use tiers, validity window and residual unknowns.

## 9. Required certificates and evidence package

A recovery campaign produces distinct signed artifacts:
- ReconstitutionManifest (RCM);
- ContaminationClosureCertificate (CCC);
- IdentityReconstitutionReport (IRR);
- SourceAndBuildReconstitutionReport (SBRR);
- IndependentValidatorReport (IVR);
- TimeGenerationAndChronologyReport (TGCR);
- StateReconciliationManifest (SRM);
- ClientTrustPinningReceipt (CTPR);
- EFARecoveryCoverageReceipt (EFA-RCR);
- ScopedRecoveryAuthorizationCertificate (SRAC).

Each artifact binds issuer authority/generation, signer capability, canonical content digest, nonce, policy version, dependency closure digest, evidence references, scope, validity and revocation/expiry semantics. A certificate signature does not make its claims true; each verifier checks issuer authority, dependency trust, build identity and claim-specific evidence.

## 10. Adversarial acceptance scenarios (not executed)

1. New IdP imports all old admin groups: import is rejected as authority; roles require independent reappointment.
2. New IdP uses same compromised federation root: identity generation remains untrusted.
3. Human identity is reproved but governance role is not: person cannot sign as RA.
4. New key is bound using compromised endpoint management: credential binding remains unresolved.
5. Old refresh token survives password reset: old session generation is rejected.
6. Source repository has clean-looking latest commit but compromised branch-protection admin: source baseline remains UNKNOWN pending independent review.
7. Two independent builds consume the same malicious source snapshot: reproducibility passes but source integrity gate fails.
8. Two builders use separate accounts but same compromised compiler image: builder independence fails.
9. Diverse compilers produce different outputs: VALIDATION_DIVERGENCE, no majority auto-approval.
10. Provenance is validly signed by a builder compromised during the interval: provenance retained as historical claim, artifact quarantined.
11. Replacement validator verifies its own signature chain only: no independent validation credit.
12. New time service has no independently anchored initial reference: absolute time generation remains untrusted.
13. Old event interval overlaps key compromise interval: historical signature classified uncertain.
14. New time source disagrees with independent hardware reference: TIME_SOURCE_CONFLICT, no precise chronology claim.
15. Old checkpoint sequence is monotonic but frozen: freshness challenge/witness progression fails.
16. Dependency graph excludes a package registry administrator: closure proof fails.
17. Recovery Authority is valid but Governance Authority appointment depends on compromised IdP: campaign blocked.
18. Witnesses sign checkpoint but share compromised DNS and one cloud admin: witness independence is downgraded.
19. EFA is partially fenced: campaign reports RECOVERY_PARTIAL, never global recovered.
20. Client misses new trust pinning package: client remains quarantined from new-generation use.
21. RCM scope changes after approval: previous approvals are invalidated; new RCM digest required.
22. Recovery manifest has unknown build or time dependencies: no U3/U4 scoped activation.
23. All independent recovery anchors are compromised: wait for external bootstrap; no self-recovery claim.
24. Old ALLOW/grant is copied into replacement policy store: denied unless independently reauthorized.
25. New validator is clean but deployed by compromised release controller: runtime generation remains untrusted.
26. A historical log is preserved but not revalidated: it is historical evidence only, not current authorization input.

## 11. Owner decisions

- What pre-incident external/constitutional bootstrap authority is recognized if RA and Governance are both compromised?
- Which identity-proofing methods and independent channels are approved for RA, governance and witness operators?
- What source snapshot and review evidence qualify as last-known-good after repository-control compromise?
- Which verifier classes require diverse double compilation, reproducible builds or independently implemented validators?
- What time-source quorum, uncertainty bounds and hardware reference are required by use tier?
- What dependency closure assurance is mandatory before scoped recovery?
- Which scopes may be reactivated independently, and which require tenant-wide containment?
- Who owns the RCM schema, dependency graph and certificate verification policy?
- What evidence-retention and client trust-pin distribution channels survive compromise of the primary cloud and network control plane?

These decisions require named owners and operational evidence. This proposal selects no provider, threshold or production configuration.

## 12. Normative relationship to prior specifications

- This document specializes emergency re-root; it does not replace RAQ/TWQ/EFA separation or the external-bootstrap boundary.
- The common-dependency contract supplies CDI, dependency graph and identity/build/time compromise propagation. This document defines reconstruction after CDI containment.
- The enforcement-completeness contract still governs impact closure, EFA barriers, partial partition coverage and BRD; reconstitution cannot clear a barrier on its own.
- The snapshot-closure contract still governs SCC and source evidence compatibility; new trust roots do not make old scientific evidence current or valid.
- Decision-risk policy still governs whether RECOVERED_SCOPED evidence is sufficient for a use tier. Human approval cannot override a missing hard gate.
- No certificate in this document is a bearer permission or direct dispatch authorization.

## 13. Research references and limits

- NIST SP 800-63A-4 (July 2025): identity proofing and enrollment assurance levels. https://csrc.nist.gov/pubs/sp/800/63/A/4/final
- NIST SP 800-63B-4 (July 2025): authenticator lifecycle and account recovery; recovery is security-sensitive, not routine authentication. https://pages.nist.gov/800-63-4/sp800-63b.html
- SLSA Provenance v1.0: builder identity represents the transitive trusted build platform; provenance records build inputs/process but does not independently prove source correctness. https://slsa.dev/spec/v1.0/provenance
- SLSA FAQ: verified reproducible builds require genuinely independent builders and do not address source/dependency/distribution threats. https://slsa.dev/spec/draft/faq
- RFC 10049 Roughtime: nonce-bound responses and multi-server inconsistency evidence; it does not define the external governance needed to impeach a server. https://www.rfc-editor.org/rfc/rfc10049.html
- RFC 8915 NTS: authenticated NTP transport; time-source correctness and independence remain separate assumptions. https://www.rfc-editor.org/rfc/rfc8915.html
- RFC 3161: timestamp tokens assert proof-of-existence under a TSA policy; they do not prove event actual occurrence time or TSA independence. https://datatracker.ietf.org/doc/rfc3161/

These references motivate design constraints; they do not certify ADGI's proposed recovery protocol or implementation.

---
**Freeze:** Research-only. No code, tests, CI, PR, merge or deployment.

## 14. Evidence migration and quarantine closure

The RCM and contamination-closure protocol establish the recovery campaign, but they do not fully specify how historical data, policy, identity, software and causal-evidence objects cross into the replacement environment without inheriting authority. The [Evidence Lineage, Migration Quarantine and Closure Proof Contract v1](causal-transportability-evidence-lineage-migration-quarantine-closure-v1.md) is the normative specialization for export manifests, inventory-of-inventories, bounded closure assurance, quarantine-only import, typed taint propagation, claim-specific revalidation/re-derivation and signed scoped activation.

Key precedence:
- A clean destination, matching digest or valid signature never upgrades source authority or epistemic validity.
- Imported objects enter quarantine; old grants, approvals, ALLOW caches, role assignments and freshness claims are historical only.
- Closure is bounded to authenticated inventories and declared query semantics. Missing inventories or partitions remain OPEN/PARTIAL, not zero omissions.
- A claim revalidated under the new trust basis receives a new immutable revision; old provenance is never overwritten.
- Migration completion does not satisfy SCC, Decision Policy, Admission, Dispatch or EFA requirements.


## 20. Attestation evidence in clean-room reconstitution

The [Remote Attestation Trust-Chain and Measurement-Coverage Contract v1](causal-transportability-remote-attestation-trust-chain-and-measurement-coverage-v1.md) requires imported RAE, Endorsements, Reference Value Packages, Appraisal Policies and Attestation Results from a compromised trust domain to remain quarantined until their lineage and dependency closure are reconciled. A clean verifier or destination does not make imported attestation evidence clean.


## Related research update — evidence-chain incident recovery

See [Evidence Chain Incident Containment, Reconstruction and Historical Re-Appraisal](causal-transportability-evidence-chain-incident-containment-reconstruction-and-historical-reappraisal-v1.md). Clean-room rebuild is only one recovery phase: imported objects remain quarantined, retain source lineage, and require per-object re-appraisal. CRR binds the clean environment and independent bootstrap; it does not certify imported evidence.