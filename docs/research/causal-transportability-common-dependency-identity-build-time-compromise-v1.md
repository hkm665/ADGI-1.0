# Common-Dependency Compromise: Identity, Build and Time Trust Contract v1

**Status:** Research-only proposal. No production identity, build, time, attestation or recovery infrastructure is configured or certified.
**Branch:** chatgpt/causal-transportability-spec-20261219
**Depends on:** Independent Trust Recovery and Root Compromise Protocol v1; Recovery Quorum/Collusion/Witness Intersection v1; Cross-Source Snapshot Closure v1; Typed Authority Event Enforcement v1.
**Purpose:** Prevent nominally independent recovery authorities, witnesses and validators from sharing a hidden dependency whose compromise can forge identity, build malicious verifiers, or rewrite apparent event chronology.

## 1. Executive conclusion

Distinct keys, people, organizations or cloud accounts do not by themselves establish independence. A quorum can be captured through a shared identity provider (IdP), privileged-access platform, endpoint-management plane, build/release service, package registry, time source, DNS/control plane, or backup/restore authority.

Three distinctions are mandatory:

1. **Identity assertion is not authorization.** An IdP token proves only that the configured issuer made an assertion under its policy. It does not prove that the human was uncompromised, the role is authorized for this recovery, or the IdP itself was trustworthy.
2. **Build provenance is not builder trust.** Signed provenance can bind an artifact to a build process and declared inputs. It does not prove a compromised builder produced an honest artifact. A second validator built by the same compromised toolchain is not independent.
3. **Authenticated time is not true time.** Authenticated time protects a response under a protocol; it does not prove that the time authority is correct, independent or uncompromised. A timestamp proves only the proposition supported by its authority and policy.

No single "independent" badge or scalar assurance score is sufficient. Record per-dependency compromise scope, confidence and unresolved common-mode paths.

## 2. Expanded common-dependency threat model

Add these dependency classes to the quorum independence graph:

| Dependency plane | Common-mode failure examples | Potential blast radius |
|---|---|---|
| Identity/federation | Shared IdP, federation broker, SCIM, MFA recovery, device identity, directory admin | Forged principal identity, session takeover, false role membership |
| Privileged access | Shared PAM, bastion, endpoint management, cloud org admin, break-glass vault | Control of multiple signers and operators |
| Build/release | Shared CI control plane, builder image, compiler, package registry, dependency mirror, signing workflow | Malicious validators, verifiers, clients or policy bundles |
| Time/ordering | Shared NTP/NTS provider, TSA, GPS receiver, hypervisor clock, time daemon, leap-second config | False event order, misleading compromise boundary |
| Network/naming | Shared DNS, certificate issuance, routing, service mesh, proxy, CDN | Redirect to attacker service, suppress witness gossip, substitute endpoints |
| Storage/recovery | Shared backup control plane, object-lock administrator, snapshot catalog, restore orchestration | Rollback or deletion of audit/checkpoint state |
| Configuration/policy | Shared Git org admin, policy registry, feature-flag service, deployment controller | Weakened quorum, changed roots, bypassed verifier policy |
| Observability | Shared log pipeline, alert manager, monitoring credentials | Concealed compromise, false healthy status, delayed detection |

Model dependencies as typed edges and shared-control hyperedges. A shared IdP may affect every person-based role; shared CI may affect every software attestation; a shared time source may affect every timestamp comparison. Analyze minimum cut sets and correlated failures for the whole recovery transaction, not one quorum at a time.

A "different cloud account" is not necessarily independent if one organization administrator, federation tenant, billing owner, support recovery path or endpoint-management service can control both.

## 3. Identity plane: authenticate people without making the IdP the sole root

### 3.1 Separate identity, possession, role and authorization

For each recovery signer, preserve separate assertions:
- principal identity proofing and stable principal identifier;
- possession/control of the designated signing key or hardware authenticator;
- role appointment and current eligibility under a separately versioned governance policy;
- transaction-specific capability, scope, effect and expiry;
- independent approval of the exact recovery manifest digest.

A bearer session or IdP group membership must not by itself satisfy RA key authorization. MFA success is not proof against compromised IdP, endpoint, coerced operator or fraudulent recovery enrollment.

### 3.2 IdP compromise handling

If a shared IdP, federation broker, directory, SCIM provisioning or MFA recovery plane is suspected compromised:
1. identify all RA, governance, witness, EFA, build and source-authority identities whose authentication or role membership depended on it;
2. freeze new high-impact role changes and recovery ceremonies using that identity plane;
3. preserve authentication logs, token issuance records, device posture and provisioning snapshots under independent retention;
4. re-authenticate affected principals through pre-established independent proofing channels;
5. re-establish role membership from a governance snapshot not writable by the affected IdP;
6. rotate affected sessions, credentials and keys as scope requires; do not assume password changes invalidate existing long-lived credentials;
7. require fresh transaction-bound approvals for actions whose approver identity or role may have been forged.

If the IdP is unavailable but not suspected compromised, fail closed for U3/U4 unless a pre-authorized offline procedure exists. Availability pressure must not silently downgrade identity assurance.

### 3.3 Transaction-bound signer ceremony

Each signer approves a canonical digest of the complete recovery manifest, including scope, quorum policy version, new root, nonce, incident, affected partitions and validity window. The ceremony must display those exact fields through an independently trusted signing interface; signing an opaque challenge or generic "approve recovery" prompt is insufficient.

The signing interface, authenticator firmware and display path are dependencies too. For high-impact recovery, use an independently administered verification path to confirm the displayed manifest digest and transaction context. No role may amend the manifest after signatures are collected.

## 4. Build and verifier plane: provenance is necessary, not sufficient

### 4.1 Separate artifact identity from builder trust

For every verifier, validator, policy compiler, client, witness monitor and recovery tool, record:
- source repository and immutable commit/tree digest;
- build definition and all resolved dependencies;
- builder identity, isolation model and build-platform version;
- compiler, linker, base image, package manager and toolchain digests;
- build parameters, environment and external fetched inputs;
- provenance/attestation digest and signing identity;
- release authorization and deployment digest;
- reproducibility result from independently administered builders, where feasible.

SLSA provenance provides a structured way to describe where, when and how an artifact was produced and to verify declared inputs. It does not remove the need to trust the build platform; a compromised builder can produce malicious output with valid provenance under that builder's identity.

### 4.2 Independent validator rule

Two validators count as independent only if relevant failure domains are separated. Assess:
- source implementation and shared libraries;
- compiler/toolchain and base image;
- dependency registry/mirror;
- build control plane and signing service;
- policy/configuration source;
- operator/admin and deployment pipeline.

A practical assurance path is:
1. preserve immutable source and input snapshots;
2. build validator A in trusted platform A;
3. independently build validator B in separately administered platform B, ideally reproducibly;
4. compare artifact digests or perform a documented semantic equivalence check;
5. run both against a fixed adversarial corpus and same pinned inputs;
6. compare results and retain signed provenance for both;
7. require independent review for disagreement; never resolve by majority vote if both builds share an unexamined dependency.

Reproducible builds show matching artifacts under compared conditions; they do not prove source code is correct or free of a malicious specification. Semantic diversity can reduce common implementation bugs but can also create inconsistent interpretations. Preserve the exact specification/version being implemented.

### 4.3 Builder compromise response

If a builder, compiler, dependency registry or release signer is compromised:
- identify affected build generation, artifact digests, dependency closure and time interval;
- enumerate every deployed artifact and attestation produced through that path;
- quarantine affected validator and verifier outputs according to scope;
- rebuild from authenticated source/input snapshots on independent platforms;
- re-evaluate affected SCC, ICP, ABR, recovery certificates and policy decisions;
- issue new immutable revisions; do not rewrite old provenance;
- classify missing dependency closure as UNKNOWN, not clean.

A provenance statement signed by a compromised builder remains a historical record of what that builder claimed, not proof that the artifact is benign.

## 5. Time plane: distinguish ordering, freshness and wall-clock claims

### 5.1 Four different time concepts

Do not conflate:
- **Local monotonic time:** useful for elapsed intervals within a running clock domain; not globally comparable UTC and may reset across reboot/VM migration.
- **Wall-clock time:** an estimate of UTC subject to synchronization error, leap handling, drift and manipulation.
- **Authenticated time response:** evidence that a configured time server produced a response under a protocol/key; it does not prove the server's clock is correct.
- **Trusted timestamp token:** an authority's assertion that a particular digest existed at a stated time under its policy; it does not establish when the underlying event actually occurred or that the TSA was independent.

### 5.2 Time evidence object

For security-relevant event time, retain:
- event ID and canonical event digest;
- local wall-clock timestamp and declared clock source;
- monotonic counter/time and boot/clock-domain identifier, if available;
- synchronization protocol, server identity/key and configuration version;
- measured offset, uncertainty/radius, drift estimate and last synchronization;
- independent time-source responses and disagreement evidence;
- optional TSA token bound to the event digest;
- log inclusion/checkpoint time and witness receipts;
- collection time, ingestion time and ordering relation to adjacent events.

Represent time as a bounded interval with provenance, not a naked timestamp. If uncertainty intervals overlap, do not claim a strict order unless a separate causal/sequence proof establishes it.

### 5.3 Multi-source time and limits

Use multiple independently administered time sources where required. Authenticated NTP via NTS can protect synchronization packets against certain network attacks and replay; it does not make all time servers independent or prove their clocks correct. Roughtime provides nonce-bound signed time responses and a mechanism to expose inconsistencies among servers, but trust still depends on preconfigured server keys and its ecosystem; it is not an absolute clock oracle. RFC 3161 timestamp tokens provide proof-of-existence assertions under a TSA policy; they do not by themselves establish TSA operational independence or accuracy.

For critical compromise adjudication, require a configured quorum/consistency policy over independent sources, record uncertainty, and retain contradictions. Do not average conflicting clocks into an apparently precise value. If sources disagree beyond allowed bounds, mark TIME_SOURCE_CONFLICT and treat chronology as UNKNOWN.

### 5.4 Freeze, rollback and time-source compromise

A signed timestamp can be replayed. A monotonically increasing sequence can be frozen. A wall clock can be moved backward or forward. Combine:
- nonce-bound freshness challenges;
- persisted monotonic checkpoint and generation outside the affected rollback domain;
- independently witnessed checkpoint progression;
- source sequence and EFA sequence with their own namespaces;
- maximum freshness age and clock uncertainty bounds;
- explicit detection of missing intervals and conflicting time attestations.

A time-source compromise must not allow an attacker to backdate a key compromise, make a revoked certificate appear valid, extend a recovery authorization, or reorder a barrier after dispatch. For U3/U4, if chronology is security-relevant and cannot be established within policy bounds, block or defer.

## 6. Cross-plane compromise propagation

Introduce a **Common Dependency Incident (CDI)** record. It is not a generic revocation state; it identifies one compromised dependency and the dependent trust assertions that may be affected.

Required fields:
- incident ID and dependency plane/type;
- dependency identity, generation, version and administrative owner;
- suspected/confirmed compromise class;
- first-known-good and last-known-good checkpoints;
- compromise interval as a bounded interval or UNKNOWN;
- dependency graph snapshot digest and affected transitive dependents;
- affected identity assertions, keys, builds, artifacts, timestamps and trust decisions;
- evidence completeness assurance and enumeration proof;
- containment directives and EFA barrier receipts;
- independent replacement/revalidation plan;
- residual shared dependencies and unknowns.

Propagate by typed effect, not blanket invalidation:
- IdP compromise may invalidate identity/role assertions, but does not automatically prove source data false.
- Builder compromise may invalidate validator attestations and outputs, but does not automatically invalidate the source dataset.
- Time-source compromise may make chronology unknown, but does not prove every signed artifact was fabricated.
- Shared storage rollback may invalidate checkpoint freshness/completeness proofs, while separately retained external witnesses may preserve part of the history.

If dependency enumeration is incomplete, report PARTIALLY_MAPPED / UNKNOWN and retain conservative barriers. Never claim blast-radius closure from a partial inventory.

## 7. Recovery sequence for a common dependency

1. **Detect:** open CDI; preserve raw logs, configs, identity assertions, build provenance and time evidence.
2. **Bound:** freeze dependency generation; compute transitive dependency closure and impact completeness.
3. **Contain:** issue typed TED effects and obtain EFA partition receipts; report partial coverage honestly.
4. **Replace:** establish a new independent dependency generation using a trust path not controlled by the compromised dependency.
5. **Rebuild:** independently reconstruct validators, identity role bindings, witness monitors and time configuration as applicable.
6. **Revalidate:** recompute affected SCC/ICP/ABR and historical event chronology from immutable inputs.
7. **Reconcile:** clients pin new generations; witness checkpoints and EFA barriers remain until separate BRD/fresh evaluation.
8. **Recover scoped use:** issue a multi-artifact recovery certificate with explicit scope, assurance level and residual unknowns.

If a replacement depends on the same IdP, builder, time source, cloud administrator or recovery channel, it is not independent. Recovery remains RECOVERY_PARTIAL or TRUST_REESTABLISHMENT_PENDING.

## 8. Assurance matrix

Keep four separate assurance dimensions:

| Dimension | Question | Example evidence | Failure outcome |
|---|---|---|---|
| Identity assurance | Who approved, and was role/capability valid? | Independent proofing, key possession, governance snapshot, transaction-bound signature | SIGNER_IDENTITY_UNKNOWN |
| Build assurance | What exact verifier was run, and what produced it? | Source/dependency closure, provenance, independent rebuild, release digest | VALIDATOR_BUILD_UNTRUSTED |
| Time assurance | What chronology can be established and with what uncertainty? | NTS/Roughtime/TSA evidence, clock intervals, witnessed checkpoints | TIME_ORDER_UNKNOWN |
| Dependency independence | What common control plane can compromise several roles? | Typed dependency graph, cut-set review, independent ownership evidence | COMMON_MODE_DEPENDENCY_UNRESOLVED |

Do not sum these into one confidence score. Each is a gate with its own scope and evidence.

## 9. Future acceptance scenarios (not executed)

1. RA and witness keys differ, but both identities depend on one compromised IdP: both roles are quarantined pending independent proofing.
2. IdP is unavailable but not compromised: no silent MFA downgrade; U3/U4 use only a pre-authorized offline path or remain blocked.
3. SCIM attacker adds a signer to RA group: governance membership snapshot and transaction capability reject it.
4. Signer session token is replayed after role removal: nonce, session generation and current role check reject it.
5. Two validators use different CI projects but the same compromised compiler image: independence claim fails.
6. SLSA provenance is valid but builder platform is compromised: artifact remains untrusted pending independent rebuild.
7. Independent builds match but both consume the same malicious source commit: reproducibility does not establish source correctness.
8. Independent validators disagree: no majority auto-approval; quarantine affected proof and investigate.
9. Package registry substitutes a dependency: resolved-dependency closure detects mismatch or returns UNKNOWN if incomplete.
10. Time source signs a false but internally consistent time: independent sources and checkpoint history expose conflict or chronology remains UNKNOWN.
11. NTS-authenticated server clock is wrong: packet authenticity does not override cross-source disagreement.
12. TSA token is valid but TSA compromise interval is unknown: existence evidence is retained but historical ordering assurance is downgraded.
13. Two clock uncertainty intervals overlap: no strict event order is asserted.
14. VM restore resets monotonic clock: boot/clock-domain change prevents comparing counters across restore.
15. Signed old time response is replayed: nonce/freshness check rejects it.
16. Shared DNS redirects witness clients to one fork: pinned keys, independent network paths and gossip detect it or split-view assurance remains OPEN.
17. Common cloud organization admin controls nominally separate accounts: failure-domain graph records a shared cut set.
18. Build signer is compromised but build platform remains intact: scope to signer/provenance outputs and independently re-attest.
19. IdP is compromised but immutable out-of-band identity proofing remains sound: rebind identities without automatically invalidating unrelated scientific data.
20. Dependency inventory misses one downstream validator: CDI remains PARTIALLY_MAPPED; no global recovery claim.
21. Replacement IdP uses the same compromised federation root: recovery is rejected as non-independent.
22. New validator is built independently but deployed through compromised release controller: deployment generation remains untrusted.
23. EFA barrier is committed but recovery manifest lacks independent time evidence: barriers remain; recovery cannot activate current-use trust.
24. Historical signature has valid TSA token but signer compromise may predate it: classify according to overlapping compromise interval, not timestamp alone.

## 10. Owner decisions required

- Which IdP/federation, PAM, endpoint, cloud organization and device-attestation systems are in each trust domain?
- What is the approved independent identity proofing and offline recovery ceremony?
- Which build platforms, compilers, registries and release signers are accepted roots of trust?
- Is independently reproducible validation required for every high-impact verifier or only designated classes?
- Which independent time-source quorum and maximum uncertainty bound apply to U3/U4?
- What maximum time-source disagreement and freshness age are acceptable?
- Which dependency incidents trigger tenant-wide vs scoped quarantine?
- Who owns the authoritative dependency graph and how is its completeness independently checked?
- What retention and external witness mechanism protects identity, build and time evidence if primary cloud/storage is compromised?

No IdP, builder, time-source quorum, uncertainty threshold or dependency owner is selected here. These are owner decisions.

## 11. Clean-room reconstitution after CDI containment

The CDI record and transitive dependency closure identify what may be contaminated; they do not prove that replacement components are clean. The reconstruction, independent bootstrap, identity/role re-proofing, source-baseline verification, independent builder/validator reconstruction, interval chronology, explicit state reconciliation and scoped reactivation requirements are specified in [Clean-Room Trust Reconstitution and Contamination-Free Bootstrap Protocol v1](causal-transportability-clean-room-trust-reconstitution-bootstrap-v1.md). A replacement that inherits the same compromised control plane remains untrusted.

## 12. Research references and limits

- NIST SP 800-57 Part 1 Rev. 5: key management, trusted timestamps, compromise and recovery planning. https://csrc.nist.gov/pubs/sp/800/57/pt1/r5/final
- NIST SP 800-57 Part 2 Rev. 1: organizational responsibilities and compromise recovery, including replacement, notification and recording. https://csrc.nist.gov/pubs/sp/800/57/pt2/r1/final
- SLSA Build Provenance v1: records builder, build definition and resolved dependencies; provenance verification still depends on trusting the builder platform. https://github.com/slsa-framework/slsa/blob/main/spec/build-provenance.md https://github.com/slsa-framework/slsa/blob/main/spec/verifying-artifacts.md
- RFC 8915 Network Time Security: authenticated NTP synchronization and replay/request-response protections; it does not make a time server infallible. https://www.rfc-editor.org/rfc/rfc8915.html
- RFC 10049 Roughtime (Experimental, October 2026): nonce-bound signed time responses and multi-server inconsistency evidence; ecosystem and trusted server-key distribution remain assumptions. https://www.rfc-editor.org/rfc/rfc10049.html
- RFC 3161 Time-Stamp Protocol: proof-of-existence assertion under a TSA policy; it does not establish overall TSA operational security. https://datatracker.ietf.org/doc/rfc3161/

These sources provide component-level mechanisms and threat-model guidance only. They do not prove independence of ADGI's future identity, build, time or recovery infrastructure.

---
**Freeze:** Research-only. No code, tests, CI, PR, merge or deployment.

## 13. Evidence migration after common-dependency containment

CDI impact enumeration and clean-room reconstruction do not by themselves establish that imported historical records are complete, correctly attributed or safe to reuse. The [Evidence Lineage, Migration Quarantine and Closure Proof Contract v1](causal-transportability-evidence-lineage-migration-quarantine-closure-v1.md) defines bounded export manifests, inventory-of-inventories reconciliation, quarantine-only import, typed taint propagation and claim-specific revalidation/re-derivation. A digest or Merkle root proves integrity of the declared set, not completeness of the source universe. Any unresolved source inventory, partition or dependency remains PARTIAL/OPEN and cannot be upgraded by signatures alone.


## 22. Attestation trust-chain dependency mapping

The [Remote Attestation Trust-Chain and Measurement-Coverage Contract v1](causal-transportability-remote-attestation-trust-chain-and-measurement-coverage-v1.md) makes IdP/SSO, KMS/HSM, cloud administration, CI/build, artifact registry, time, DNS/network, backup and monitoring explicit vertices in the Attestation Trust Graph. Shared dependency cut sets downgrade independence even when attester, endorser, verifier and relying party are organizationally or commercially distinct.
