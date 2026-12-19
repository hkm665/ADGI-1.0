# Remote Attestation Trust-Chain and Measurement-Coverage Contract v1

**Status:** Research specification only; NOT IMPLEMENTED; no implementation-freeze authorization.  
**Scope:** Trust appraisal of remote-attestation evidence used by ADGI verifier runtime conformance, including Attester, Attesting Environment, Endorsements, Reference Values, Appraisal Policy, Verifier, Relying Party, measurement coverage, shared dependencies, compromise handling and trust recovery.

## 1. Problem and central distinction

The Runtime Conformance and Adoption Proof contract defines RAE and related runtime evidence. It does not by itself establish that the full remote-attestation trust chain is sound.

A cryptographically valid quote can be:
- signed by a genuine but compromised attestation key;
- fresh but collected by a compromised measurement agent;
- accurate for a narrow set of PCRs while omitting behavior-affecting runtime state;
- appraised against malicious, stale or incomplete Reference Values;
- accepted by a compromised Verifier or under a weakened Appraisal Policy;
- relayed from a different device or execution environment;
- rooted in an Endorsement that vouches for a capability that no longer exists;
- treated as authorization even though it only expresses bounded claims about measured state.

The correct question is not “is the quote valid?” but:

**Which claims about which target environment were collected by which attesting environment, under what measurement coverage and trust dependencies, appraised by which verifier under which policy/reference state, and accepted by which relying party for what bounded purpose and freshness interval?**

RFC 9334 RATS distinguishes Attester, Verifier and Relying Party roles, and the Evidence, Endorsement, Reference Values, Appraisal Policy and Attestation Result artifacts. ADGI must preserve those role distinctions even when one service or organization performs multiple roles. An Attestation Result is an input to a relying party's decision, not a universal authorization token. See references below.

## 2. Normative invariants

1. **Evidence authenticity is not truth completeness:** signature validity proves a cryptographic statement under a key/trust path, not that every relevant runtime property was measured.
2. **Freshness is not integrity:** nonce/timestamp/session binding prevents some replay but does not cure compromised measurement or appraisal.
3. **Measurement coverage is explicit:** every claimed runtime property maps to a measurement source, collection path, transformation, protection boundary and known omission.
4. **No implicit coverage:** an unmeasured or unobservable component is UNKNOWN/NOT_MEASURED, never silently PASS.
5. **Endorsement is not current health:** manufacturer endorsement may describe capabilities or provenance; it does not prove current operational state or authorize a specific ADGI action.
6. **Reference Values are governed evidence:** authenticity, authority, freshness, applicability and completeness of Reference Values are separately appraised.
7. **Verifier is also a trust target:** the party appraising Evidence can itself be compromised or misconfigured.
8. **Relying Party policy is independent:** an Attestation Result cannot bypass ADGI's own use-tier, authorization, privacy, scientific and decision-risk gates.
9. **Role separation is dependency-aware:** distinct service names, keys or vendors do not prove independence where critical control dependencies are shared.
10. **No circular endorsement:** a component cannot establish its own trustworthiness solely by signing its own claims or by a policy/reference value it controls.
11. **Composite trust is weakest-link constrained:** a hard failure in a required layer cannot be offset by strong evidence from another layer.
12. **Recovery is forward-only:** compromised roots, reference states, appraisal policies or verifier builds require typed containment and new trust generations; historical records are not overwritten.

## 3. RATS role mapping and ADGI boundaries

Map conceptual roles explicitly:

- **Target Environment (TE):** the verifier runtime, host, workload, or component whose state matters.
- **Attesting Environment (AE):** components collecting measurements and producing Evidence; may include firmware, TPM/TEE, secure element, measurement agent and orchestration code.
- **Attester:** entity comprising AE and TE; do not assume the TPM alone collected all measurements.
- **Endorser:** manufacturer or other bounded authority vouching for AE capabilities, key binding, measurement behavior or platform properties.
- **Reference Value Provider (RVP):** publishes expected/undesired measurement states and their applicability.
- **Verifier (RATS Verifier):** appraises Evidence against Endorsements, Reference Values and Appraisal Policy for Evidence.
- **Verifier Owner:** governs that appraisal policy and its deployment.
- **Relying Party (RP):** ADGI runtime admission authority or other service deciding whether the Attestation Result is adequate for a particular purpose.
- **Relying Party Owner:** governs the RP's appraisal policy for Attestation Results.

ADGI's runtime Verifier (the software whose behavior is being measured) and the RATS Verifier (the component evaluating attestation Evidence) are distinct concepts. If the same process or organization performs both, record that role concentration and its common dependencies; do not conflate their assurance.

The Relying Party must bind its decision to tenant, domain, node, execution purpose, use tier, RCT digest, policy generation and freshness. A generic “compliant” bit is insufficient for U3/U4.

## 4. Attestation Trust Graph (ATG)

Create a typed, versioned dependency graph for each attestation appraisal:

- hardware root/ROM and firmware;
- TPM/TEE/secure element and attestation key;
- measurement agent and boot/runtime collector;
- firmware/bootloader/OS/hypervisor/container runtime;
- workload process, libraries, plugins, configuration and dynamic inputs;
- Endorser and endorsement signing infrastructure;
- RVP and Reference Value publication pipeline;
- Verifier binary, build provenance, configuration and Appraisal Policy;
- Verifier Owner identity and policy control plane;
- Relying Party and its policy/configuration;
- trust anchors, revocation services, time/freshness services;
- identity provider, KMS/HSM, cloud control plane, CI/build, artifact registry, DNS/network, backup and monitoring;
- transparency witnesses, gossip and incident response;
- external bootstrap and Recovery Authority.

Each edge is typed:
- MEASURES;
- SIGNS;
- ENDORSES;
- PUBLISHES_REFERENCE;
- BUILDS;
- CONFIGURES;
- APPRAISES;
- AUTHORIZES;
- DISTRIBUTES;
- REVOKES;
- TIME_ATTESTS;
- WITNESSES;
- RECOVERS.

Every node/edge binds owner, scope, generation, key/identity, evidence, effective interval and known limitations. Shared dependency cut sets are computed for critical claims. If one compromised IdP, cloud admin, build system, KMS or governance operator can alter multiple supposedly independent roles, those roles are not independent for that threat.

Independence levels:
- **ATG-0:** same principal/control plane or unknown dependency graph;
- **ATG-1:** distinct credentials/services but material shared dependencies;
- **ATG-2:** separate operational domains with bounded common dependencies and mitigations;
- **ATG-3:** independently governed and operated critical roots, measurement, appraisal and recovery domains, with tested failure isolation.

ATG-3 is not a universal guarantee; it is a bounded claim over a declared threat model and inventory.

## 5. Measurement Coverage Manifest (MCM)

An RAE must reference an MCM describing what the attester claims to measure.

For every behavior-affecting component or property, MCM records:
- stable component/property ID and target environment;
- whether static, boot-time, load-time, runtime, configuration or external-state measurement;
- measurement source, hardware/software boundary and collector identity;
- collection sequence and dependencies;
- raw measurement format and canonicalization;
- cryptographic protection and binding to node/boot/session/nonce;
- measurement granularity and scope (whole image, page, module, config key, process, policy, external endpoint);
- measurement time/interval and clock uncertainty;
- expected coverage denominator and enumerated measured set;
- exclusions, inaccessible regions, dynamic/unmeasured components;
- known blind spots and attacker influence over collection;
- reference value applicability and version;
- coverage proof class and independent validation evidence.

MCM distinguishes:
- **M0 — declared:** operator says a component is measured, no independently checked coverage evidence;
- **M1 — enumerated bounded:** measured set is enumerated and cryptographically bound within a known inventory/query boundary;
- **M2 — independently attested bounded:** independent measurement review confirms the declared measurement path and coverage within a bounded scope;
- **M3 — adversarially tested bounded:** independent tests demonstrate detection of specified tampering/omission attacks within the declared threat model.

No level proves every possible behavior-affecting property in an arbitrary system. Unknown inventory, unmeasured runtime code, DMA/device paths, mutable microcode, remote configuration or side-loaded plugins remain explicit residual unknowns.

Coverage ratio alone is not adequate. A system can report 99.9% measured bytes while omitting one tiny policy file or attestation collector that controls all trust decisions. Coverage must be risk-weighted by criticality and attack influence, while preserving the raw per-component matrix. A single unmeasured critical trust component is a hard stop for the dependent claim.

## 6. Measurement chain and evidence appraisal

The measurement chain is represented as ordered transitions, for example:
- immutable or protected initial root measures first mutable firmware;
- each stage measures and authenticates the next stage;
- boot/runtime collector records relevant configuration and workload components;
- hardware-backed measurement registers or equivalent protected accumulator bind measurements;
- attestation key signs a nonce-bound Evidence statement;
- verifier validates evidence format, key binding, endorsement, freshness and measurement chain;
- verifier evaluates reference state and Appraisal Policy;
- Relying Party applies its own scoped policy.

For each transition record:
- predecessor measurement and digest;
- next-stage identity and digest;
- mechanism that enforces measurement-before-execution where claimed;
- whether mutable code can bypass, reset or spoof the measurement;
- rollback protection and monotonic state;
- exception paths, recovery mode and debug interfaces;
- independent validation and residual uncertainty.

A chain of measurements is not automatically a chain of enforcement. Measuring a bootloader does not prove it cannot skip measuring the next stage. Measuring a container image does not prove the host kernel, runtime mounts, remote config or loaded native libraries match the declared image.

Event logs are useful explanatory evidence but must be reconciled with protected measurement registers/quotes and the precise event-log parser. An event log alone is not a hardware-rooted truth statement. If event-log replay does not reproduce the quoted measurement state, appraisal is FAILED or UNKNOWN, not “best effort PASS”.

## 7. Endorsement, Reference Value and Appraisal Policy governance

These are separate evidence and authority objects.

### Endorsement

Must bind:
- Endorser identity, authority and mandate;
- target product/model/component and supported revisions;
- attester capability being vouched for;
- key provenance and lifecycle;
- measurement and signing behavior covered;
- known vulnerabilities, exclusions and assumptions;
- effective interval, expiry, revocation and supersession;
- transparency checkpoint and schema/profile.

An endorsement of a device model does not authorize an arbitrary device instance, workload, tenant or ADGI purpose. Endorsement authenticity does not prove the endorser's engineering assertion is correct.

### Reference Value Package (RVPkg)

Must bind:
- reference value ID, digest, generation and predecessor;
- exact component/firmware/workload/configuration applicability;
- allowed, disallowed and unknown measurement states;
- release provenance and independent validation;
- known vulnerable versions and exception rules;
- freshness, effective interval, revocation and rollback floor;
- source of vulnerability intelligence and update latency;
- governance approval and transparency checkpoint.

Reference values may encode approved state, but “known good” is not equivalent to “secure” or “free of vulnerabilities.” Absence from a denylist is not a positive allowlist proof. Unknown values remain UNKNOWN.

### Appraisal Policy for Evidence (APE)

Must bind:
- exact evidence schema and verifier build;
- endorsement and RVPkg generations;
- required measurement coverage by use tier;
- acceptable evidence strength and freshness;
- claim dependencies and hard-stop rules;
- unknown/missing field behavior;
- parser/canonicalization version;
- revocation and compromise policy;
- output claims and limitations.

APE changes follow the Validation Specification Governance contract. APE cannot be fetched from an untrusted source and accepted solely because the same compromised verifier says it is valid.

## 8. Verifier and Relying Party assurance

The RATS Verifier is a high-value target because it can convert untrusted Evidence into trusted Attestation Results.

Require:
- independent build/release provenance and RCT runtime binding for the verifier itself;
- measured deployment and configuration of APE, trust anchors, endorsement and reference-value stores;
- deterministic, versioned parsing and appraisal;
- test corpus including malformed, replayed, substituted, truncated and equivocated Evidence;
- differential appraisal by independently implemented verifier where U3/U4 requires;
- explicit handling of verifier compromise, policy rollback and compromised reference feeds;
- output Attestation Result binding evidence digest, APE, RVPkg, endorsement set, verifier build, appraisal result and residual unknowns.

The Relying Party independently checks the Attestation Result signature, verifier trust, exact scope, freshness, purpose, use tier and required assurance vector. It does not blindly accept a boolean PASS. For U3/U4, it should require evidence that the RATS Verifier itself is within a currently accepted runtime conformance state.

If verifier and relying party share a single mutable administrator, policy store or signing root, this shared control path is included in ATG and may invalidate assumed separation.

## 9. Compromise taxonomy and impact

Compromise must be typed; one generic “attestation revoked” state is insufficient.

- **HARDWARE_ROOT_COMPROMISE:** ROM/root key/secure hardware trust boundary affected; broad descendant evidence may become untrustworthy.
- **ATTESTATION_KEY_COMPROMISE:** key exposure or unauthorized signing; scope by key, device, interval, boot/session and certificate chain.
- **MEASUREMENT_AGENT_COMPROMISE:** collector can omit, falsify or reorder measurements; affected measurement claims become UNKNOWN/FAILED even if TPM signature is valid.
- **TARGET_ENVIRONMENT_COMPROMISE:** measured workload/OS/runtime vulnerable or altered; identify whether the compromised state was actually within measurement coverage.
- **ENDORSEMENT_COMPROMISE:** manufacturer/endorser assertion or signing authority invalid; reappraise capability claims and descendants.
- **REFERENCE_VALUE_COMPROMISE:** malicious/stale/incorrect reference values; reappraise all results using affected package/generation.
- **APPRAISAL_POLICY_COMPROMISE:** acceptance rules weakened or scope expanded; invalidate affected Attestation Results and re-evaluate under clean policy.
- **RATS_VERIFIER_COMPROMISE:** appraiser may have accepted forged/omitted evidence or emitted false results; identify build/config/time/scope and independently reappraise retained evidence.
- **RELYING_PARTY_COMPROMISE:** result-to-action mapping or use-tier gate altered; investigate admissions/actions separately.
- **FRESHNESS_OR_TIME_COMPROMISE:** replay window and effective chronology become uncertain.
- **INVENTORY_OR_COVERAGE_COMPROMISE:** claimed measured set or target fleet may be incomplete; coverage/adoption assurance becomes PARTIAL/OPEN.

Impact propagation is claim-specific. A compromised endorsement does not automatically prove measured bytes changed; a compromised verifier does not automatically prove the target workload was compromised. But where the chain cannot establish which outputs were affected, those outputs are UNKNOWN and cannot be used consequentially.

## 10. Recovery and reconstitution

Recovery follows the existing independent trust-root, recovery quorum, clean-room and lineage quarantine contracts.

1. **Contain:** freeze affected endorsement/RVPkg/APE generations; stop new U3/U4 admissions dependent on affected trust path; isolate affected attesters/verifiers; preserve evidence and checkpoint states.
2. **Bound impact:** enumerate keys, firmware/builds, collectors, reference packages, policies, verifier outputs, nodes, time intervals and shared dependencies; if inventory is incomplete, report PARTIAL/OPEN.
3. **Establish independent recovery:** use pre-established Recovery Authority and governance/quorum/witness controls outside the compromised dependency cut set. Do not bootstrap a new root from the compromised attestation or verifier service.
4. **Clean-room reconstitution:** rebuild measurement, appraisal and relying-party components from independently verified source/toolchains and clean infrastructure; imported artifacts remain quarantined.
5. **Revalidate:** replay historical evidence only where raw evidence, endorsements, reference state, appraisal policy and verifier dependencies remain available and trustworthy. Otherwise classify as HISTORICAL_ONLY, UNKNOWN or UNVERIFIABLE.
6. **New generation:** issue new trust, endorsement, reference, policy and verifier generations; bind their predecessor/incident lineage and activation checkpoint.
7. **Scoped activation:** restore only the verified node/profile/scope partitions; unresolved partitions remain quarantined.
8. **Historical preservation:** never rewrite old RAE, Attestation Results, VERX or HVD; append new adjudications and affected Claim Revisions.

If all independent recovery anchors and external governance roots are compromised or unavailable, no internal cryptographic procedure can determine the legitimate authority. Remain isolated pending external bootstrap.

## 11. Assurance vector and decision rules

For each attestation decision report independent dimensions:

- evidence byte/encoding integrity;
- attestation key authenticity and status;
- nonce/session freshness;
- hardware/firmware root assurance;
- measurement chain enforcement;
- MCM coverage level and critical omissions;
- measurement agent trust;
- endorsement authenticity/authority/applicability;
- Reference Value authenticity/freshness/correctness evidence;
- APE integrity and governance;
- RATS Verifier runtime conformance;
- Relying Party policy integrity;
- dependency independence;
- inventory completeness;
- compromise interval uncertainty;
- recovery status and residual unknowns.

No weighted average or confidence scalar may turn a failed hard requirement into PASS.

Use-tier gates:
- **U0:** historical inspection can show signed evidence and historical appraisal, explicitly marked as historical and possibly compromised.
- **U1:** explain measured/unmeasured properties, role chain, appraisal policy and uncertainty.
- **U2:** recommendations require current-enough evidence and disclose limited measurement coverage; abstain where critical components are unknown.
- **U3:** require current trust path, adequate MCM for the specific purpose, fresh evidence, valid endorsement/reference/policy, independently trusted verifier and relying-party enforcement.
- **U4:** additionally require adversarially tested measurement coverage, independent trust domains, recovery exercises, full relevant inventory, tested quarantine and explicit reauthorization.

An Attestation Result never overrides scientific identification failures, invalid causal assumptions, privacy restrictions, authorization revocation or decision-risk policy.

## 12. Adversarial acceptance scenarios

1. TPM quote signature is valid, but compromised collector omits a loaded plugin; MCM/collector trust failure prevents PASS.
2. Event log is truncated but quote remains valid for a smaller set; coverage mismatch becomes UNKNOWN/FAILED.
3. Attester replays a valid quote from another node; target identity/nonce binding rejects.
4. Fresh nonce is present but measurement agent is compromised; freshness does not cure integrity.
5. Endorsement is genuine but applies to a different hardware revision; applicability check rejects.
6. Reference package is signed but rolled back to a vulnerable generation; monotonic floor rejects.
7. Reference Value Provider and verifier share compromised CI/KMS; ATG independence downgraded.
8. RATS Verifier is compromised and signs false Attestation Results; RP requires verifier runtime conformance and independent appraisal.
9. Verifier appraises its own APE using a trust anchor it can rewrite; circular trust is detected.
10. Relying Party accepts generic PASS for a different tenant/purpose; scope binding rejects.
11. TPM/TEE measures boot image but not runtime config/remote flags; MCM lists unmeasured inputs and blocks affected U3/U4 claim.
12. Secure boot is disabled through debug/recovery path not included in evidence; exception-path coverage failure.
13. Hardware root is compromised but only one device key is revoked; impact analysis expands to dependent descendants as evidence requires.
14. Attestation key is revoked after signing; historical validity is adjudicated by compromise interval and trusted time, not blanket assumption.
15. Endorser's signing key is compromised; all endorsements in affected interval are quarantined pending bounded review.
16. RVPkg is correct but freshness feed is unavailable; stale/unknown cannot be treated as current allow.
17. APE parser accepts duplicate fields differently across implementations; differential appraisal enters conflict.
18. Verifier software and RP share one administrator; independence claim is downgraded.
19. Distinct vendors share same cloud control plane and IdP; vendor diversity does not count as independent roots.
20. A measurement collector is updated without new endorsement/reference review; attester capability generation mismatch blocks.
21. An unknown component is 0.01% of measured bytes but controls trust policy; criticality hard-stop overrides raw coverage ratio.
22. RAE has correct signature but missing MCM; it cannot support coverage claims.
23. Recovery root is bootstrapped from the compromised verifier registry; recovery is invalid.
24. New clean verifier imports old contaminated reference values; imported state remains quarantined until lineage reconciliation.
25. Verifier and RP disagree on result semantics; VDR/attestation conflict record preserves both and U3/U4 stops affected scope.
26. Attestation succeeds, but underlying causal Claim is not identified; science gate still blocks decision.
27. Offline attester misses endorsement revocation; no current consequential admission until reconciliation.
28. Attestation evidence is privacy-erased; historical receipt may survive, but missing payload prevents replay and must lower assurance.

## 13. P0 owner decisions

Before implementation freeze, accountable owners must decide:
- supported RATS profile and evidence formats;
- target/attesting environment decomposition for each supported platform;
- hardware/firmware root and attestation key trust requirements;
- measurement agent, MCM schema and coverage test methodology;
- component criticality taxonomy and hard-stop coverage requirements;
- endorsement issuers, mandates, validity, revocation and transparency;
- Reference Value Provider governance, update latency and rollback floor;
- APE ownership, deployment, independent review and pinning;
- RATS Verifier and Relying Party role separation and runtime attestation;
- shared-dependency graph and required independence level by U0–U4;
- challenge freshness, time uncertainty and offline behavior;
- compromise impact inventory and recovery authority;
- clean-room rebuild and revalidation policy;
- privacy/retention rules for Evidence, event logs, quotes and VERX;
- incident drill frequency and independent red-team acceptance.

## 14. Normative relationships

- Verifier Runtime Conformance defines RCT/RDM/RAE/RLR/VERX/FAP; this contract adds the trust appraisal and coverage conditions under which RAE can be relied upon.
- Independent Trust Recovery defines OTR/RA/GA/TWS compromise and re-root; this contract applies those recovery boundaries to attestation roots, endorsers, reference feeds, appraisal policy and verifier.
- Recovery Quorum/Witness Intersection defines role and dependency independence; ATG uses the same typed dependency/cut-set reasoning.
- Common Dependency/Identity/Build-Time Compromise identifies shared IdP/KMS/cloud/CI/time/backup risks; those are explicit ATG vertices.
- Clean-Room Trust Reconstitution defines quarantine and trusted rebuilding; attestation artifacts imported from compromised domains remain quarantined.
- Validation Specification Governance governs APE and reference-profile changes; runtime conformance alone cannot validate normative correctness.
- Implementation Readiness Audit remains the controlling readiness summary. This document adds P0 dependencies and does not change NOT READY FOR IMPLEMENTATION FREEZE.

## 15. References and limitations

- IETF RFC 9334, *Remote ATtestation procedureS (RATS) Architecture*: role and artifact distinctions, layered attesters, evidence, endorsements, reference values, appraisal policy and relying-party appraisal. https://www.rfc-editor.org/rfc/rfc9334
- IETF RATS Endorsements draft: further distinction among actual state, reference state, endorsements and appraisal policy; it is an Internet-Draft and its current status must be checked before adoption. https://datatracker.ietf.org/doc/draft-ietf-rats-endorsements/
- TPM 2.0 specifications: measurement registers, quotes and platform trust primitives; TPM signatures do not establish completeness or correctness of all upstream collectors. https://trustedcomputinggroup.org/resource/tpm-library-specification/
- IETF RFC 9711, *The Entity Attestation Token (EAT)*: token claims and attestation result representation; a format does not establish claim truth or authority. https://www.rfc-editor.org/rfc/rfc9711
- NIST SP 800-193, *Platform Firmware Resiliency Guidelines*: protect/detect/recover concepts for platform firmware; application-level coverage remains a separate obligation. https://csrc.nist.gov/pubs/sp/800/193/final

These references are design inputs only. They do not certify ADGI attestation, prove measurement completeness, establish vendor independence or indicate implementation completion.

---

**Freeze:** Research-only. No code, tests, CI, PR, merge or deployment.


## 16. Independent appraisal and verifier disagreement

The [Independent Appraisal and Verifier Disagreement Resolution Contract v1](causal-transportability-independent-appraisal-and-verifier-disagreement-resolution-v1.md) adds proof-carrying IAP stage traces, IDM dependency-independence manifests, typed VDR disagreements and relying-party adjudication. Multiple verifiers agreeing on the same poisoned Reference Values or Appraisal Policy do not constitute independent confirmation; no-majority-vote resolution is required.


## Related research update — verifier appraisal supply-chain poisoning

Reference-value and appraisal-policy supply-chain poisoning, independent reconstruction, anti-rollback/freeze, and historical re-appraisal are further specified in [Verifier Appraisal Supply-Chain Poisoning and Reference-Value Revalidation](causal-transportability-verifier-appraisal-supply-chain-poisoning-and-reference-value-revalidation-v1.md). A valid endorsement or quote does not validate the semantic correctness or platform applicability of an RVR.


## Related research update — runtime sensor evidence integrity and coverage

The [Runtime Sensor Evidence Integrity, Coverage and Multi-Source Independence](causal-transportability-runtime-sensor-evidence-integrity-coverage-and-independence-v1.md) specification specializes MCM into per-object/state/behavior/time/path/population coverage and adds SIR, SRER, CPM, CCR, SCIR, OIM and NOP contracts. A challenge-bound quote does not establish event-stream completeness, semantic correctness or independent corroboration. Relying parties must evaluate sensor execution, collection gaps, shared dependencies and bounded negative claims separately.