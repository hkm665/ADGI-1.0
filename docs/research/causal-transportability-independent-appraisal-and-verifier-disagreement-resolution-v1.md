# Independent Appraisal and Verifier Disagreement Resolution Contract v1

**Status:** Research specification only; NOT IMPLEMENTED; no implementation-freeze authorization.  
**Scope:** Independent appraisal of remote-attestation Evidence and Attestation Results, multi-verifier disagreement, common-mode compromise, policy/reference-value independence, relying-party decision, and historical re-appraisal.

## 1. Executive conclusion

Adding a second verifier does not automatically add an independent security judgment. Two verifiers can agree because they share the same compromised Reference Value Package, Appraisal Policy, parser library, build pipeline, trust root, identity provider, cloud administrator, vulnerability feed, measurement assumptions or source Evidence. Conversely, two genuinely independent verifiers can disagree because of a real defect, legitimate policy difference, parser ambiguity, stale inputs or an implementation bug.

Therefore:

- **Agreement is not correctness.**
- **Disagreement is not resolved by majority vote.**
- **Implementation diversity is not dependency independence.**
- **A signed appraisal is not self-authenticating authority.**
- **A relying party must independently evaluate whether the appraisal is adequate for its exact purpose.**

This contract defines a proof-carrying appraisal process in which each verifier emits a structured, reproducible appraisal package; independent challengers compare stages and dependencies; disagreements are preserved as first-class evidence; and a relying party applies its own policy without silently accepting the majority result.

## 2. Threat model and assurance objectives

Threats include:
1. Malicious or compromised RATS Verifier code, build, runtime, configuration or operator.
2. Malicious/incorrect/stale Reference Values or endorsement feeds.
3. Appraisal Policy downgrade, rollback, parser ambiguity or hidden exception.
4. Common upstream dependencies that make multiple verifiers fail identically.
5. Collusion among verifier operators, policy authorities, reference providers or reviewers.
6. Evidence substitution, truncation, replay, equivocation, selective omission or scope confusion.
7. A verifier that reports PASS while skipping required stages or treating UNKNOWN as PASS.
8. A relying party that trusts a signed result without checking signer role, purpose, freshness, scope or revocation.
9. A challenger whose “independent” rerun actually reuses the same vulnerable library, corpus, policy or data.
10. A historical re-appraisal that improperly overwrites the original result or silently changes the policy under which it was produced.

Assurance objectives are bounded:
- establish exactly what each verifier received and evaluated;
- establish which normative policy and reference state it used;
- identify shared dependencies and independent failure domains;
- reproduce or explain every material appraisal stage;
- detect disagreement, omission and policy divergence;
- preserve unresolved differences and residual unknowns;
- ensure the RP makes a separate, scoped and current decision.

No protocol can prove that a verifier's semantic interpretation is correct merely because its output is signed or independently reproduced. Independent review reduces correlated error under explicit assumptions; it does not eliminate epistemic uncertainty.

## 3. Role separation

Roles are distinct even if a deployment assigns multiple roles to one organization:

- **Evidence Producer / Attester:** produces Evidence bound to target, attesting environment, challenge and measurement scope.
- **Primary Appraiser (PA):** performs first appraisal.
- **Independent Appraiser (IA):** independently evaluates the same Evidence and required source artifacts.
- **Reference Value Authority (RVA):** governs reference-value publication; distinct from the service that distributes values.
- **Appraisal Policy Authority (APA):** approves appraisal semantics and policy generation.
- **Normative Specification Authority (NSA):** approves schemas, parser semantics and validation profiles.
- **Evidence Custodian (EC):** preserves input artifacts and provenance, without authority to alter appraisal semantics.
- **Independent Challenger (IC):** selects adversarial cases, verifies dependency independence and challenges claimed completeness.
- **Relying Party (RP):** decides whether evidence is adequate for a particular tenant, purpose, node, action and use tier.
- **Governance/Appeal Authority:** resolves mandate, conflict-of-interest and procedural disputes, not cryptographic or scientific facts by fiat.
- **Transparency Witness:** witnesses append-only commitments and checkpoints; does not decide semantic correctness or grant authorization.

A role appointment must bind subject, organization, mandate, scope, effective interval, generation, revocation status and conflict disclosures. Identity authentication alone does not prove appointment or authority.

## 4. Independent Appraisal Package (IAP)

Each verifier must emit an immutable IAP, not merely PASS/FAIL. Required fields:

### 4.1 Identity and input binding
- IAP ID, appraisal ID, verifier role and operator;
- exact Evidence bytes digest, encoding and canonicalization;
- target identity, attester identity, challenge/nonce and session binding;
- MCM digest and declared measurement scope;
- Endorsement set and RVPkg exact digests/generations;
- APE/VPM/schema/corpus digests and governance generation;
- input acquisition time, trusted time evidence and freshness interval;
- missing, rejected, duplicated, truncated and external inputs.

### 4.2 Runtime and dependency binding
- verifier binary/build, dependency SBOM and build provenance;
- RCT/RLR/RAE/VERX linkage for the verifier itself;
- runtime configuration, plugins, parser, cryptographic providers and feature flags;
- node/partition identity and execution interval;
- ATG dependency graph version and shared dependency cut sets;
- declared vs observed runtime state and coverage gaps.

### 4.3 Stage-by-stage appraisal trace
For every stage record:
- stage ID and normative rule ID;
- exact input digest and relevant parsed fields;
- computation or validation method and implementation version;
- result: PASS / FAIL / UNKNOWN / NOT_RUN / BLOCKED;
- reason code and machine-readable diagnostics;
- external lookup results and their freshness;
- output digest and dependencies;
- whether the stage is mandatory for the requested use tier.

At minimum stages include: object identity, signature/key path, freshness, endorsement, hardware/firmware chain, event-log reconciliation, MCM coverage, Reference Value applicability, APE conformance, verifier runtime conformance, compromise/revocation state, target/purpose scope and residual unknowns.

### 4.4 Output claims
Every claim must be typed:
- cryptographic authenticity claim;
- bounded platform-state claim;
- measurement-coverage claim;
- endorsement/capability claim;
- reference-value comparison claim;
- appraisal-policy conformance claim;
- runtime-verifier conformance claim;
- current admissibility recommendation.

The IAP must not collapse these into one generic “trusted” statement. It also includes explicit non-claims and unsupported inferences.

## 5. Independence Dependency Manifest (IDM)

Each appraisal domain publishes an IDM, a typed dependency graph with:
- principals, legal entities, roles and operators;
- source repositories, build systems, compilers and artifact registries;
- parser/crypto/runtime libraries and their maintainers;
- identity providers, KMS/HSM, cloud control planes and administrators;
- firmware/TEE/TPM vendors and update pipelines;
- Reference Value source, approval and distribution systems;
- APE/VPM/schema/test corpus governance;
- time, DNS, network, backup and monitoring;
- Evidence acquisition and measurement collectors;
- transparency witnesses and incident-response systems.

Edges identify CONTROL, BUILDS, SIGNS, DISTRIBUTES, CONFIGURES, MEASURES, APPRAISES, APPROVES, TIME-SOURCES, BACKS-UP and RECOVERS relationships. Each edge has evidence, scope, generation, validity interval and confidence limitations.

For any pair of appraisers, compute:
- shared critical vertices;
- minimum shared dependency cut sets;
- common upstream source artifacts;
- common normative assumptions;
- common test oracle/corpus;
- common operator/governance control;
- correlated vulnerability exposure.

Independence levels:
- **I0 — nominal:** separate process/name only; dependencies unknown or effectively identical.
- **I1 — implementation-diverse:** distinct code/build, but material shared data, policy, trust or control-plane dependencies.
- **I2 — operationally separated:** distinct operators and critical infrastructure, but bounded shared normative or supply-chain dependencies.
- **I3 — strong bounded independence:** independently governed implementation, build, reference validation, policy review, operational control and recovery roots; residual shared dependencies explicitly accepted.
- **I4 — adversarially exercised independence:** I3 plus red-team tests that compromise or corrupt one domain and demonstrate that the other detects or safely contains it.

No level means absolute independence. I3/I4 are bounded by the completeness of IDM inventory and threat model. Two products from different vendors can be I0/I1; two implementations maintained by different teams can share a single poisoned corpus or policy authority.

## 6. Independence is multidimensional

Do not assign a single independence score. Report a vector:
- implementation independence;
- build/provenance independence;
- operator/personnel independence;
- identity/KMS/cloud control independence;
- firmware/hardware supply-chain independence;
- reference-value source independence;
- appraisal-policy/normative independence;
- test corpus/oracle independence;
- Evidence acquisition/measurement independence;
- time/revocation/transparency independence;
- recovery-root independence.

For a required threat, a shared dependency that can alter both appraisers' relevant result is a common-mode failure. A shared dependency that merely transports immutable bytes may be lower risk, but its integrity, availability and omission capabilities must still be analyzed.

## 7. Appraisal comparison and disagreement taxonomy

Compare IAPs stage-by-stage, not just final outputs.

Disagreement types:
- **D-INPUT:** different Evidence, endorsement, reference or policy inputs;
- **D-PARSE:** encoding, canonicalization, duplicate-field or schema interpretation differs;
- **D-CRYPTO:** key path, signature, algorithm or revocation interpretation differs;
- **D-FRESHNESS:** nonce, time interval, replay window or freshness differs;
- **D-COVERAGE:** MCM inventory, measurement scope or event-log reconciliation differs;
- **D-REFERENCE:** Reference Value applicability, version or status differs;
- **D-POLICY:** APE/VPM semantics or generation differs;
- **D-RUNTIME:** verifier RCT/config/dependency/runtime differs;
- **D-SEMANTIC:** same parsed facts but different normative interpretation;
- **D-EXTERNAL:** different external vulnerability, endorsement or revocation feed state;
- **D-OMISSION:** a mandatory stage or adverse evidence was skipped or not disclosed;
- **D-OUTPUT:** same stage trace but output claims differ;
- **D-COLLUSION_OR_EQUIVOCATION:** evidence of coordinated manipulation, split-view or conflicting signed statements;
- **D-UNKNOWN:** insufficient evidence to classify.

Create an immutable **Verifier Disagreement Record (VDR)** containing IAP digests, exact divergence point, scope, dependencies, chronology, affected decisions, hypotheses, independent challenge, reviewer conflicts, unresolved issues and final disposition. A VDR does not erase either appraisal.

## 8. Resolution protocol: no majority vote

Resolution proceeds in ordered stages:

1. **Freeze:** preserve both IAPs, input artifacts, runtime attestations, reference/policy snapshots and witness checkpoints.
2. **Normalize:** verify both appraisals used the same exact Evidence and target/purpose scope; if not, classify D-INPUT and rerun only after scope is corrected.
3. **Reproduce:** independent parties rerun the disputed stage using pinned inputs and declared runtime; do not silently substitute current policy for historical policy.
4. **Localize:** identify earliest divergence in the stage graph. Later matching outputs cannot erase an earlier discrepancy.
5. **Dependency challenge:** examine IDM and cut sets; a third verifier counts only if it adds independence against the suspected failure.
6. **Adversarial probe:** construct minimal test vectors that distinguish competing interpretations; include negative, boundary, malformed, replay, rollback and unknown cases.
7. **Normative adjudication:** if rule semantics are ambiguous, submit a governed specification change; no operator may retroactively redefine the rule to validate its output.
8. **Scope decision:** resolve only the partitions for which evidence is complete. Other partitions remain CONFLICTED/UNKNOWN.
9. **RP decision:** apply use-tier policy to resolved result and residual uncertainty; no automatic action from a resolved VDR.
10. **Preserve history:** append disposition and new IAP/VERX records; never rewrite original records.

Majority agreement may be recorded descriptively but is not an adjudication rule. Weighting by reputation, vendor count, market share or number of signatures is also prohibited as a substitute for evidence.

## 9. Common-mode failure and policy/reference contamination

### 9.1 Reference Values
A compromised RVP can make all appraisers consistently accept a vulnerable or malicious state. Require:
- independently sourced platform applicability;
- source build/firmware digest and release lineage;
- separate security review and vulnerability intelligence;
- immutable generation, effective interval and rollback floor;
- emergency withdrawal with exact affected scope;
- transparency checkpoint and independent monitoring;
- independent spot-check against vendor artifacts and reproducible builds where possible.

Reference values are hypotheses about acceptable state under a scope/time, not proof of security. An allowlist entry can be wrong.

### 9.2 Appraisal Policy
APE must be pinned by digest and generation. Policy changes require NCP governance and separate approval/activation. A verifier cannot fetch a mutable policy and claim conformance solely because its output says PASS.

For each policy rule record:
- semantic requirement;
- affected use tiers;
- mandatory vs advisory status;
- UNKNOWN behavior;
- exception authority and scope;
- test vectors including adversarial cases;
- policy owner and review independence;
- deployment/adoption evidence.

### 9.3 Test corpus and oracle
A shared corpus can cause correlated false confidence. Maintain independently generated challenge suites and externally reviewed expected outcomes. Do not let the implementation under test unilaterally change expected results. Include withheld tests and property-based/fuzz testing, while preserving deterministic replay seeds and exact generator versions.

### 9.4 Build and parser
Different source code may share a vulnerable compiler, crypto library, parser, dependency resolver or CI runner. Record these in IDM and test cross-implementation differential behavior. Build provenance authenticates a build statement; it does not prove the build is correct or uncompromised.

## 10. Relying Party Decision Contract

The RP consumes the IAP set and VDR, not a bare PASS token.

RP decision input binds:
- tenant/domain/node/target;
- action and purpose;
- use tier U0–U4;
- required assurance vector and MCM critical coverage;
- accepted verifier independence level by threat;
- minimum freshness and current revocation state;
- exact APE/VPM/RVPkg/endorsement generations;
- current policy and EFA authorization epoch;
- residual unknowns and conflict partitions;
- decision policy generation and approver identity.

Decision states:
- **ALLOW_BOUNDED:** every mandatory condition is met for the exact scope and interval;
- **DENY:** a mandatory condition failed;
- **DEFER:** more evidence or independent review is required;
- **ABSTAIN:** appraisal cannot support the requested claim;
- **QUARANTINE:** suspected compromise or unresolved trust-chain issue;
- **HISTORICAL_ONLY:** valid only as bounded historical evidence, not current use;
- **PARTIAL_SCOPE:** only enumerated partitions satisfy conditions; all others remain blocked/unknown.

A cached ALLOW is never a future authorization. Admission must recheck current revocation, scope, use tier, freshness, policy generation and EFA fence. The attestation result is not a bearer token and cannot bypass Admission Fence or controlled egress.

For U3/U4, a required independent appraisal disagreement, unknown critical dependency, stale reference state, incomplete MCM or verifier compromise is a hard stop for the affected scope. Human approval cannot waive a cryptographic, trust-root, scope or mandatory measurement hard stop.

## 11. Historical appraisal and compromise handling

Historical and current appraisal are distinct:
- **Historical appraisal:** what could be established using evidence and policy known/valid at the historical time.
- **Current admissibility:** whether the evidence may be used today for a particular scope and purpose.

If an RVP, APE, verifier build or trust root is later compromised:
- preserve original IAP and VERX;
- identify affected generation, interval, scope and descendants;
- produce new re-appraisal records under a clean trust basis;
- distinguish REVALIDATED, INVALIDATED, UNKNOWN, HISTORICAL_ONLY and UNREPRODUCIBLE;
- never retroactively mutate the original result;
- do not infer that every past result is false merely because a later key was revoked;
- do not infer that old results remain trustworthy merely because signatures still verify.

If required raw Evidence or policy snapshots were erased, report the exact stages that cannot be reproduced. A digest alone cannot recreate missing evidence.

## 12. Failure handling and protocol safety

- Missing verifier response is not PASS.
- Timeout is UNKNOWN, not implicit fallback acceptance.
- A third appraiser unavailable during U3/U4 required quorum means DEFER/QUARANTINE.
- Split-view or inconsistent witness checkpoint means CONFLICTED.
- Policy/reference rollback or freeze means STALE/UNKNOWN.
- A verifier that cannot disclose stage-level trace is not eligible for high-assurance appraisal.
- Any change to Evidence, APE, RVPkg, MCM, target, purpose, RCT or required assurance invalidates the prior appraisal for the changed scope.
- An appraiser cannot adjudicate a dispute about its own alleged compromise.
- A reviewer with material conflict must recuse; absence of a conflict declaration is not proof of independence.
- EFA enforcement and admission ordering remain separate from appraisal resolution.

## 13. Adversarial acceptance scenarios

1. Three verifiers agree using the same poisoned RVPkg; IDM detects common source and agreement is not counted as independent.
2. Two verifiers use different code but same parser library with duplicate-key vulnerability; common dependency is exposed.
3. Verifier A treats missing PCR as UNKNOWN; B treats it as PASS; D-POLICY/D-COVERAGE hard stop.
4. Both appraisers use a stale endorsement cache; freshness and revocation evidence blocks current use.
5. Primary verifier suppresses an adverse event-log entry; stage trace and input inventory reveal D-OMISSION.
6. A third verifier is deployed by same cloud admin and CI; it does not satisfy independence requirement.
7. Two verifiers disagree only because one uses current APE and one historical APE; normalize purpose and record policy generation, do not call either automatically wrong.
8. Signed APE has a weakened threshold introduced through emergency update; governance and anti-rollback check reject unauthorized semantic change.
9. A verifier signs an IAP claiming a stage ran, but VERX/RCT evidence shows a different loaded build; output quarantined.
10. RVP publishes a correct value for one hardware stepping but verifier applies it to another; applicability fails.
11. Two vendor verifiers agree but share the same vulnerability feed and time service; residual common mode recorded.
12. One appraiser is controlled by the Evidence Producer; role conflict and independence downgrade.
13. A verifier returns PASS but omits unknown runtime plugin; MCM hard-stop.
14. Both appraisers share a poisoned test oracle; independent challenge vectors expose it.
15. A verifier freezes an old valid checkpoint to hide revocation; freshness/witness progression detects or marks UNKNOWN.
16. A relying party reuses an ALLOW result for another tenant/action; exact scope binding rejects.
17. Human reviewer approves despite unresolved critical mismatch; RP policy still blocks.
18. Verifiers disagree on cryptographic algorithm deprecation timing; ATPM and historical/current distinction resolve only bounded portions.
19. A verifier's build provenance is valid but compiler/toolchain compromised; independent build and reproducibility evidence required.
20. One appraiser is offline and cannot fetch revocation updates; U3/U4 cannot rely on stale cached state.
21. Same appraisal result is replayed with new nonce wrapper; original challenge binding fails.
22. Verifiers agree on signature validity but disagree on measurement coverage; no global PASS.
23. One policy authority and one RVP authority collude; shared governance dependency blocks claimed independence.
24. A new VPM changes parser semantics; old IAP remains historical, new appraisal gets new generation.
25. Conflict is resolved for one platform partition but not another; only proven partition may progress.
26. Attestation is valid but underlying causal Claim is unidentified; scientific gate blocks action.
27. Verifier compromise interval cannot be bounded; all potentially affected results become UNKNOWN for consequential use.
28. Data deletion prevents replay; historical receipt retained only within lawful minimum and assurance is downgraded.

## 14. P0 implementation decisions

Before implementation freeze, accountable owners must decide:
- minimum number and independence level of appraisers per use tier;
- exact threat-specific IDM inventory and cut-set methodology;
- whether IAP and stage trace are mandatory for all verifiers;
- independent source and governance for RVPkg and APE;
- independent test corpus generation and withheld challenge ownership;
- acceptable build provenance and reproducibility requirements;
- verifier runtime attestation and RCT linkage;
- dispute resolution authority and recusal/appeal rules;
- RP policy inputs and exact scope binding;
- timeout/offline/revocation behavior;
- VDR storage, witness and retention policy;
- historical re-appraisal and compromise interval adjudication;
- integration with Admission Fence/EFA without treating appraisal as permission;
- red-team tests and recovery drills.

## 15. Normative relationships

- Remote Attestation Trust-Chain and Measurement Coverage defines RATS roles, ATG, MCM, endorsements, Reference Values and attester/verifier compromise. This contract defines independent appraisal and disagreement resolution on top of that chain.
- Cross-Verifier Semantic Consistency defines VPM, VER, VRB, SMP and VDR; this contract adds IAP stage trace, IDM independence and no-majority resolution. Existing VDR remains the immutable disagreement record.
- Validation Specification Governance governs APE/VPM/schema/test corpus semantic changes and anti-rollback; this contract prohibits ad hoc policy reinterpretation during dispute resolution.
- Verifier Runtime Conformance defines RCT/RLR/RAE/VERX/FAP; IAP binds the exact runtime state and execution receipt.
- Recovery Quorum/Witness and Independent Trust Recovery govern recovery authority, witness independence and root compromise; appraisal disagreement cannot bypass those mechanisms.
- ASC/Admission/EFA remains the only authorization/dispatch enforcement boundary; IAP/VDR are evidence inputs, never bearer permission.
- Implementation Readiness Audit remains controlling; this document adds P0 dependencies and does not change NOT READY FOR IMPLEMENTATION FREEZE.

## 16. References and limitations

- IETF RFC 9334, *Remote ATtestation procedureS (RATS) Architecture*: role separation and appraisal artifact model. https://www.rfc-editor.org/rfc/rfc9334
- NIST SP 800-193, *Platform Firmware Resiliency Guidelines*: protect/detect/recover concepts. https://csrc.nist.gov/pubs/sp/800/193/final
- NIST SP 800-218, *Secure Software Development Framework*: secure build and release lifecycle inputs. https://csrc.nist.gov/pubs/sp/800/218/final
- SLSA specifications: provenance and build integrity vocabulary; provenance does not prove semantic correctness. https://slsa.dev/spec/v1.0/

These are design inputs only. They do not prove ADGI verifier independence, complete fleet inventory, correct appraisal, or implementation completion.

---

**Freeze:** Research-only. No code, tests, CI, PR, merge or deployment.


## Related research update — verifier appraisal supply-chain poisoning

Supply-chain poisoning and independent reference-value reconstruction are specified in [Verifier Appraisal Supply-Chain Poisoning and Reference-Value Revalidation](causal-transportability-verifier-appraisal-supply-chain-poisoning-and-reference-value-revalidation-v1.md). IAP/IDM/VDR must bind the exact RVR/APR/AIM generations and shared upstream dependencies; this specialization does not replace the no-majority-vote rule.


## Related research update — sensor and collection-path independence

The [Runtime Sensor Evidence Integrity, Coverage and Multi-Source Independence](causal-transportability-runtime-sensor-evidence-integrity-coverage-and-independence-v1.md) specification extends IDM/OIM dependency analysis to sensor binaries, kernel/hypervisor, hooks, event buffers, collectors, brokers, parsers, storage, time, identity and recovery. Multiple products or dashboards do not prove independent observations. Corroboration must reconcile scope, time, semantics and common-mode dependencies; no majority vote can upgrade UNKNOWN or CONFLICTED.