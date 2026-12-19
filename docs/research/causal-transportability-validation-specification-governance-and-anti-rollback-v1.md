# Validation Specification Governance and Anti-Rollback Contract v1

**Status:** Research specification only; NOT IMPLEMENTED; no implementation-freeze authorization.  
**Scope:** Governance, change control, activation, compatibility, emergency correction and anti-rollback for Validation Profile Manifests (VPM), schemas, canonicalization rules, verifier test vectors and related semantic validation policy.

## 1. Problem and threat model

The Cross-Verifier Semantic Consistency contract makes validation deterministic only relative to a declared VPM and its referenced schema, canonicalization, policy and test corpus. If an attacker or conflicted maintainer can silently alter those inputs, multiple independent verifiers may consistently execute a malicious or semantically weakened specification.

Threats include:
- unauthorized VPM/schema/test-vector modification;
- legitimate maintainer account or signing-key compromise;
- collusion among proposal, review, approval, release and registry operators;
- malicious dependency, canonicalization rule or default-value change hidden in a routine version bump;
- semantic weakening disguised as a patch/minor release;
- rollback to a formerly valid but now vulnerable profile;
- freeze/equivocation where different verifiers receive different “current” profile heads;
- emergency update used to bypass normal review and permanently broaden authority;
- test corpus poisoning, selective removal of failing vectors or expected-output manipulation;
- compromised build/release pipeline producing a profile package different from the reviewed source;
- policy/schema version mismatch causing verifier split-brain;
- retrospective reclassification of historical evidence under a new profile without preserving the old interpretation.

The governance objective is not to make specification maintainers infallible. It is to make the authority, change, review, activation and historical effects of every normative change explicit, bounded, auditable and independently checkpointed.

## 2. Normative invariants

1. **Specification authority is typed and bounded:** a role may propose, review, approve, publish or activate only within an explicitly assigned scope.
2. **No self-approval:** proposer cannot be sole semantic reviewer or sole activation authority for a material change.
3. **No hidden semantic change:** every change is classified by machine-readable impact declaration and independent semantic review.
4. **No version-number trust:** a higher version or later timestamp does not establish legitimacy or correctness.
5. **No rollback by default:** active generation and sequence are monotonic within a trust domain; rollback requires a new forward recovery generation with explicit justification.
6. **No silent test-vector deletion:** removed, weakened or reclassified vectors remain visible with reason, predecessor digest and approval evidence.
7. **No policy/schema split-brain:** a validation profile pins exact schema, canonicalization, test corpus, algorithm policy and verifier compatibility set.
8. **No retrospective overwrite:** historical VPMs, approvals, release artifacts and validation reports remain immutable; corrections append new records.
9. **Emergency authority is narrower, not broader:** emergency changes may add containment or hard-stop behavior, but cannot silently lower acceptance thresholds or create new ALLOW scope.
10. **Independent transparency is not approval:** witness/checkpoint evidence detects equivocation and rollback; it does not confer semantic authority.
11. **Activation is distinct from approval:** an approved candidate is not active until the required release, checkpoint and verifier adoption conditions are met.
12. **Unknown governance state fails closed by use tier:** U3/U4 cannot rely on an unverified, forked, stale or ambiguously activated profile.

## 3. Governance roles and separation

Define distinct role capabilities; one natural person or organization may hold multiple roles only where the declared independence policy permits and conflict-of-interest controls are evidenced.

- **Specification Proposer (SP):** submits change proposal, rationale, diff, impact declaration and migration plan; cannot approve own proposal.
- **Semantic Reviewer (SR):** assesses meaning, invariants, scope, backward compatibility, causal/scientific implications and misuse cases.
- **Security Reviewer (SeR):** assesses parser/canonicalization attacks, crypto downgrade, rollback, dependency and release risks.
- **Test Corpus Steward (TCS):** maintains vector provenance, expected outcomes and coverage; cannot unilaterally delete adverse vectors.
- **Independent Challenger (IC):** attempts adversarial interpretation, differential parsing and downgrade/rollback challenges; must be outside critical shared-dependency cut set where feasible.
- **Normative Approval Authority (NAA):** authorizes exact candidate digest and classified impact scope under a published mandate.
- **Release Authority (RA):** builds/publishes the approved immutable artifact; cannot change reviewed content.
- **Transparency Witness Set (TWS):** checkpoints proposal, approval, release and activation records; does not decide semantic correctness.
- **Verifier Operator (VO):** adopts an activated profile and reports exact deployed digest; cannot declare a different digest equivalent without a new record.
- **Emergency Specification Authority (ESA):** may issue narrowly scoped emergency containment profile under pre-authorized policy; cannot self-authorize broad semantic relaxation.

Role appointment and mandate are separate evidence from login identity. Authentication proves a session or key relationship only; it does not prove that the principal currently holds the required governance role or is free of compromise.

## 4. Typed change classes

Every change proposal MUST include a machine-readable change classification. A change that affects multiple classes inherits the strictest applicable review and activation requirements.

### C0 — Editorial/non-normative
Formatting, spelling, examples explicitly marked non-normative, or link corrections with no change to normative meaning. Requires automated diff check and one reviewer; if semantic ambiguity is plausible, reclassify to C1.

### C1 — Clarification with no intended semantic change
Clarifies existing rule without changing accepted/rejected inputs or outcomes. Requires semantic reviewer, test-vector regression and explicit equivalence statement. If reasonable implementations could change outcomes, treat as C2.

### C2 — Normative compatible extension
Adds optional fields or new behavior that old conforming verifiers can safely ignore without changing old-object interpretation. Requires semantic and security review, compatibility matrix, test vectors and bounded rollout.

### C3 — Normative behavior change
Changes parsing, defaults, required fields, signature coverage, scope, validation stage, semantic invariants, accepted algorithms, numerical tolerance or historical interpretation. Requires full independent review, new VPM generation, migration proof and explicit revalidation impact analysis.

### C4 — Security-critical correction or emergency containment
Fixes exploitable weakness, compromised rule, parser differential, crypto downgrade or unsafe acceptance. Requires emergency path or full C3 review depending urgency. Containment may immediately restrict or block; it must not broaden acceptance.

### C5 — Deprecation/retirement
Marks schema, algorithm, verifier, vector suite or profile as no longer acceptable for new objects or current use. Requires replacement path, transition window, historical validation rule and affected-object inventory. Deprecation is not identical to compromise.

A proposal cannot self-select a weaker class. Independent reviewers may escalate the class. Disagreement over class is resolved at the stricter class until adjudicated.

## 5. Normative Change Proposal (NCP)

Every change is an immutable NCP containing:
- proposal ID, parent VPM digest/generation and target generation;
- proposer identity, current role appointment and mandate evidence;
- exact source diff and canonical package digest;
- C0–C5 classification and field/rule-level semantic impact map;
- threat model and abuse cases;
- schema/canonicalization/parser/test corpus changes;
- accepted/rejected input and output behavior before/after;
- compatibility matrix for supported verifier versions;
- migration/rollback (forward recovery) plan;
- affected Claim/Revision/object classes and estimated inventory boundary;
- historical interpretation policy and whether revalidation is required;
- privacy/retention implications for new fields and test fixtures;
- reviewer assignments, conflicts, recusals, dissent and challenge results;
- approval policy version, quorum identities and scope;
- release artifact recipe, builder dependencies and expected digest;
- activation conditions, rollout gates, expiry/transition dates and residual unknowns.

NCP must bind all attachments by digest. A changed attachment invalidates prior review and approval; it creates a new proposal revision and restarts the required gates.

## 6. Review and approval rules

Approval applies to the exact NCP digest, target VPM digest, change class and scope. No approval transfers to a changed artifact.

Baseline review policy:
- C0: one independent editorial reviewer; proposer cannot be sole reviewer.
- C1: at least one SR and regression vectors.
- C2: SR + SeR + TCS review; compatibility and adversarial tests.
- C3: SR + SeR + IC + TCS; NAA approval under a threshold policy with role and dependency independence checks.
- C4: ESA containment authority plus independent post-incident review; emergency approval cannot permanently replace C3 review.
- C5: SR + SeR + NAA; inventory/transition review and explicit historical behavior.

For consequential U3/U4 validation profiles, approval threshold and independence constraints must be configured by an accountable governance owner; this specification intentionally does not invent a universal signer count. The quorum policy must state:
- eligible roles and mandate scope;
- threshold and maximum tolerated unavailable/compromised signers;
- shared-dependency exclusions and conflict-of-interest rules;
- whether distinct legal entities, personnel, identity providers, KMS/HSM, build and witness domains are required;
- recusal and replacement rules;
- challenge/appeal window;
- emergency exception and expiry.

A numerical quorum without dependency independence is not an independent approval. A witness quorum proves checkpoint observations under its policy, not the legitimacy of NAA.

## 7. Test corpus governance

Test vectors are normative evidence and must be governed like specifications.

Each vector binds:
- stable vector ID and immutable input bytes/digest;
- expected stage-level outcomes and normalized semantic result;
- rationale and normative clause;
- origin (hand-authored, generated, fuzz-derived, incident-derived or external);
- generator/tool/build identity if generated;
- review and approval history;
- privacy/license/sensitivity classification;
- status (ACTIVE, SUPERSEDED, DEPRECATED, QUARANTINED, INVALIDATED) and reason;
- predecessor/successor relation and corpus generation.

Rules:
1. A vector cannot be deleted from history; removal from active suite is a typed state transition with rationale and approval.
2. Expected output changes require a semantic-change record, not a bulk snapshot refresh.
3. A vector generated by the implementation under test is not independent evidence; it requires separately reviewed expected behavior.
4. Incident-derived regression cases must preserve a privacy-minimized reproducer and disclose when payload erasure limits replay.
5. Coverage counts alone do not prove semantic completeness; adversarial gap analysis and independent challenge are required.
6. Mutations to generator, corpus, expected outputs or selection filters are part of the normative diff.
7. Test suite success proves conformance to the suite, not correctness of the specification or absence of unknown attacks.

## 8. Release and activation protocol

Use a staged, immutable pipeline:

1. **PROPOSED:** NCP and exact candidate digest are recorded.
2. **REVIEWED:** required semantic/security/test/challenge reports bind the same digest.
3. **APPROVED:** NAA signs exact digest, class, scope, generation and policy version.
4. **BUILT:** isolated release pipeline produces artifact; provenance binds source tree, build recipe, dependencies, builder and output digest.
5. **PUBLISHED:** immutable registry stores artifact; transparency checkpoint records proposal, approvals, build provenance and release digest.
6. **ACTIVATION_PENDING:** verifiers receive candidate and verify checkpoint, trust, compatibility and rollout policy.
7. **ACTIVE:** activation record binds exact artifact digest, effective time interval, verifier fleet/partition coverage and checkpoint receipt.
8. **SUPERSEDED / DEPRECATED / QUARANTINED:** later state is appended; prior generation remains historically addressable.

Approval is not activation. Published is not active. A profile is not globally active merely because one registry or verifier reports it active. If verifier adoption is partial, status must be partitioned and report exact coverage.

No verifier may silently fetch “latest”. It must pin an approved generation/digest, verify anti-rollback state and report deployed profile identity. Unknown or split-head state blocks U3/U4.

## 9. Anti-rollback, freeze and equivocation controls

Maintain separate monotonic values:
- governance generation;
- VPM generation;
- schema/canonicalization generation;
- test corpus generation;
- release sequence;
- activation sequence;
- verifier adoption sequence.

They are distinct counters and must not be collapsed into one integer. Each checkpoint binds the tuple and all relevant digests.

Controls:
- append-only governance ledger with signed checkpoints;
- independently operated witness observations and gossip;
- verifier-pinned minimum accepted generations/checkpoints;
- explicit detection of sequence gaps, same-sequence/different-digest equivocation and stale heads;
- protected offline or independently administered recovery checkpoint;
- monotonic activation records at verifier/partition boundaries;
- release artifact digest verification before execution;
- freeze detection using independent freshness challenges, not sequence monotonicity alone.

A higher sequence does not prove completeness if events can be omitted. A consistent Merkle log does not prove all proposals or side-channel releases were submitted. Governance must maintain inventory of registries, mirrors, package channels, offline bundles and verifier update paths. If inventory closure is open, global activation status is UNKNOWN.

Rollback to a prior profile is prohibited as a state reversal. If a new profile is defective, issue a forward corrective profile generation that explicitly reactivates a prior semantic ruleset by digest under current approval and security policy. The new generation must record why re-use is safe, which vulnerabilities remain, and which objects require revalidation.

## 10. Emergency change and containment

Emergency change authority exists to reduce harm, not to accelerate ordinary feature delivery.

Permitted immediate actions:
- block a vulnerable parser/profile;
- disable a compromised algorithm for new validation;
- quarantine affected verifier builds;
- narrow use tiers or scope;
- require revalidation;
- freeze activation pending trust recovery.

Not permitted through emergency path:
- weaken semantic checks;
- widen accepted scope or default permissions;
- delete adverse vectors or historical reports;
- silently reinterpret old evidence;
- bypass current authority, EFA or privacy obligations;
- make emergency status indefinite.

Emergency package must include incident ID, affected VPM/build/scope, evidence basis, exact hard-stop or narrowing action, issuer mandate, nonce, expiry, checkpoint and independent review deadline. If review deadline expires without full ratification, emergency profile remains containment-only or transitions to blocked; it does not auto-promote.

## 11. Compatibility and historical interpretation

For each profile transition, publish a matrix across:
- object/schema version;
- canonicalization/parser version;
- cryptographic suite;
- verifier build range;
- test corpus generation;
- policy snapshot;
- permitted use tiers;
- required migration and revalidation.

Compatibility labels:
- BYTE_COMPATIBLE;
- PARSE_COMPATIBLE;
- SEMANTICALLY_COMPATIBLE_WITHIN_SCOPE;
- VALIDATION_RESULT_COMPATIBLE;
- CURRENT_USE_COMPATIBLE;
- INCOMPATIBLE;
- UNKNOWN.

These labels are separate. A parser-compatible schema may still alter scientific meaning. A historically valid signature may no longer be admissible for current use. A profile can be accepted for U0 historical inspection while prohibited for U3/U4.

Never silently re-evaluate historical evidence under the new VPM and overwrite the old result. Create a new VER/HVD and, if semantic meaning changes, a new Claim Revision with links to predecessor and reason.

## 12. Governance compromise and recovery

If proposer/reviewer/approval/release/witness/control plane is suspected compromised:
1. identify affected role appointments, keys, sessions, registries, builds and time intervals;
2. freeze new normative activation for affected scope;
3. preserve NCP, review, dissent, approvals, artifacts and checkpoints;
4. create typed governance-compromise event and impact closure;
5. re-establish governance authority from independent recovery anchors;
6. issue new governance generation and policy manifest;
7. re-evaluate proposals and activations within compromise interval;
8. publish a new forward profile generation and explicit historical adjudications.

Do not infer that every prior profile is malicious merely because a maintainer was compromised; determine the bounded impact. Conversely, do not presume prior releases safe merely because their signatures verify.

If all governance and recovery anchors are jointly compromised, the system cannot internally decide who is legitimate. Keep consequential activation suspended until external, independently established governance bootstrap.

## 13. Status model

Proposal lifecycle:
- DRAFT;
- PROPOSED;
- UNDER_REVIEW;
- CHALLENGED;
- APPROVED;
- REJECTED;
- WITHDRAWN;
- SUPERSEDED.

Release/activation lifecycle:
- NOT_BUILT;
- BUILT_UNVERIFIED;
- PUBLISHED_UNACTIVATED;
- ACTIVATION_PENDING;
- ACTIVE_PARTITIONED;
- ACTIVE;
- DEPRECATED;
- QUARANTINED;
- REVOKED_FOR_NEW_USE;
- HISTORICAL_ONLY;
- ACTIVATION_UNKNOWN.

Governance assurance:
- GOVERNANCE_CLOSED_MACHINE_BOUNDED;
- GOVERNANCE_ATTESTED_BOUNDED;
- GOVERNANCE_PARTIAL;
- GOVERNANCE_OPEN;
- GOVERNANCE_COMPROMISED.

Proposal status, release status and governance assurance are independent axes. An APPROVED proposal can be PUBLISHED_UNACTIVATED; an ACTIVE profile can later be QUARANTINED; a profile can remain HISTORICAL_ONLY while its governance assurance is COMPROMISED.

## 14. Use-tier gates

- **U0:** preserve historical profile, approvals and disagreement history; show current governance status and limitations.
- **U1:** explain exact profile and activation status; distinguish proposed, approved, published and active.
- **U2:** recommendations disclose pending changes, deprecations and unresolved governance issues.
- **U3:** require verified active digest, valid mandate, non-forked checkpoint, required review evidence, current compatibility and no unresolved governance compromise in affected scope.
- **U4:** additionally require independent governance and release domains, verifier adoption coverage, anti-rollback/freshness evidence, tested emergency containment and explicit reauthorization.

An emergency hard-stop may apply immediately. An emergency relaxation never grants U3/U4 permission.

## 15. Adversarial acceptance scenarios

1. Proposer attempts to approve own C3 change; rejected.
2. C1 clarification changes parser output on a boundary input; automatically escalated to C2/C3.
3. Patch version silently changes default value; classification mismatch blocks activation.
4. Test vector that exposed a bug is removed; immutable history and corpus diff reveal deletion.
5. Expected outputs are regenerated using the implementation under test; independence warning blocks acceptance as sole oracle.
6. NAA quorum members share a compromised IdP; independence policy fails.
7. Witness quorum signs a checkpoint for an unauthorized semantic change; checkpoint does not confer approval.
8. Registry serves different VPM heads to two verifier groups; split-head detected and U3/U4 blocked.
9. Old vulnerable VPM is replayed with lower generation; verifier-pinned checkpoint rejects rollback.
10. New generation reuses old semantics after a bug; forward reactivation requires new approval and vulnerability analysis.
11. Release artifact digest differs from approved source candidate; activation denied.
12. Emergency authority attempts to widen accepted inputs; policy rejects emergency semantic relaxation.
13. Emergency block expires without ratification; it does not auto-promote to ordinary active profile.
14. Schema update changes estimand interpretation; C3 and new Claim Revision required.
15. New vector suite omits an entire parser edge class; independent challenge identifies coverage gap.
16. Reviewer conflict of interest is discovered after activation; governance compromise impact analysis is opened.
17. Historical result is overwritten with new verifier output; immutable VER/HVD requirement rejects.
18. Verifier fleet has mixed profile generations; activation coverage is partitioned, not globally ACTIVE.
19. Sequence is monotonic but registry has frozen; independent freshness challenge detects stale head.
20. All recovery anchors are compromised; system remains suspended pending external bootstrap.
21. A C0 editorial change modifies normative example relied upon by implementations; reclassification required.
22. A C5 deprecation marks algorithm deprecated but fails to define historical verification; release is incomplete.
23. A new VPM is signed by authorized NAA but has no transparency checkpoint; activation remains pending.
24. Two profiles are semantically compatible only for one object class; compatibility is scope-limited.
25. A new policy is activated while some verifiers cannot fetch it; affected partitions become UNKNOWN, not implicitly old-policy PASS.

## 16. P0 owner decisions

Before implementation freeze, accountable owners must define:
- governance charter, legal/organizational mandate and role appointment process;
- C0–C5 classification authority and escalation path;
- NAA/ESA threshold policies, independence requirements and recusal rules;
- proposal/review/challenge/appeal windows and disclosure policy;
- test corpus stewardship, privacy minimization and external challenge access;
- immutable registry, transparency witness and anti-rollback trust anchors;
- build/release separation and artifact provenance requirements;
- verifier pinning, rollout, partition coverage and freshness requirements;
- emergency expiry and ratification deadlines;
- historical compatibility and revalidation policy;
- governance-compromise recovery anchors and external bootstrap procedure;
- U0–U4 activation gates and accountable risk acceptance.

## 17. Normative relationships

- Cross-Verifier Semantic Consistency defines VPM/VER/VRB/SMP/VDR and validation behavior; this contract governs who may change VPM and how changes become active.
- Long-Term Proof Preservation defines EPM/ATPM/ARR/HVD; this contract governs profile deprecation, historical validation policy and archive interpretation changes.
- CREP/Conflict Verifiability provides bounded proof completeness; this contract makes governance proposal, approval and release records part of that proof boundary without claiming universal completeness.
- Cross-Generation Revocation defines late authority and policy events; governance compromise and policy supersession remain typed and cannot resurrect retired authority.
- Recovery Quorum/Witness Intersection defines signer/witness independence; this contract applies those controls to normative specification governance.
- Decision Risk Policy and Admission/EFA remain the action authority; a profile approval or activation never grants business-action permission.

## 18. References and limitations

- IETF RFC 9120, *Requirements for an Automatic Certificate Management Environment (ACME) Profile* is not a specification-governance standard; avoid treating protocol automation as semantic governance.
- The IETF SCITT architecture provides transparency concepts for signed statements and append-only receipts, but transparency does not decide the truth or legitimacy of a specification change. https://datatracker.ietf.org/doc/draft-ietf-scitt-architecture/
- NIST SP 800-218, Secure Software Development Framework, informs secure development/release controls but does not establish semantic correctness. https://csrc.nist.gov/pubs/sp/800/218/final
- W3C Process Document provides an example of formal standards change governance and review/appeal processes; ADGI must define its own accountable charter. https://www.w3.org/policies/process/
- RFC 9162 Certificate Transparency v2 informs append-only log proofs and monitoring; it does not prove all changes were submitted or that a logged change was authorized. https://www.rfc-editor.org/rfc/rfc9162

These references are design inputs only. They do not certify ADGI governance, establish legal legitimacy, prove independence or indicate implementation completion.

---

**Freeze:** Research-only. No code, tests, CI, PR, merge or deployment.


## 19. Runtime adoption and execution conformance

The [Verifier Runtime Conformance and Adoption Proof Contract v1](causal-transportability-verifier-runtime-conformance-and-adoption-proof-v1.md) defines RCT/RDM/RAE/RLR/VERX/FAP evidence for proving which approved profile tuple is actually loaded and executed by each verifier. Governance approval and registry publication do not prove runtime adoption; active status is bounded by attested node/partition coverage, freshness and inventory closure.


## 22. Independent appraisal of normative and policy state

The [Independent Appraisal and Verifier Disagreement Resolution Contract v1](causal-transportability-independent-appraisal-and-verifier-disagreement-resolution-v1.md) requires independent appraisal to pin APE/VPM/schema/test-corpus generations and forbids dispute handlers from retroactively changing normative semantics to validate an output. Policy approval, publication and runtime adoption remain separate proofs.



## Related research update — monitor, detector and audit governance

See [Continuous Assurance Governance, Monitor Integrity, Independent Audit and Accountability Contract v1](causal-transportability-continuous-assurance-governance-monitor-integrity-independent-audit-and-accountability-v1.md). Changes to PRAP thresholds, monitor sets, sampling, detector models, reference values, labels and blind test corpora are normative or policy changes: submit exact-digest NCPs, classify impact, preserve old vectors and failed runs, independently review conflicts, approve and activate separately, and enforce anti-rollback. Emergency changes may contain, narrow or hold; they may not silently weaken acceptance thresholds, suppress adverse findings or broaden ALLOW. Monitor owners cannot be sole test-corpus stewards or approvers of their own threshold changes.
