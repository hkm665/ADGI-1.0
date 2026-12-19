# Independent Trust Recovery and Root Compromise Protocol v1

**Status:** Research-only normative proposal for named-owner review. Not implemented, tested or security-certified.
**Branch:** chatgpt/causal-transportability-spec-20261219
**Depends on:** Cross-Source Snapshot Closure; Typed Authority Event Enforcement; Enforcement Directive Completeness/Recovery; P0 Authority Scope/Revocation; Epoch Snapshot Protocol.
**Purpose:** Recover from trust-root, signing-key, authority-service, validator, transparency-witness or recovery-anchor compromise without allowing the compromised trust domain to certify its own replacement.

## 1. Executive conclusion

A root-recovery protocol cannot be bootstrapped solely by the root it is intended to replace. Normal rotation and catastrophic recovery are different protocols.

- **Routine rotation:** preserve cryptographic continuity from the currently trusted root to the next root. A TUF-like sequential chain is appropriate: each next root version is authorized by the previous-root threshold and the candidate new-root threshold, with strict version progression and expiry/freshness checks.
- **Emergency re-rooting after root compromise:** the old root may no longer be trusted to authorize anything. Recovery therefore requires an independent recovery authority and trust path established before the incident, protected outside the compromised root's administrative, key-storage and operational domains.

If both the operational root quorum and all independent recovery anchors are compromised, there is no cryptographic self-recovery. ADGI must remain quarantined until external governance re-establishes trust through a separately authenticated out-of-band bootstrap. A new key signed only by a compromised root is not recovery.

Re-rooting restores the ability to authenticate future trust metadata; it does not make historical signatures, causal claims or decisions valid. Affected historical evidence requires separate interval analysis and revalidation.

## 2. Threat and compromise taxonomy

Do not collapse these incidents into one generic trust-revoked event.

| Incident class | Potentially compromised | Default response |
|---|---|---|
| LEAF_KEY_COMPROMISE | One signer/attestor key | Scope to key, role, purpose and compromise interval |
| ISSUER_SERVICE_COMPROMISE | CA/attestation issuer service | Quarantine issuer generation; enumerate affected issuance |
| VALIDATOR_COMPROMISE | Validator build/configuration or operator | Re-evaluate outputs from affected build/scope |
| TRUST_ROOT_COMPROMISE | Root signing quorum or root metadata control | Stop root-authorized changes; emergency re-root |
| RECOVERY_ANCHOR_COMPROMISE | Independent recovery keys/quorum | Quarantine recovery channel; no self-authorized replacement |
| WITNESS_OR_LOG_COMPROMISE | Transparency witness/log/monitor | Mark consistency and freshness UNKNOWN; compare independent witnesses |
| AUTHORITY_DATA_CORRUPTION | Trust registry/index/checkpoint data | Rebuild from authenticated independent checkpoint and event history |
| GOVERNANCE_QUORUM_COMPROMISE | Human/organizational approval process | Suspend consequential use; external governance reconstitution |

Each incident binds authority generation, key/role/build, exact scope, first-known and last-known-good checkpoints, discovery time, estimated compromise interval, evidence basis and confidence class. Discovery time is not compromise start time.

## 3. Trust domains and role separation

Define distinct trust domains; do not make one root key hierarchy authorize all of them.

1. **Operational Trust Root (OTR):** signs ordinary issuer, validator and trust metadata.
2. **Recovery Authority (RA):** authorizes emergency quarantine, trust-root replacement and recovery-generation transitions only. It cannot issue ordinary attestations, policy grants, scientific approvals or dispatch permits.
3. **Governance Authority (GA):** authorizes organizational recovery procedure and separation-of-duty requirements. It cannot silently mint cryptographic signatures for source authorities.
4. **Transparency Witness Set (TWS):** independently observes and co-signs checkpoint roots/consistency statements. Witnesses do not authorize trust roots or operational actions.
5. **Execution Fence Authority (EFA):** enforces authenticated recovery/revocation directives for its execution partition; it does not decide which root is scientifically or organizationally trusted.

Independence is a failure-domain property, not merely different key names. RA shares must not be stored in the OTR's KMS, cloud account, administrators, CI pipeline, backup domain or online signing service. Witnesses should be operated by distinct organizations or administrative domains where warranted. Exact quorum and separation policy require owner approval.

## 4. Routine root rotation

For non-emergency rotation, adopt this research baseline:
- each root metadata version is immutable, numbered and expires;
- clients persist the highest accepted version and checkpoint outside rollback-prone cache;
- update proceeds through every intermediate version; do not skip a link;
- version N+1 is signed by the threshold defined by trusted root N and the threshold defined by candidate root N+1;
- each signer contributes at most one signature to a threshold;
- reject rollback, unexpected version jumps and expired/frozen metadata;
- publish a consistent metadata snapshot and independent witness checkpoint;
- preserve old metadata and signatures for audit, but do not use expired root metadata as current authorization.

This adapts TUF's root-update model; it does not claim TUF solves ADGI's multi-authority or causal evidence problems.

## 5. Emergency recovery: containment and re-root

### 5.1 Phase A — containment

When root compromise is suspected, do not wait for complete forensics before containing consequential use.

1. Publish ROOT_COMPROMISE_SUSPECTED or TRUST_DOMAIN_QUARANTINE through an independent available control path.
2. Freeze ordinary OTR root updates, issuer changes, validator approvals and new trust-dependent U3/U4 admission.
3. EFA installs scoped HARD_BLOCK barriers through TED → ICP → EFA fence. If impact completeness is unknown, apply an explicit conservative parent barrier and report PARTIALLY_FENCED until coverage is proven.
4. Preserve old root metadata, signatures, transparency proofs, validator outputs, event logs, checkpoints and time evidence immutably.
5. Mark trust COMPROMISE_SUSPECTED / UNKNOWN; do not invent an exact compromise timestamp.
6. Permit only narrowly scoped U0 historical inspection, clearly labeled under-investigation; no new use or action authorization.
7. Record each partition's fence receipt. No global quarantine claim without complete coverage or a protective root barrier.

Containment is monotonic: loss of an online service cannot silently restore the previous root as trusted.

### 5.2 Phase B — emergency re-root authorization

The RA authorizes a new trust generation using a pre-established, offline, independently administered threshold. The recovery statement binds:
- incident ID and prior trust-domain ID;
- old root digest/version and compromised generation;
- new root digest/version and new generation;
- monotonic recovery epoch and unique recovery nonce;
- affected roles, keys, services, validator builds and exact scope;
- first-known/last-known-good checkpoints and compromise interval semantics;
- affected source event ranges and evidence inventory root;
- new signer threshold/capabilities and expiry;
- witness set and checkpoint policy;
- exact EFA partitions requiring barriers and their receipts;
- recovery plan, independent reviewers and governance authorization;
- explicit disposition of prior signatures: retained, rejected or conditionally revalidated.

The recovery statement is signed by the independent RA threshold and separately attested by required GA approvers and TWS witnesses. These are distinct assertions: cryptographic authorization, organizational authorization and independent observation. One signature must not count in multiple roles.

### 5.3 Client acceptance

A client accepts emergency generation G+1 only if:
- it has a pinned RA trust anchor from before the incident, or a separately authenticated out-of-band bootstrap;
- RA threshold and signer independence validate;
- recovery epoch/nonce are fresh and exceed persisted monotonic state;
- new root metadata and capabilities validate against the recovery statement;
- witness checkpoint and consistency evidence meet policy;
- affected EFA barrier coverage is complete for the client's scope, or the client remains blocked;
- no unresolved checkpoint rollback, equivocation or sequence gap applies.

A client that never pinned the RA anchor cannot learn it safely from the compromised OTR. It needs a separately authenticated bootstrap channel, such as a managed-device trust store, signed offline recovery media or owner-approved human verification ceremony. That bootstrap mechanism is itself part of the trust root and must be governed and audited.

## 6. Recovery fork, split-view and witness rules

A compromised root may sign two incompatible successor roots. Prevent clients from independently accepting different histories:
- every recovery generation binds prior accepted root digest, recovery epoch and incident ID;
- witnesses sign the same canonical recovery checkpoint digest and monotonically increasing tree/sequence state;
- clients require configured witness quorum and verify consistency from their last trusted checkpoint;
- monitors compare witnessed checkpoints and raise an equivocation incident when the same sequence/epoch has different digests;
- no client accepts "latest by timestamp" as a fork-resolution rule;
- unresolved witness disagreement means TRUST_FORK_UNKNOWN, blocks consequential use and requires independent governance resolution.

Witnesses make equivocation detectable only if sufficiently independent and clients actually compare their statements. A transparency log without monitoring/gossip does not guarantee timely detection.

## 7. Historical signature and evidence adjudication

Re-rooting does not retroactively bless or invalidate all old evidence. Classify each affected artifact separately:

- VALIDATED_PRE_COMPROMISE: independently proven signed before a defensible last-known-good boundary, under then-authorized key/build and intact log/checkpoint.
- INVALID_WITHIN_COMPROMISE_SCOPE: signature/attestation falls within a confirmed compromise interval and affected role/scope.
- UNCERTAIN_COMPROMISE_INTERVAL: event time overlaps an unknown or uncertain compromise boundary.
- REVALIDATED_UNDER_NEW_ROOT: artifact independently re-attested or recomputed under the new trust generation; preserve link to original.
- HISTORICAL_ONLY: retained for audit but not accepted for current scientific/decision use.
- UNVERIFIABLE: required provenance, checkpoint, witness or time evidence is missing.

Do not infer VALIDATED_PRE_COMPROMISE from timestamp alone. Require trusted timestamp evidence, transparency inclusion/consistency, issuer scope and absence of applicable retroactive compromise. If clock uncertainty overlaps the compromise boundary, classify uncertain.

Scientific validity is a separate axis. A signature can be authentic while causal assumptions are wrong; a compromised attestor does not prove every scientific statement false. Affected claims must pass their own evidence dependency, identification, support, sensitivity and SCC closure review.

## 8. Validator and service rebuild

If a validator binary/build or service is compromised:
1. identify exact build digest, configuration, dependencies, operator scope and time interval;
2. enumerate outputs through a fixed source snapshot and ICP;
3. fence affected certificates/claims with typed effects;
4. preserve prior outputs and proofs;
5. produce a new independently reviewed validator build and test corpus;
6. recompute affected validation results from immutable inputs;
7. compare old/new results and classify changed outputs;
8. issue new revisions/attestations; do not mutate old certificates in place.

A new validator cannot validate itself as trusted merely by embedding its own build hash. Its build provenance, review and release authorization must be rooted in independent roles.

## 9. Recovery lifecycle and state model

Trust-domain recovery:
INCIDENT_OPEN → CONTAINMENT_PREPARED → FENCE_PENDING → QUARANTINED_ALL / PARTIALLY_QUARANTINED → RECOVERY_AUTHORIZED → ROOT_PUBLISHED → WITNESSED → CLIENTS_RECONCILED → REVALIDATION_IN_PROGRESS → RECOVERED_FOR_NEW_USE

Exceptional states:
TRUST_FORK_UNKNOWN, RECOVERY_ANCHOR_UNAVAILABLE, RECOVERY_ANCHOR_COMPROMISED, RECOVERY_AUTHORIZATION_REJECTED, PARTITION_COVERAGE_UNKNOWN, HISTORICAL_ONLY, RECOVERY_ABORTED.

RECOVERED_FOR_NEW_USE applies only to the new generation and explicitly approved scope. It does not erase the incident, restore every old certificate or imply all historical claims have been revalidated.

## 10. Recovery invariants

1. Compromised OTR cannot authorize its own emergency replacement.
2. RA cannot issue ordinary attestations, policy grants or dispatch permits.
3. Routine rotation and emergency re-root are different flows.
4. No root generation moves backwards; recovery epoch/nonce are persisted outside rollback domain.
5. No client trusts a new root learned solely from the compromised channel.
6. No global recovery/quarantine success without complete scope and EFA partition coverage.
7. No witness quorum is treated as root authorization; witnesses attest observation/consistency only.
8. No valid signature is treated as proof of scientific correctness or business authorization.
9. No historical evidence is automatically upgraded by new root publication.
10. No clock timestamp alone resolves a compromise interval.
11. No recovery operation clears an existing EFA barrier without a specific BRD and fresh evaluation.
12. If OTR and all independent RA/bootstrap anchors are compromised, remain quarantined pending external trust re-establishment.

## 11. Future acceptance scenarios (not executed)

1. Routine root rotation succeeds only with old-root and new-root thresholds.
2. New root is self-signed but lacks old-root authorization during routine rotation; reject.
3. Old root quorum is compromised; it attempts to authorize attacker root; emergency path rejects it.
4. RA threshold shares the compromised KMS/admin domain; independence audit fails.
5. Emergency recovery has valid RA signatures but missing governance approval; do not publish for consequential use.
6. One principal is counted under two role labels; threshold independence fails.
7. Client missed several routine root versions; it verifies each intermediate link.
8. Client has no pinned RA anchor; it refuses online bootstrap through compromised OTR.
9. Two conflicting recovery roots are shown at same epoch; witness equivocation triggers TRUST_FORK_UNKNOWN.
10. Witness quorum unavailable; U3/U4 remain blocked; historical U0 may inspect stored evidence with warning.
11. Root key compromise interval unknown; ambiguous signatures become UNCERTAIN_COMPROMISE_INTERVAL.
12. A signature predates discovery but overlaps possible compromise start; it is not automatically accepted.
13. Validator build compromise affects only outputs in its proven scope/time interval.
14. New validator produces different output; old revision remains immutable and both results are linked.
15. New root is published but EFA partition coverage is partial; state remains PARTIALLY_QUARANTINED.
16. Recovery succeeds for one tenant/domain; unrelated domains are not implicitly upgraded.
17. EFA restores from old backup during recovery; external checkpoint prevents rollback.
18. RA anchor is compromised; system does not use it to authorize its own replacement.
19. All recovery anchors are compromised; system remains quarantined pending external re-bootstrap.
20. New root is healthy but an old SCC has invalid scientific support; root recovery does not upgrade the SCC.
21. Recovery is interrupted after some EFA fences commit; committed barriers remain and retry is idempotent.
22. Provider request was handed off before incident discovery; preserve non-recallable boundary and provider receipt status.

## 12. Owner decisions required

- What is the independent RA custody model and offline quorum?
- Which organizations/roles qualify as independent keyholders and witnesses?
- What threshold and separation-of-duty policy applies to normal vs emergency operations?
- What managed-device or offline bootstrap channel is approved?
- What witness quorum, gossip interval and split-view response are required?
- What retention policy applies to root history, incident evidence and historical signatures?
- Which incident classes require global vs scoped quarantine?
- Which U0 historical access is permitted during root compromise?
- What time sources and uncertainty bounds support historical adjudication?
- Who may declare RECOVERED_FOR_NEW_USE, and for which scope/use class?

All values remain research recommendations pending named-owner approval. Overall readiness remains NOT READY.

## 13. Quorum and collusion closure

The existence of a separate Recovery Authority, Governance Authority and Witness Set does not prove that they are independent. Threshold mathematics, failure-domain graph analysis, signer role separation, witness quorum intersection, client-pinned witness policy and the impossibility boundary under total external-anchor capture are specified in [Recovery Quorum, Collusion Resistance and Witness Intersection Contract v1](causal-transportability-recovery-quorum-collusion-witness-intersection-v1.md). Recovery must not be considered authorized merely because a threshold signature verifies; the quorum-policy version and independence evidence are part of the recovery manifest.

## 14. Common dependency compromise

Recovery Authority independence also depends on transitive identity, build, time, network and storage dependencies. The IdP, verifier build, trusted-time and common-mode compromise contract is specified in [Common-Dependency Compromise: Identity, Build and Time Trust Contract v1](causal-transportability-common-dependency-identity-build-time-compromise-v1.md). If any of these planes is compromised, re-rooting must pause or remain scoped until affected signer identity, validator artifacts, chronology and witness state are independently re-established.

## 15. Clean-room reconstruction and reactivation

Emergency re-root establishes a replacement trust anchor but does not, by itself, establish that IdP records, operator roles, source code, build tools, validator artifacts, time history or client state are uncontaminated. The post-containment reconstruction and scoped reactivation protocol is specified in [Clean-Room Trust Reconstitution and Contamination-Free Bootstrap Protocol v1](causal-transportability-clean-room-trust-reconstitution-bootstrap-v1.md). Re-root and reconstitution remain separate gates; a new root cannot bless inherited old state automatically.

## 16. Research references and limits

- TUF root update protocol: sequential root metadata updates; each new root is checked against thresholds from both the currently trusted root and candidate root; version progression prevents rollback. This is a routine continuity protocol, not sufficient when the old root quorum itself is compromised. https://github.com/theupdateframework/specification/blob/master/tuf-spec.md
- Sigstore security and threat models: distributed root keyholders, TUF-based root distribution, transparency logging/monitoring, and explicit limits when the root of trust itself is compromised. Sigstore's threat model notes administrators cannot recover if control of the root of trust is lost; this motivates a genuinely independent pre-established recovery anchor rather than circular self-recovery. https://docs.sigstore.dev/about/security/ https://docs.sigstore.dev/about/threat-model/
- Sigstore public deployment specification: TUF distributes root-of-trust material, with public transparency around changes. https://github.com/sigstore/architecture-docs/blob/main/sigstore-public-deployment-spec.md

These sources provide design patterns and threat-model examples only. They do not prove ADGI's recovery design secure or implemented.

---
**Freeze:** Research-only protocol. No code, tests, CI, merge or deployment changes.


## 18. Long-term proof and archive continuity

The [Long-Term Proof Preservation, Cryptographic Agility and Erasure Contract v1](causal-transportability-long-term-proof-preservation-crypto-agility-and-erasure-v1.md) complements root compromise recovery with algorithm-suite migration, archive timestamp/witness renewal, schema/canonicalization preservation and privacy-aware deletion. A new trust generation may revalidate historical evidence but must not inherit retired authority; a later timestamp cannot independently repair a compromised prior trust chain.


## 23. Remote-attestation trust-domain application

The [Remote Attestation Trust-Chain and Measurement-Coverage Contract v1](causal-transportability-remote-attestation-trust-chain-and-measurement-coverage-v1.md) applies independent recovery boundaries to hardware/attestation roots, measurement agents, Endorsers, Reference Value Providers, Appraisal Policy owners, RATS Verifiers and Relying Parties. Compromise impact is typed and claim-specific; a valid signature does not establish measurement completeness or current authority.


## Related research update — evidence-chain incident recovery

See [Evidence Chain Incident Containment, Reconstruction and Historical Re-Appraisal](causal-transportability-evidence-chain-incident-containment-reconstruction-and-historical-reappraisal-v1.md). Existing independent recovery-root and out-of-band bootstrap rules govern legitimacy of the clean recovery environment. If all operational and recovery anchors are compromised, maintain quarantine and require external bootstrap; a new account/region/vendor is not proof of independence.