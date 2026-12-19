# Recovery Quorum, Collusion Resistance and Witness Intersection Contract v1

**Status:** Research-only normative proposal; no production quorum, governance constitution or witness network is configured.
**Branch:** chatgpt/causal-transportability-spec-20261219
**Parent:** Independent Trust Recovery and Root Compromise Protocol v1.
**Purpose:** Close the gap between “independent roles exist” and a defensible argument that those roles cannot jointly fabricate a recovery, hide a fork or silently rewrite trust history.

## 1. Executive conclusion

A threshold signature is not an independence proof. A 3-of-5 quorum can still be one administrative actor if all five keys share a KMS, cloud account, administrator, legal controller, recovery channel or common software supply chain. A witness quorum is not useful if the service chooses its own witness set or threshold, or if all witnesses observe the same attacker-controlled view.

ADGI must model quorum security across five separate properties: cryptographic threshold, principal independence, failure-domain independence, authority separation, and observable anti-equivocation. Do not compress them into one “quorum valid” boolean.

There is a hard impossibility boundary: if every pre-established independent recovery anchor and every external governance constituency that could challenge it is captured or colludes, cryptography cannot determine which organizational decision is legitimate. The system must remain quarantined until a genuinely external trust bootstrap is established. No threshold formula removes this boundary.

## 2. Separate authorization quorums from witness quorums

**Recovery Authorization Quorum (RAQ)** authorizes a narrowly scoped recovery action, such as a new root generation. It asserts that authorized recovery principals approve this exact recovery manifest. It does not assert global log consistency or successful barrier installation.

**Transparency Witness Quorum (TWQ)** attests that a checkpoint was observed and that each witness verified consistency from its own previously persisted checkpoint. It asserts observation/consistency under a declared witness policy. It does not authorize the new root, validate human legitimacy or grant dispatch permission.

A witness must never be counted as an RA signer merely because it countersigned the same recovery manifest. A principal, key, organization or control plane cannot satisfy multiple roles where the threat model requires separation.

## 3. Threshold mathematics and limits

Let n be the eligible signers in one quorum set, t the minimum signatures required, f the maximum signers assumed Byzantine/compromised, and l the maximum unavailable signers tolerated.

For an authorization threshold, a basic safety condition against an attacker controlling at most f eligible keys is t > f. Availability under l unavailable signers requires t ≤ n − l. These are necessary only under the stated key-compromise model; they say nothing about common administrators, coercion, collusion outside the assumed f bound, bad policy, compromised signing software or compromised bootstrap.

For two independently assembled t-of-n witness quorums, their minimum set intersection is:

I_min = max(0, 2t − n)

If every pair of conflicting quorums must share at least one honest witness, and at most f witnesses can equivocate, require:

2t − n > f

For Byzantine agreement-style safety and liveness under a common bound, a familiar sufficient shape is n ≥ 3f + 1, with quorum size t ≥ 2f + 1. This is not a blanket recommendation to implement BFT consensus. It applies only when protocol assumptions, message model, membership, view-change and durable-state rules actually match that protocol. A witness countersigning service is not automatically a Byzantine consensus ledger.

**Illustrative only:** with n=7, f=2, t=5, any two 5-member quorums intersect in at least 3 witnesses, so at least one member of the intersection is honest under the assumption that at most 2 witnesses are Byzantine. This does not help if all seven identities are controlled by one organization, or if honest witnesses are fed the same malicious checkpoint and fail to compare histories.

Do not pick t and n from a generic majority heuristic. Owners must declare f, l, compromise-domain assumptions, collusion assumptions, and the safety/availability trade-off first.

## 4. Independence is a graph, not a label

Represent the recovery trust topology as a typed graph. Nodes include human principals/legal entities; key shares/signing devices; KMS/HSM instances/administrators; cloud accounts/networks/identity providers; source-control/CI/build/release operators; backup/DR custodians; witness/log/monitor operators; governance bodies/external stakeholders; and recovery/bootstrap channels.

Edges represent control, employment, ownership, shared infrastructure, delegated administration, common vendor, common legal authority, common credential, shared software or shared operational dependency.

For every quorum, assess whether a small vertex cut of shared dependencies can compromise the threshold. A quorum is not independent merely because key labels, job titles or email domains differ. Model common-mode compromise and correlated failure explicitly. Independence evidence must include an owner-approved graph snapshot and review of highest-impact shared cut sets.

A quorum membership change is a trust-policy mutation: version it, sign it, publish it to witnesses, and do not let the service whose quorum is being changed unilaterally define its own new membership.

## 5. Two-person control is not enough

Two-person approval is a minimum control against accidental unilateral action, not a complete collusion defence. Strengthen it with:
- separation between request initiator, technical proposer, RA keyholders, governance approvers, witness operators and EFA operators;
- no principal filling two roles in one recovery transaction where those roles are intended to be independent;
- independent identity proofing and out-of-band confirmation for high-impact keyholders;
- per-role, per-scope, per-effect capabilities; a valid signer cannot widen its own capability;
- time-bounded recovery sessions and one-time nonces;
- immutable pre-authorization and post-authorization audit records;
- a mandatory delay/notification window for root replacement where operationally safe, with a narrowly defined emergency exception;
- an independent challenge/hold mechanism before activation, without allowing an untrusted challenger to permanently veto all recovery;
- periodic unannounced recovery exercises and keyholder availability checks;
- key rotation and personnel departure/revocation procedures.

A colluding RA threshold can create a cryptographically valid but organizationally illegitimate recovery manifest. Cryptography proves which keys signed; it cannot prove signers were not bribed, coerced, conflicted or acting against legitimate authority.

## 6. Recovery manifest binds policy, not only the new key

Extend the recovery manifest with:
- RA quorum policy ID/version/digest and membership snapshot;
- governance constitution/policy digest and eligible approver set;
- signer principal IDs, key IDs, organizational/failure-domain labels and role-separation proof;
- exact threshold and declared f/l assumptions;
- recovery requestor and proposer identities;
- conflict-of-interest declarations and recusals;
- incident scope, action effect and maximum cardinality/fan-out;
- new root generation, prior-root digest, nonce and expiry;
- witness policy ID/version, witness membership and quorum;
- independent challenge window and its outcome;
- pre- and post-recovery checkpoint roots;
- EFA partition coverage and receipts;
- unresolved objections, unavailable principals and residual unknowns.

The manifest must not define a weaker quorum policy and then use that same weaker policy to approve itself. The governing policy is the last independently trusted policy, or an out-of-band constitutional recovery procedure if that policy is itself compromised.

## 7. Witness anti-equivocation and quorum intersection

Each witness maintains durable state keyed by (log_id, trust_generation, checkpoint_sequence):
- never countersign two different roots for the same key;
- verify consistency from its last trusted checkpoint, not a checkpoint supplied only by the log;
- persist signed receipts and expose a queryable latest checkpoint;
- sign only under a locally pinned witness-policy version;
- refuse membership/threshold changes delivered solely by the log being witnessed;
- after backup restore, reconcile against an external monotonic checkpoint before signing again.

Relying parties pin their own witness-set and threshold configuration. They must not accept a threshold or membership set chosen by the log or checkpoint being verified.

For each recovery generation, collect witness receipts over the same canonical recovery-manifest digest and checkpoint. If witness quorum overlap does not meet the declared intersection assumption, two conflicting quorums may both be formed. Even with sufficient mathematical overlap, a malicious witness in the intersection can equivocate; the configured f bound must account for it.

Gossip/monitoring is required to compare signed checkpoints across independently administered clients and witnesses. A partitioned gossip graph can let different client communities remain on different forks. Therefore:
- define minimum gossip connectivity and maximum detection latency;
- retain signed conflicting statements as equivocation evidence;
- propagate a detected fork through an independent incident channel;
- block consequential use for the affected trust generation until an external resolution is accepted;
- do not pick the larger tree or latest wall-clock timestamp as a resolution rule.

## 8. Independence between RA, governance, witnesses and EFA

| Role | May do | Must not do |
|---|---|---|
| RA | Authorize emergency root-generation transition within preapproved capability | Approve its own membership/policy; assert witness consistency; issue ordinary claims or dispatch permits |
| Governance | Confirm organizational legitimacy, scope and conflict controls | Mint cryptographic evidence or alter EFA barriers directly |
| Witnesses | Verify checkpoint consistency and countersign observations | Authorize root replacement or choose their own quorum policy |
| EFA | Enforce exact authenticated barriers and dispatch ordering | Interpret recovery legitimacy or silently remove old barriers |
| OTR | Issue ordinary trust metadata while healthy | Authorize emergency replacement after compromise is suspected |

A governance body is not independent if appointed, removable or financially controlled solely by the compromised RA/OTR operator. RA is not independent if its custodians are all selected and removable by the same governance controller. Owners must define an external constitutional authority, stakeholder ratification or other precommitted dispute-resolution route for RA/governance disagreement or collusion.

If the external constitutional route is also compromised, no in-system protocol can distinguish valid authority from coordinated capture. Keep quarantine and require an independently authenticated external bootstrap.

## 9. Recovery activation: no single certificate flips the system green

Recovery is a multi-artifact conjunction:
1. RecoveryAuthorizationCertificate: RAQ signatures over exact manifest.
2. GovernanceLegitimacyAttestation: separate authority and role proof.
3. WitnessCheckpointCertificate: TWQ receipts and consistency proof.
4. EFARecoveryCoverageReceipt: barriers/partition coverage and generation.
5. ClientReconciliationEvidence: clients pinned/accepted the new trust generation.
6. IndependentRevalidationReport: affected SCC/ICP/ABR and validator outputs rebuilt or classified.

No certificate substitutes for another. Missing or conflicting artifacts yield RECOVERY_PENDING / RECOVERY_PARTIAL, not RECOVERED_FOR_NEW_USE. Re-establishing the root does not clear EFA barriers; barrier resolution remains a separate BRD plus fresh evaluation.

## 10. Adversarial scenarios and required outcomes

1. RA keys are held by five people but all require one shared cloud admin to sign: independence graph identifies a single cut vertex; reject claimed independent quorum.
2. Three signers collude in a 3-of-5 RA: if declared f=1, threshold assumptions are violated; treat root recovery as untrusted and quarantine.
3. RA and governance approve a manifest that changes their own membership/threshold: reject self-amending recovery policy.
4. A signer appears as RA approver and witness under different aliases: identity graph collapses aliases; role-separation violation.
5. Witness service supplies its own threshold in a checkpoint: client ignores it and uses pinned policy.
6. Two 5-of-7 witness quorums have only the declared minimum intersection: verify the intersection bound and f assumption; otherwise reject.
7. A witness signs two roots at same generation/sequence: durable anti-equivocation violation; preserve signed evidence and quarantine trust generation.
8. All witnesses see the same malicious log fork but each consistency proof is locally valid: cross-witness gossip/independent checkpoint comparison detects it or leaves detection explicitly unproven.
9. Gossip network is partitioned into disconnected communities: no claim of global split-view detection; consequential use blocked where policy requires global visibility.
10. RA quorum is valid but governance is unavailable: remain RECOVERY_PENDING unless a separately preauthorized emergency constitution defines an alternate path.
11. Governance approves but RA threshold is compromised: no cryptographic root transition.
12. RA and governance collude and all external constitutional anchors are captured: no in-system recovery; remain quarantined pending external bootstrap.
13. EFA operator colludes with RA to clear old barriers: EFA rejects any action without exact BRD and independent current authorization.
14. New root is accepted by one client population but not another: RECOVERY_PARTIAL; no global recovery claim.
15. Recovery membership changes during the ceremony: bind the pre-ceremony membership snapshot; abort and restart under the newly approved policy.
16. A keyholder is unavailable and someone substitutes an unapproved delegate: threshold fails; no ad hoc substitution.
17. Key compromise is suspected but not proven: apply scoped quarantine; do not lower quorum or waive independent review.
18. A witness backup restore rolls back anti-equivocation state: suspend witness until reconciled to independent checkpoint.
19. An attacker replays an old valid recovery authorization: nonce, generation and expiry checks reject it.
20. A valid RAQ signs a recovery manifest with an overbroad tenant selector: capability/scope validator rejects it before EFA fan-out.

## 11. Owner decisions required before implementation

- What is the assumed maximum number f of compromised RA signers and witnesses?
- What availability loss l must each quorum tolerate?
- What is the approved RA threshold and how is signer independence evidenced?
- What constitutes a separate administrative/legal failure domain?
- Who appoints, removes and audits RA custodians and witnesses?
- What independent constitutional authority resolves RA/governance collusion?
- What witness gossip topology and maximum split-view detection latency are required?
- What happens if a quorum is unavailable during an urgent incident?
- Which actions have delay/notification windows and which have narrowly defined emergency exceptions?
- How are conflict-of-interest declarations and coercion/compromise suspicions handled?
- What is the exact trust-policy mutation process for changing quorum membership or thresholds?

No numeric quorum, custodian roster, external governance authority or operational SLO is selected here. Those are owner decisions, not values to invent during implementation.

## 12. Common-dependency independence

The quorum and witness intersection guarantees above are conditional on the independence of their identity, privileged-access, build, network, storage and time dependencies. The transitive dependency graph, IdP compromise handling, independent verifier builds, authenticated-time limits and Common Dependency Incident (CDI) process are specified in [Common-Dependency Compromise: Identity, Build and Time Trust Contract v1](causal-transportability-common-dependency-identity-build-time-compromise-v1.md). A mathematically sufficient quorum is not an independent quorum if its members share a compromised control plane.

## 13. Research references and limits

- NIST SP 800-130 describes split knowledge and (k,n) key splitting, personnel compromise controls, auditability and compromise recovery. https://csrc.nist.gov/pubs/sp/800/130/final
- NIST SP 800-57 Part 2 Rev.1 describes key-management organizational practices and compromise recovery, including identification/replacement, notification, recording and responsibilities. https://csrc.nist.gov/pubs/sp/800/57/pt2/r1/final
- IETF Key Transparency Architecture discusses split-view detection, client checkpoint persistence, gossip connectivity assumptions and partitioned client communities. Its draft status may evolve; treat it as an architecture reference, not a final standard. https://datatracker.ietf.org/doc/draft-ietf-keytrans-architecture/
- SCITT transparency profile draft describes operator-scoped witness quorum configuration and k-of-n witness checkpoint countersigning as one split-view protection mechanism. It is an Internet-Draft, not a final standard. https://www.ietf.org/archive/id/draft-laurie-scitt-tmif-profile-01.html
- Sigstore Rekor specification discusses persisted witness checkpoints, consistency verification and split-view risks, including collusion between a witness and log. https://github.com/sigstore/architecture-docs/blob/main/rekor-spec.md

These sources motivate controls and threat assumptions; none certifies ADGI's proposed topology or proves the independence of future operators.

---
**Freeze:** Research-only. No code, tests, CI, merge, PR or deployment.


## 12. Conflict review and inventory independence

The [Conflict Verifiability and Anti-Manipulation Proof Contract v1](causal-transportability-conflict-verifiability-and-anti-manipulation-proof-contract-v1.md) applies typed dependency cut-set analysis beyond recovery signers and witnesses to source inventory authorities, query operators, conflict reviewers, statistical validators and legal-review roles. Role labels, distinct keys or distinct organizations do not establish independence when actors share IdP, KMS, cloud administration, build, data-acquisition or governance dependencies.


## 21. Remote-attestation dependency independence

The [Remote Attestation Trust-Chain and Measurement-Coverage Contract v1](causal-transportability-remote-attestation-trust-chain-and-measurement-coverage-v1.md) applies typed dependency-graph and shared-cut-set analysis across Attester/Attesting Environment, Endorser, Reference Value Provider, RATS Verifier, Verifier Owner and Relying Party. Different hardware vendors, keys or service names do not prove independent roots where IdP, KMS, cloud control plane, CI/build, firmware update or governance dependencies are shared.
