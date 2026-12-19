# Long-Term Proof Preservation, Cryptographic Agility and Erasure Contract v1

**Status:** Research specification only; NOT IMPLEMENTED; does not authorize implementation freeze.  
**Scope:** Long-term validation of CREP and related evidence, algorithm/key/schema migration, trust-generation changes, archive renewal, historical adjudication and privacy-aware deletion.

## 1. Problem and design boundary

CREP, SCC, ICP, ABR, recovery certificates and Conflict Ledger checkpoints are useful only if future verifiers can determine what was asserted, under which trust policy, using which algorithms, and what later compromise, revocation, correction, deletion or policy transition means.

A signature that verifies today may become unverifiable because its algorithm weakens, its key is compromised, its certificate/revocation evidence disappears, its schema/canonicalization changes, its trust root is replaced, or its supporting data is lawfully erased. Conversely, preserving every original payload forever in the name of auditability can violate data minimization and erasure obligations.

This contract therefore separates:
- preservation of proof semantics and validation material;
- continued cryptographic strength of the archive envelope;
- historical trust adjudication of old signers;
- current authority and current-use eligibility;
- availability of personal/sensitive payloads;
- privacy deletion and retention restrictions.

**Long-term verifiability is not perpetual validity.** It is the ability to reconstruct a bounded historical verification decision, its evidence, assumptions, policy and residual uncertainty. It does not mean an old signature grants current authority or that deleted data may be retained indefinitely.

## 2. Normative invariants

1. **Immutable historical assertion:** preserve the exact signed bytes/digest and original verification context where lawful; corrections create new records, never rewrite history.
2. **Renew before weakness:** refresh archive protection while the existing hash/signature/timestamp mechanisms are still considered adequate; a new digest cannot retroactively repair a collision that already enabled substitution.
3. **No downgrade negotiation:** algorithm selection and transition policy are integrity-protected, versioned and monotonic; peers cannot force a deprecated suite for convenience.
4. **Separate key rotation from compromise:** routine retirement, suspected compromise, confirmed compromise and algorithm cryptanalysis have different impact rules.
5. **No automatic historical invalidation:** a key's later revocation does not by itself prove every earlier signature was forged; historical validity depends on bounded proof-of-existence, compromise interval and policy.
6. **No automatic historical validity:** a timestamp or archive renewal does not prove the signer was authorized, honest or scientifically correct.
7. **No authority inheritance:** new trust generations may revalidate old evidence but cannot inherit retired grants, roles, approvals, ALLOWs or dispatch permits.
8. **Schema is part of the proof:** preserve original schema, canonicalization, parser/verifier versions and migration mappings; ambiguous reserialization is not byte-preserving.
9. **Deletion is independent:** erase or restrict payloads according to lawful scope; preserve only permitted minimal audit/tombstone material, and never treat a hash as automatically anonymous.
10. **No scalar long-term assurance:** byte integrity, historical signer validity, authority, algorithm strength, timestamp assurance, semantic validity, availability and privacy compliance remain separate dimensions.
11. **Unknown stays unknown:** missing revocation data, uncertain compromise interval, weak timestamp authority, schema ambiguity or incomplete lineage must be represented explicitly.
12. **No archive self-certification:** the party renewing an archive cannot be the sole source of trust in its own new key, time source, algorithm policy or storage integrity.

## 3. Typed objects

### 3.1 Evidence Preservation Manifest (EPM)

EPM binds:
- evidence object ID, immutable revision and original byte digest(s);
- original signature(s), signer key/certificate/role references and signed attributes;
- original algorithm identifiers, parameters, canonicalization and encoding rules;
- proof-of-existence (PoE) evidence and timestamp tokens, with their policies and validation material;
- certificate paths, trust-list snapshots, revocation responses/CRLs and retrieval digests;
- source generation, trust root generation, issuer authority scope and relevant policy version;
- schema/serialization/parser/verifier versions and reproducible validation instructions;
- lineage references to Claim/Revision, CREP, SCC, ICP, ABR, ledger checkpoint or recovery manifest;
- privacy classification, retention basis, payload/pointer separation and deletion status;
- archive renewal chain, current archive suite and independent witness/checkpoint references;
- unresolved validation questions and bounded historical validity conclusion.

EPM itself is versioned and content-addressed. A later EPM references the prior EPM digest and appends new evidence; it does not overwrite the old one.

### 3.2 Algorithm and Trust Policy Manifest (ATPM)

ATPM is a signed, monotonic policy object defining:
- allowed/required/deprecated/prohibited algorithms by purpose and use tier;
- hash, signature, MAC, encryption, key agreement, timestamp and transparency-log suites independently;
- parameter/key-size requirements and approved implementation/build identities;
- effective intervals, transition deadlines, exception authority and expiry;
- negotiation rules and downgrade protections;
- minimum archive renewal lead time and evidence-retention requirements;
- verifier compatibility and sunset behavior;
- policy generation, predecessor digest, activation checkpoint and witness receipts.

An algorithm may be acceptable for historical verification but prohibited for new signing. These statuses MUST be distinct: `ACCEPT_NEW`, `VERIFY_HISTORICAL`, `RENEW_ONLY`, `DEPRECATED`, `PROHIBITED`, `COMPROMISED`, `UNKNOWN`. Policy must specify purpose and date; there is no global algorithm status that erases contextual distinctions.

### 3.3 Archive Renewal Record (ARR)

ARR binds the prior EPM/archive digest, new digest(s), algorithm suite, renewal software/build, time evidence, trust generation, witness/checkpoint receipts, validation status, scope and exact byte set covered. It proves that the renewed envelope commits to the referenced prior evidence at the renewal checkpoint, subject to the trust and time assumptions. It does not prove the original content was true or that its source signer was authorized.

### 3.4 Historical Validation Decision (HVD)

HVD records a verifier's bounded conclusion for an exact object and historical question:
- `VALID_AT_PROVEN_TIME_WITHIN_POLICY`
- `SIGNATURE_VALID_BUT_AUTHORITY_UNPROVEN`
- `VALIDATION_MATERIAL_INCOMPLETE`
- `COMPROMISE_INTERVAL_OVERLAPS`
- `COMPROMISE_INTERVAL_UNCERTAIN`
- `ALGORITHM_STRENGTH_INSUFFICIENT_AT_RELEVANT_TIME`
- `ARCHIVE_RENEWAL_CHAIN_BROKEN`
- `SCHEMA_OR_CANONICALIZATION_AMBIGUOUS`
- `HISTORICAL_ONLY`
- `UNVERIFIABLE`
- `REJECTED`

HVD binds verifier identity/build, policy version, evidence bundle digest, time interval, assumptions and reason codes. It is not a current authorization decision.

## 4. Cryptographic agility and transition protocol

### 4.1 Algorithm inventory and use separation

Maintain an inventory of every cryptographic dependency, not just the main signature algorithm:
- object/content hashes;
- Merkle tree and consistency-proof hashes;
- signatures and certificate path algorithms;
- key wrapping/encryption and KDFs;
- MACs and authenticated channels;
- timestamp token signatures and TSA certificate chains;
- witness signatures and log checkpoints;
- backup encryption, object-store integrity and export manifests.

A system may have a strong signature but a weak hash in its signed manifest, a weak tree hash in its inclusion proof, or a compromised TSA chain. The weakest relevant component may bound the assurance.

### 4.2 Planned migration

1. Publish new ATPM generation with explicit successor suite identifiers and deprecation schedule.
2. Validate policy chain, trust generation and witness checkpoint independently; reject downgrade/fork.
3. Deploy verifiers that understand both old and new formats before requiring the new suite.
4. Begin dual-protection transition where justified: retain the original signed object unchanged and create a new authenticated envelope/manifest binding its original digest plus the new digest and algorithm identifiers.
5. Obtain independent timestamp/witness checkpoint for the new envelope while the old protection remains credible.
6. Revalidate every covered archive object and report unsupported/failed objects; no silent skip.
7. Switch new issuance to the new suite after measured verifier coverage and owner-approved threshold.
8. Disable old-suite issuance; retain only bounded historical verification if still defensible.
9. When old-suite verification is no longer defensible, classify affected objects by available independent PoE and compromise evidence; do not pretend rehashing alone repairs historical uncertainty.

The old and new algorithm identifiers, canonical encodings, transition policy and exact object set must be integrity-protected. Negotiation MUST NOT permit a peer to select an obsolete suite merely because it remains supported.

### 4.3 Emergency algorithm break

If a hash collision, signature forgery or implementation flaw becomes practically exploitable:
- freeze new use of affected suite for the relevant purpose;
- identify affected objects by algorithm, implementation/build, key, time interval, signer, verifier and archive chain;
- distinguish algorithm-wide cryptanalytic failure from a specific library/HSM/builder compromise;
- preserve original bytes and independent pre-incident checkpoints where lawful;
- create a new trust generation and emergency ATPM through independent recovery anchors;
- re-envelope only objects whose original identity/provenance can still be established by evidence not dependent on the broken primitive;
- quarantine objects for which substitution cannot be excluded;
- create new HVD records; never rewrite old validation decisions;
- block U3/U4 reliance on unresolved affected objects.

A new hash over a possibly substituted object only commits to the bytes currently presented. It does not prove those bytes are the historical original.

## 5. Key rotation, revocation and compromise semantics

### 5.1 Routine rotation

Routine key rotation is planned succession. The old key may remain usable for historical verification within its authorized period, but new signing follows the new generation after activation. Preserve key certificate, role/authority binding, revocation status and activation/deactivation checkpoint.

### 5.2 Key retirement or expiry

Retirement/expiry ends new signing authority according to policy; it does not erase historical signatures. Historical validation still requires evidence that the key was valid, appropriately scoped and not known compromised at the relevant time.

### 5.3 Suspected or confirmed compromise

A compromise event must bind:
- key and issuer identity, generation and purpose;
- affected algorithms/implementations and key custody domain;
- earliest/latest plausible compromise interval with uncertainty;
- detection time and evidence sources;
- affected signatures, timestamps, archive renewals, validators and downstream proof objects;
- whether attacker could backdate, suppress revocation or fork transparency views;
- independent recovery and new trust-generation evidence.

If trusted proof-of-existence predates the earliest plausible compromise boundary, it may support historical validation under a stated threat model. If the boundary is uncertain or the attacker could forge the timestamp/witness chain, classify as uncertain. A timestamp issued by the compromised domain does not independently establish pre-compromise existence.

### 5.4 Scope-specific effects

Compromise of a signing key may affect authenticity of objects signed by that key; it does not automatically imply source data are false, all dependent Claims are scientifically invalid, or all unrelated keys are compromised. Propagate typed impact through the lineage graph and revalidate each object. Conversely, a signature that remains cryptographically valid does not retain current authority after role/mandate revocation.

## 6. Long-term timestamp and witness renewal

A timestamp is a bounded time assertion by a TSA under a policy; it is not absolute truth about when a real-world event occurred. A witness checkpoint proves observation of a log state under a witness policy; it does not prove source completeness or event truth.

For each renewal:
- archive the TSA certificate chain, policy, token, revocation evidence and time-source assurance;
- preserve witness identities, policy generation, quorum receipts, checkpoint and consistency proofs;
- renew before the relevant timestamp signature, hash, certificate or witness trust becomes weak;
- use independent time/witness domains with documented common-dependency analysis;
- bind prior archive tokens and validation material into the new renewal object;
- preserve time uncertainty and interval, not just a single timestamp;
- detect same-epoch split views, stale checkpoints and witness-set changes;
- if the old time authority was compromised, do not use its own later statement to prove its earlier honesty.

A chain of renewals can preserve evidence of prior committed states, but each link depends on the security and independence of the renewal event. A renewal chain with a compromised link is not repaired merely by adding more later timestamps.

## 7. Schema, canonicalization and verifier migration

Cryptographic validity is over bytes; application meaning is over parsed semantics. Both must be preserved.

For each versioned object:
- retain original byte representation and canonical digest;
- identify media type, schema version, canonicalization algorithm and parser/verifier build;
- preserve signed-field coverage and treatment of unknown fields;
- publish deterministic, versioned migration mappings;
- reject ambiguous duplicate keys, noncanonical encodings, lossy numeric/date conversion and silently dropped fields;
- record old-to-new field mapping, default insertion, normalization and semantic changes;
- require a new semantic revision if migration changes meaning, scope, units, estimand, authority or interpretation;
- preserve unknown extension fields as opaque bytes where safe, rather than silently discarding them;
- maintain test vectors and independent verifier implementations for each supported historic schema.

A migrated object is not the same byte object as its predecessor. The migration record must link both digests and state whether it is byte-preserving, semantics-preserving under a declared mapping, or meaning-changing. If semantics cannot be established, historical object remains available only as opaque evidence and affected uses are blocked.

## 8. Privacy-aware preservation and erasure

### 8.1 Separate payload, metadata and proof obligations

Classify each component independently:
- original personal/sensitive payload;
- direct identifiers and linkable pseudonyms;
- derived records and features;
- aggregate statistics;
- cryptographic digests and Merkle leaves;
- event metadata, timestamps and relationship graphs;
- tombstones, deletion receipts and audit records;
- encryption keys and wrapped data keys;
- validation material and archive manifests.

A digest, pseudonym, timestamp or relationship graph may remain personal data if it is linkable or can single out a person. Do not assume hashes are anonymous.

### 8.2 Erasure workflow

1. Validate erasure authority, purpose, jurisdiction, subject and exact scope under the applicable governance/legal process.
2. Build a deletion dependency graph across primary stores, replicas, indexes, caches, exports, recipients, derived artifacts and backups.
3. Separate payload deletion from lawful retention of minimal audit/tombstone metadata; document the basis and retention period for every retained class.
4. Delete or render inaccessible the payload and linkable identifiers in each applicable location; obtain per-recipient acknowledgements.
5. If cryptographic erasure is used, prove key isolation and destruction for all copies/wrappings, including backup escrow and replicas. Key destruction does not remove plaintext copies or metadata and is not sufficient by itself.
6. Preserve only a minimal tombstone/receipt where lawful, designed to prevent re-import/replay without retaining unnecessary personal content.
7. Rebuild indexes/caches and ensure restore procedures replay tombstones before activation.
8. Recompute affected Claims/CREPs. If required source payload no longer exists, downgrade to the exact historical/limited status justified by retained evidence; do not fabricate reproducibility.
9. Record incomplete recipients or unknown backups as PARTIALLY_COMPLETED/QUARANTINED, not globally erased.
10. Reassess retained hashes/manifests for linkability and delete or transform them where required.

### 8.3 Erasure versus long-term validation

If the original payload must be erased, the system may retain a non-identifying proof-of-deletion receipt only where lawful and where re-identification risk is acceptably controlled. It must not preserve the full original payload or a reversible pointer solely to keep a Claim reproducible.

After payload deletion:
- a historical Claim may remain as a record that a computation was once performed, if retention is lawful;
- it must be labeled DATA_ERASED / REPRODUCTION_UNAVAILABLE where applicable;
- scientific validity may be UNKNOWN or historical-only if source data are no longer available for revalidation;
- a tombstone proves a deletion event was recorded/acknowledged under a defined process, not that every hidden copy was physically destroyed;
- if a legal hold applies, segregate only the covered data under the reviewed basis; do not treat the hold as permission for ordinary use.

## 9. Evidence status dimensions and HVD outcomes

Report separate dimensions:
- byte identity/integrity;
- signature cryptographic validity;
- signer identity and authority at signing;
- proof-of-existence and chronology assurance;
- key compromise interval;
- algorithm strength at signing and at each renewal;
- archive-chain integrity/freshness;
- schema/canonicalization semantics;
- scientific epistemic validity;
- dependency closure and source availability;
- privacy/retention status;
- current-use eligibility.

A valid old signature may be historically authentic but no longer authorized for current action. A renewed archive may have strong current integrity but weak original signer authority. A deleted dataset may leave a valid historical receipt but no longer permit scientific reproduction. These are not contradictions; they are different dimensions.

## 10. Lifecycle and state machine

Per evidence object:

`REGISTERED → PRESERVED → VALIDATION_MATERIAL_CLOSED → ARCHIVE_RENEWAL_DUE → RENEWED`

Exceptional branches:
- `ALGORITHM_AT_RISK → MIGRATION_REQUIRED → REVALIDATION_PENDING → RENEWED / QUARANTINED`
- `KEY_SUSPECTED_COMPROMISE → HISTORICAL_ADJUDICATION → REVALIDATED / UNCERTAIN / UNVERIFIABLE`
- `SCHEMA_DEPRECATED → SEMANTIC_MIGRATION_PENDING → MIGRATED_WITH_MAPPING / OPAQUE_HISTORICAL`
- `ERASURE_REQUESTED → SCOPE_VALIDATED → DELETION_PROPAGATION → PARTIALLY_COMPLETED / ERASED_WITH_LAWFUL_RECEIPT`
- `RETENTION_REVIEW_DUE → RETAINED_WITH_BASIS / REDACTED / DELETED`

These states are object-specific and do not replace Claim/Revision, trust-generation, privacy or authorization states. Transitions append immutable records. A failed renewal does not silently retain a PASS; it downgrades the relevant assurance dimension and blocks affected high-impact use.

## 11. Use-tier rules

- **U0 historical audit:** may display preserved historical assertion, HVD, renewal chain and deletion/retention status with explicit limits.
- **U1 explanation:** must distinguish “signature verified”, “authority verified”, “historically valid under policy”, “currently usable” and “data available”.
- **U2 recommendation:** may rely only on proof dimensions meeting the declared policy; uncertainty widens or defers the recommendation.
- **U3 consequential action:** requires current trust generation, fresh authority, valid algorithm suite, closed proof chain, required data availability and no unresolved compromise affecting the decision.
- **U4 automated consequential action:** additionally requires automated renewal monitoring, fail-closed algorithm deprecation, independently verifiable trust/policy checkpoints and tested recovery/erasure propagation.

No historic signature or archive receipt is a bearer permission for U3/U4.

## 12. Adversarial acceptance scenarios

1. Algorithm registry downgrade to a deprecated hash is rejected despite peer compatibility.
2. Old and new suite transition is not vulnerable to negotiation stripping.
3. Hash is declared broken before archive renewal; objects with no independent pre-break checkpoint become uncertain/quarantined.
4. New digest is computed over substituted bytes; verifier refuses to call it recovery of the original.
5. Signature key is retired routinely; historical validation remains possible while new signing is blocked.
6. Key compromise interval overlaps signature time; HVD becomes uncertain unless independent PoE narrows the interval.
7. TSA key is compromised; its own timestamp cannot independently validate its pre-compromise history.
8. Witness set changes; old/new policies and checkpoints are both retained and cross-validated.
9. Renewal service shares the compromised KMS/IdP; independence assurance is downgraded.
10. Archive renewal chain contains a missing link; no PASS by checking only the latest timestamp.
11. Schema migration drops an unknown signed field; migration is rejected or marked meaning-changing.
12. Canonicalization changes numeric/date interpretation; a new semantic revision is required.
13. Validator build is compromised; outputs in its build/config scope are revalidated and old HVDs remain immutable.
14. Payload erasure is requested while a legal hold overlaps; exact partition is segregated for competent review.
15. Hash remains linkable to a subject; it is not presumed exempt from erasure.
16. Cryptographic erasure destroys one key but a plaintext backup remains; deletion is not complete.
17. One processor does not acknowledge deletion; global completion is not claimed.
18. Backup restore omits tombstone replay; restored dataset remains quarantined.
19. Deletion removes data required for reproducibility; Claim is labeled reproduction-unavailable and epistemic status reassessed.
20. A later correction arrives after archive renewal; new revision and new EPM/HVD are appended, not substituted.
21. Archive retention expires; only the lawful minimal record remains, and historical verification status is downgraded if required material was deleted.
22. New trust root attempts to inherit old approval; current PA must reauthorize under current generation.
23. Old algorithm remains acceptable for historical verification but is prohibited for new signatures; policies are applied by purpose.
24. Different verifiers disagree due to schema or policy version; HVD is CONFLICTED pending independent resolution.
25. A renewal receipt exists but source inventory is incomplete; CREP completeness remains OPEN.

## 13. Required owner decisions (P0)

Before implementation freeze, accountable owners must decide:
- cryptographic inventory and algorithm policy governance by use/purpose;
- deprecation notice, migration lead time, emergency-break response and allowed dual-protection profile;
- key lifecycle, compromise interval adjudication and historical PoE trust requirements;
- TSA and witness independence, time uncertainty, checkpoint freshness and renewal cadence;
- archive format, EPM/ARR/HVD schema, validation-material retention and verifier support windows;
- schema/canonicalization registry, migration compatibility and semantic-change approval;
- data classification, erasure scope, retention/legal-hold process, recipient duties and backup deletion limits;
- acceptable residual evidence after payload deletion and linkability review;
- U0–U4 proof/availability/freshness requirements;
- independent audit and incident recovery ownership.

## 14. Normative relationships

- Conflict Verifiability/Anti-Manipulation defines CREP proof vectors; EPM/ARR/HVD preserve and revalidate those proof objects over time.
- Independent Trust Recovery defines re-rooting and historical signature adjudication after root compromise; this contract adds algorithm agility and archive renewal.
- Evidence Lineage/Migration defines typed dependencies and quarantine; deletion and migration must preserve its provenance distinctions.
- Cross-Generation Revocation/Late Evidence defines late correction, revocation and erasure events; this contract defines long-term validation and archive handling of those events.
- OGM/Evidence Lifecycle governs Claim/Revision/Run/Handle identities; preservation never changes those identities.
- P0 Authority/Scope and EFA govern current authorization; HVD/ARR/EPM never create current permission.
- GDPR and other applicable law determine erasure/retention obligations; this research contract does not decide jurisdictional exceptions.

## 15. References and limitations

- NIST CSWP 39-upd1, *Considerations for Achieving Crypto Agility: Strategies and Practices* (2025): supports planning modular algorithm transitions, inventory, deprecation and migration before weakness becomes urgent. https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.39-upd1.pdf
- IETF RFC 7696, *Guidelines for Cryptographic Algorithm Agility and Selecting Mandatory-to-Implement Algorithms* (BCP 201, 2015): algorithm identifiers, transition and downgrade protection. https://www.rfc-editor.org/rfc/rfc7696.html
- ETSI EN 319 102-1, *Procedures for Creation and Validation of AdES Digital Signatures*: long-term validation inputs, proof-of-existence and archival data renewal. https://www.etsi.org/deliver/etsi_ts/119100_119199/11910201/01.00.01_60/ts_11910201v010001p.pdf
- ETSI TR 119 100, signature creation and validation guidance: preserving certificate and revocation material for later validation. https://www.etsi.org/deliver/etsi_tr/119100_119199/119100/01.01.01_60/tr_119100v010101p.pdf
- GDPR Articles 5, 17 and 19: storage limitation, erasure and communication to recipients subject to applicable conditions and exceptions. https://eur-lex.europa.eu/eli/reg/2016/679/oj

These sources are design inputs, not a claim that the proposed ADGI protocol is certified, legally compliant or implemented. Legal applicability, retention bases and deletion exceptions require competent jurisdiction-specific review.

---

**Freeze:** Research-only. No code, tests, CI, PR, merge or deployment.


## 17. Cross-verifier semantic consistency

The [Cross-Verifier Semantic Consistency and Reproducible Validation Contract v1](causal-transportability-cross-verifier-semantic-consistency-and-reproducible-validation-v1.md) defines VPM/VER/VRB/SMP/VDR objects for versioned interpretation, parser/canonicalization determinism, independent verifier analysis, replay vectors and typed disagreement handling. EPM/ARR/HVD preservation alone does not ensure semantic agreement; historic and current policy evaluation remain separate, and erased payloads cannot be reconstructed from commitments.
