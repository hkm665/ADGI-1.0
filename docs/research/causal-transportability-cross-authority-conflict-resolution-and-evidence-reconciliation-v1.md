# Cross-Authority Conflict Resolution and Evidence Reconciliation Contract v1

**Status:** Research specification; NOT IMPLEMENTED; not an implementation-freeze approval.  
**Branch:** `chatgpt/causal-transportability-spec-20261219`  
**Scope:** Cross-generation, cross-authority event conflicts; scope-partitioned precedence; multi-source scientific evidence reconciliation; deletion/retention conflicts; auditable resolution.

## 1. Problem and non-goals

The Cross-Generation Revocation contract defines how late events enter a current generation, while Evidence Lineage/Migration defines provenance closure. Neither alone decides what to do when independently valid issuers make incompatible claims, when two source corrections disagree, or when a privacy instruction intersects a retention obligation.

This contract prevents four invalid shortcuts:

1. last-write-wins by wall-clock timestamp or ingestion order;
2. global authority ranking that ignores jurisdiction, purpose, subject, resource and action scope;
3. majority vote or source-counting that treats copied evidence as independent corroboration;
4. destructive conflict resolution that overwrites one claim, silently discards evidence, or globally revokes unrelated scopes.

This is not a legal adjudication engine, a universal truth oracle, or a mechanism for automatically reconciling every conflict. It defines when coexistence is valid, when a bounded resolution is possible, and when the system must preserve the conflict and abstain.

## 2. Normative invariants

- **No global total order:** events from independent authorities are only partially ordered unless a documented causal or governance relation establishes precedence.
- **Scope before precedence:** compare instructions only after canonicalizing and partitioning their effective scopes.
- **Authority is typed and bounded:** issuer legitimacy is evaluated for the event type, subject, purpose, jurisdiction, action, recipient and effective interval; authority in one domain does not imply authority in another.
- **No last-write-wins:** wall-clock timestamps and ingestion timestamps are evidence attributes, not universal conflict-resolution rules.
- **No majority truth:** source count is not epistemic authority; correlated copies do not create independent corroboration.
- **Preserve incompatible assertions:** unresolved scientific claims remain separately addressable and immutable.
- **Resolution is revisioned:** every decision creates an immutable resolution record; source assertions and prior resolutions are never overwritten.
- **No authority resurrection:** retired generations may contribute historical evidence but cannot resolve a current conflict or create current permission.
- **Fail closed only within affected consequential scope:** uncertainty blocks the affected use; it does not automatically erase unrelated evidence or deny unrelated scopes.
- **Deletion is not falsification:** erasure, retention restriction, scientific correction and authority revocation remain distinct event families.

## 3. Typed event and assertion model

Every candidate event MUST carry, where applicable:

- immutable event ID and canonical payload digest;
- event family and semantic effect;
- issuer principal, authority type, generation, key/role evidence and bounded capability;
- source-local sequence, predecessor/correction reference and checkpoint;
- effective-time interval with uncertainty, observed/issued time, ingestion time and time-source provenance;
- tenant, domain, subject, resource, relation path, purpose, data class, view, action, recipient, route and jurisdiction selectors;
- source object, claim/revision, dataset, measurement mapping and lineage references;
- legal basis/mandate reference where applicable, without the system inferring its legal validity;
- dependency closure and known common-mode dependencies;
- completeness/freshness assurance and unresolved fields.

Scientific assertions additionally bind estimand, population, treatment/intervention version, outcome definition, measurement process, conditioning set, target environment, effect scale and uncertainty representation. Two statements are not contradictory merely because their displayed values differ: first test whether they refer to the same estimand, population, intervention, measurement and time interval.

## 4. Partial-order relation, not a global event sort

For events e1 and e2, define a relation classifier returning one of:

- `CAUSALLY_PRECEDES`: verified predecessor/correction chain or protocol-defined causal dependency;
- `SAME_AUTHORITY_SEQUENCE`: same issuer generation and stream with contiguous authenticated sequence;
- `GOVERNANCE_PRECEDENCE`: explicit, applicable and verified delegation/statutory/contractual precedence for the exact scope;
- `TEMPORALLY_DISJOINT`: bounded effective intervals do not overlap;
- `INDEPENDENT_CONCURRENT`: no established precedence and scopes may coexist;
- `OVERLAPPING_CONFLICT`: incompatible effects overlap in scope/time;
- `ORDER_UNKNOWN`: chronology cannot be established because of clock, sequence, gap or lineage uncertainty;
- `IDENTITY_OR_DIGEST_EQUIVOCATION`: same event identity/sequence has conflicting immutable content.

Only the first three establish a precedence edge, and each edge must name its proof and exact scope. The resulting graph may contain incomparable events. A topological sort may be used for processing dependencies, but MUST NOT be interpreted as a truth ranking among incomparable events.

If the relation graph contains a cycle, contradictory predecessor declarations, same-sequence equivocation or an unclosed gap, mark the affected partition `EVENT_ORDER_CONFLICTED` or `EVENT_GAP_UNKNOWN`; do not repair it by selecting the event with the latest timestamp.

## 5. Authority-specific precedence and scope algebra

### 5.1 Authority classes are not globally rankable

The following are distinct authority domains, not a universal priority ladder:

- regulator/court/public authority issuing a legally binding instruction;
- data controller or other party with documented decision rights for a processing purpose;
- processor/recipient responsible for executing an instruction within its contracted role;
- source data steward issuing a scientific correction or retraction;
- trust/recovery authority changing key or generation acceptance;
- policy authority changing ADGI authorization semantics;
- user or subject submitting a correction/request;
- automated detector raising an anomaly or suspected compromise.

An automated detector can trigger quarantine/review but cannot impersonate a regulator, controller or scientific source. A source steward may correct its own dataset but cannot grant an unrelated user access. A processor's technical ability to delete a replica does not by itself establish the legal authority to decide whether deletion is required.

### 5.2 Scope partitioning

Before conflict resolution, expand selectors into canonical, disjoint partitions across the dimensions relevant to the event:

`tenant × domain × subject × resource × purpose × data-class × view × action × recipient/route × jurisdiction × effective-time interval`.

Partitioning MUST preserve relation-path and inheritance semantics from the P0 Scope Algebra contract. Unknown selector semantics, incomplete impact enumeration or unresolved resource re-parenting make the affected partition UNKNOWN; do not broaden a narrow instruction into a global one.

Two events may conflict on partition P1 while coexistence is valid on P2. Resolution status is therefore per partition, not a single global flag. A parent-scope deny constrains descendants only where the declared inheritance rule says so; sibling scopes do not inherit one another's grants or denials by accident.

### 5.3 Legal and contractual boundaries

For legal/retention conflicts, preserve jurisdiction, legal basis, controller/processor role, recipient, processing purpose, data-subject scope, record class, effective interval and the exact records covered. The system may enforce a verified instruction within its technical role, but MUST NOT infer which law prevails or invent an exception. Ambiguous or conflicting legal mandates enter `LEGAL_BASIS_REVIEW_REQUIRED`; consequential processing remains restricted for the affected scope pending competent review.

## 6. Conflict classes and allowed outcomes

| Conflict class | Example | Permitted outcome |
|---|---|---|
| Duplicate/replay | Same event and digest delivered twice | Idempotent duplicate; preserve receipt |
| Equivocation | Same event ID or sequence, different digest | Quarantine issuer stream; conflict ledger |
| Causal correction | Source correction supersedes its own prior version | New immutable source revision; recompute dependent claims |
| Concurrent independent observations | Two independent datasets differ | Coexist; assess estimand and dependence; widen identified/plausible set if justified |
| Same-estimand scientific contradiction | Comparable evidence supports incompatible effects | CONFLICTED; sensitivity/partial identification or review; no silent winner |
| Authority overlap | Two issuers claim incompatible instructions | Scope-specific precedence proof or authority review |
| Scope overlap, partial | Instructions overlap only for some subjects/purposes | Split partitions; resolve only covered intersection |
| Erasure vs legal hold | Delete instruction intersects documented hold | Restricted segregation and legal-basis review; no ordinary use |
| Route revocation vs queued dispatch | Provider route withdrawn while request awaits egress | EFA barrier/hold; route-specific re-evaluation |
| Retention expiry vs active dependency | Source expires while claims reference it | Apply retention policy; recompute/quarantine claims according to lawful retained evidence and policy |
| Unknown chronology/completeness | Clock conflict or missing source sequence | UNKNOWN; no precedence inferred |

Outcomes are typed: `COEXISTENCE_ALLOWED`, `RESOLVED_BY_CAUSAL_SUCCESSION`, `RESOLVED_BY_BOUNDED_AUTHORITY`, `PARTITIONED_PARTIAL_RESOLUTION`, `CONFLICTED_UNRESOLVED`, `LEGAL_BASIS_REVIEW_REQUIRED`, `ORDER_UNKNOWN`, `QUARANTINED`, `HISTORICAL_ONLY`, or `REJECTED_AS_UNAUTHORIZED`. These are conflict-resolution outcomes, not replacements for Claim, trust, privacy, authorization or dispatch lifecycle states.

## 7. Conflict Ledger (CL)

The Conflict Ledger is append-only and stores immutable conflict cases and resolution events. Minimum fields:

- conflict ID, schema version and creation generation;
- participant event IDs, digests, issuer identities/generations and source streams;
- affected Claim/Revision/dataset/route/record references;
- canonical scope partition IDs and selector version;
- effective-time intervals and chronology assurance;
- relation classification and proof references for every precedence edge;
- dependency/independence graph snapshot and completeness level;
- conflict class, incompatible propositions/effects and impact dimensions;
- per-partition status, containment action and permitted use tiers;
- reviewer/authority identities, role evidence, conflicts of interest and decision capability;
- rationale, evidence considered, dissent and unresolved assumptions;
- resolution manifest digest, approvals, TED/ICP/EFA receipts where enforcement is required;
- superseding resolution/event references and audit timestamps.

A CL entry is not itself an authorization grant. Updating a case appends a new event; no mutable “resolved=true” field may erase the prior conflict history. A case may be resolved for one partition and remain open for another. Global closure is prohibited until every declared affected partition is either resolved, explicitly excluded with proof, or recorded as unknown/quarantined.

## 8. Scientific evidence reconciliation

### 8.1 Establish comparability before combining

Before treating evidence as contradictory or combinable, compare:

1. target estimand and effect scale;
2. target population and environment;
3. intervention/treatment version and assignment mechanism;
4. outcome definition, measurement mapping and missingness;
5. covariate/conditioning set and selection mechanism;
6. observation window and temporal compatibility;
7. sampling design, selection/transport assumptions and support;
8. source lineage, common dependencies and evidence freshness.

An estimand or intervention mismatch is not solved by averaging. It may represent different questions, requiring separate Claims.

### 8.2 Independence and corroboration

Represent source lineage as a typed dependency graph. Distinguish:
- independent acquisition and independent measurement;
- separate copies or exports of one source;
- derived datasets sharing labels, code, annotators, instruments, registry or upstream provider;
- common-mode dependencies such as IdP, builder, clock, measurement pipeline or governance authority.

Only evidence whose relevant acquisition and error dependencies are sufficiently independent for the intended inference may count as independent corroboration. Two vendors republishing the same registry are one upstream evidentiary lineage for that fact. Independence is claim-, mechanism-, time- and purpose-specific, not a global source badge.

### 8.3 Combination rules

- **No arithmetic averaging by default.** Conflicting estimates are not resolved by their mean.
- **Bayesian combination** requires defensible likelihoods, calibration, prior specification and explicit dependence modeling; correlated evidence cannot be multiplied as independent likelihoods.
- **Model averaging** requires a declared model set and defensible weighting/validation assumptions; it does not cure omitted-variable or shared-data bias.
- **Partial identification** is preferred when assumptions identify a set rather than a point; preserve the full set and its assumptions.
- **Sensitivity analysis** varies explicit unmeasured-confounding, selection, measurement or transport parameters; do not collapse sensitivity into a confidence score.
- **Separate Claims** are required when estimands, populations, interventions or measurement semantics differ materially.
- **Re-derivation** is required when correction changes source data, mapping, graph, formula or assumptions that a prior Claim depends on.

A resolution record must identify which rule was used and why its assumptions apply. If no rule is defensible, retain `CONFLICTED_UNRESOLVED` and abstain from consequential use.

## 9. Erasure, retention and legal-hold interlock

Erasure and retention are separate obligation graphs. An erasure request may cover payload copies, indexes, caches, exports, recipients, backups and derived artifacts; a legal hold may cover only specified records, subjects, purposes, jurisdictions and intervals. Neither event automatically dominates globally.

Required behavior:

- validate the requester/issuer authority and exact scope independently of technical deletion capability;
- partition affected records by controller, processor, recipient, purpose, jurisdiction and hold basis;
- where a verified hold and erasure obligation overlap, stop ordinary processing, segregate/restrict the exact records, preserve only what competent legal review authorizes, and record the unresolved basis;
- do not retain extra records merely because a broad conflict exists;
- propagate deletion instructions to every declared recipient and track per-recipient acknowledgements;
- report `PARTIALLY_COMPLETED` when any required recipient/replica remains unconfirmed;
- maintain minimal tombstone/audit metadata only where a documented legal basis and retention rule permit it; pseudonymized or hashed data is not presumed anonymous;
- on backup restore, apply authenticated tombstones and hold restrictions before activation; incomplete deletion lineage means quarantine;
- independently propagate scientific impact to dependent Claims. Erasure does not itself prove a scientific proposition false, and a scientific correction does not itself authorize erasure.

No retention duration, jurisdictional hierarchy or legal exception is selected by this research contract.

## 10. Resolution protocol and state machine

Per conflict partition:

`RECEIVED → VALIDATED → PARTITIONED_BY_SCOPE → RELATION_CLASSIFIED`

Then one of:

- `COEXISTENCE_RECORDED` where no incompatible effects remain;
- `RESOLUTION_REQUIRED → REVIEW_PENDING → RESOLUTION_COMMITTED`;
- `CONFLICTED_UNRESOLVED`;
- `QUARANTINED`;
- `LEGAL_BASIS_REVIEW_REQUIRED`.

After a resolution is committed:

`RESOLUTION_COMMITTED → IMPACT_RECOMPUTE_PENDING → ENFORCEMENT_PENDING (if needed) → PROPAGATION_TRACKED → PARTITION_CLOSED`.

State transitions are append-only and idempotent. Resolution commits bind exact event digests, scope partition version, evidence snapshot, reviewer capability, rationale, decision-policy version and any required approval. Any material change to those inputs invalidates the approval and requires a new resolution revision.

A conflict resolution that changes current authorization, use eligibility or dispatch MUST flow through current PA → TED/ICP → EFA barrier protocol. The CL or reviewer cannot directly clear an EFA barrier. A resolution affecting scientific admissibility requires a new Claim Revision/SCC as applicable; it cannot edit the old Claim in place.

## 11. Use-tier behavior while conflicts remain

- **U0 historical audit:** may display the conflicting records and their provenance, clearly marked unresolved/under investigation; no current permission is implied.
- **U1 explanation:** must disclose material disagreement, source dependence and scope limitations.
- **U2 recommendation:** widen the plausible/identified set where mathematically justified, recommend data collection or defer; no midpoint substitution.
- **U3 consequential action:** hard stop for the affected scope when authority, chronology, scientific validity, deletion/hold status or impact closure is unresolved.
- **U4 automated consequential action:** hard stop for any material unresolved conflict in its dependency closure; only a separately validated and bounded unaffected scope may proceed.

Unrelated scopes may proceed only if partition closure, lineage independence and absence of inherited restrictions are positively established. “No known conflict” is not equivalent to a complete conflict search.

## 12. Failure, adversarial and recovery requirements

1. Late old-generation correction cannot supersede a current revision without current bridge validation and scoped authority.
2. Same sequence/different digest is equivocation, not a race to choose the later arrival.
3. Two independent issuers with no precedence remain incomparable.
4. A source correction applies only to its declared source/scope unless impact closure proves broader dependencies.
5. A controller instruction cannot be expanded to unrelated tenants, purposes or recipients.
6. Processor execution acknowledgement cannot be mistaken for controller decision authority.
7. Duplicated upstream evidence cannot satisfy an independence requirement.
8. Clock-source compromise yields bounded chronology or UNKNOWN, never timestamp ranking.
9. Partial inventory/impact enumeration prevents global closure.
10. A legal hold does not authorize ordinary processing of held data.
11. Erasure completion at one recipient does not imply global completion.
12. A new ALLOW cannot erase an older HARD_BLOCK absent the exact barrier-resolution protocol.
13. Conflict resolution cannot resurrect retired keys, roles, approvals or routes.
14. Reviewer collusion or shared identity/build dependencies must be included in the trust dependency graph.
15. A conflict case with missing participants or scope partition proof remains open.
16. A resolution digest mismatch invalidates the resolution certificate.
17. EFA partial fan-out is reported as partial; no global success claim.
18. Provider handoff already completed cannot be described as recalled by later conflict resolution.
19. A new source correction creates a new revision and recomputes dependent claims.
20. A retention/erasure conflict preserves minimal lawful audit evidence only under a separately documented basis.
21. Independent new evidence may narrow a conflict set but cannot retroactively rewrite the old record.
22. If no competent authority or defensible statistical rule can resolve the conflict, abstention is the correct terminal outcome for consequential use.

## 13. Required owner decisions (P0)

Before implementation freeze, accountable owners must decide and document:

- canonical authority taxonomy and proofing requirements per jurisdiction and event family;
- precedence/delegation registry, versioning, challenge and emergency process;
- canonical scope dimensions, partition algorithm, inheritance and resource re-parenting semantics;
- accepted clock uncertainty and source-sequence retention/replay horizons;
- minimum inventory/impact-closure assurance by event class and use tier;
- conflict reviewer roles, separation of duties, independence and appeal process;
- statistical combination/partial-identification methods allowed for each Claim class;
- controller/processor/recipient responsibility mapping and legal escalation path;
- erasure, legal-hold, backup and tombstone retention rules by applicable jurisdiction;
- CL storage authority, append-only guarantees, export/restore and independent audit;
- U0–U4 conflict thresholds and exact unaffected-scope release conditions.

## 14. Normative relationships

- Cross-Generation Revocation/Late Evidence governs old-generation event admission, bridge validation and typed impact.
- Evidence Lineage/Migration governs provenance and migration closure; this contract adds cross-authority reconciliation.
- P0 Authority Scope/Revocation governs authority roles, scope algebra and EFA enforcement; this contract does not create a second authorization authority.
- Typed Authority Event Enforcement and Enforcement Completeness govern TED, ICP, ABR and barrier application.
- Decision Risk Policy governs U0–U4 use thresholds and abstention.
- Snapshot Closure governs scientific snapshot and estimand compatibility.
- Evidence Lifecycle/OGM governs immutable Claim/Revision/Run/Handle identities.
- Privacy deletion and legal retention remain distinct from scientific falsity and trust revocation.

## 15. References and limits

- Lamport, *Time, Clocks, and the Ordering of Events in a Distributed System* (1978): motivates causal partial ordering; a logical order is not a global truth ranking. https://lamport.azurewebsites.net/pubs/time-clocks.pdf
- Pearl, *Causality* (2nd ed.) and transportability literature: causal identification depends on graph, estimand and assumptions, not source voting.
- Manski, *Partial Identification of Probability Distributions* (2003): motivates preserving identified sets under incomplete assumptions.
- GDPR Articles 5, 17 and 19: storage limitation, erasure and communication to recipients subject to applicable exceptions and legal basis. https://eur-lex.europa.eu/eli/reg/2016/679/oj
- RFC 9162 Certificate Transparency v2: append-only Merkle structures and consistency proofs; does not establish completeness of all event sources or legal authority. https://www.rfc-editor.org/rfc/rfc9162.html

These references motivate component-level constraints only. They do not determine jurisdiction-specific legal precedence, certify ADGI implementation, or prove scientific validity.

---

**Freeze:** Research-only. No code, tests, CI, PR, merge or deployment.


## 16. Verifiable completeness and anti-manipulation evidence

The [Conflict Verifiability and Anti-Manipulation Proof Contract v1](causal-transportability-conflict-verifiability-and-anti-manipulation-proof-contract-v1.md) defines the evidence package required before claiming that conflict intake, event enumeration, scope partitioning, precedence registry, reviewer process and Conflict Ledger history are complete and resistant to specified manipulation. Its central boundary is explicit: proofs establish properties only within an authenticated declared inventory/query boundary; they do not prove that the declared universe contains every real-world source. CREP proof vectors do not replace this contract's conflict semantics or current PA/TED/ICP/EFA enforcement.
