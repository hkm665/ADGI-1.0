# Conflict Verifiability and Anti-Manipulation Proof Contract v1

**Status:** Research specification only; NOT IMPLEMENTED; does not authorize implementation freeze.  
**Scope:** Verifiable completeness and anti-manipulation controls for cross-authority conflict detection, scope partitioning, precedence rules, independent review and Conflict Ledger integrity.

## 1. Purpose and hard boundary

The Cross-Authority Conflict Resolution contract defines how conflicts are classified and resolved. This contract defines what evidence is required before ADGI may claim that the conflict search, affected-scope enumeration, rule selection, review and resolution history are complete and resistant to specified manipulation.

A cryptographic proof can establish a relation over a committed dataset, query, algorithm and trust configuration. It cannot prove that the declared dataset contains every real-world source, that an authority's legal interpretation is correct, that a reviewer is honest, or that a statistical model is scientifically true. Every proof therefore MUST state its boundary and residual unknowns.

**No proof of the declared set is a proof that the declared set is the universe.** Completeness claims must be bounded by authenticated inventory authorities, scope, time, query semantics and independent reconciliation.

## 2. Non-negotiable invariants

1. **Bounded completeness:** every completeness assertion names the universe it covers, who declared that universe, how its boundary was established, and what remains outside it.
2. **No silent omission:** excluded, inaccessible, malformed, late or unresolved items are counted and classified; they are not silently filtered.
3. **Proof-carrying query:** every affected-event and scope enumeration binds a fixed snapshot, canonical query, schema, index/build version and result commitment.
4. **No operator self-certification:** a party that controls the source inventory, query engine, proof generator or ledger cannot alone certify its own completeness.
5. **No trust by quorum count alone:** reviewer/witness independence is assessed through typed dependency and control graphs, not names, organizations or key count alone.
6. **No mutable history:** conflict cases, reviewer assignments, recusals, votes, rationales and resolutions are append-only events.
7. **No hidden policy downgrade:** authority precedence, partition semantics, reviewer policy and proof thresholds are version-pinned; rollback or downgrade is detectable.
8. **Unknown is not complete:** any missing proof, sequence gap, inaccessible partition, stale checkpoint or unverified dependency prevents a complete assurance result for the affected scope.
9. **No scalar assurance score:** component proofs remain separately visible; a weighted average cannot compensate for a failed hard requirement.
10. **Resolution is not permission:** proof of a conflict resolution does not grant data access, clear EFA barriers or authorize provider dispatch.

## 3. Proof package architecture

A Conflict Resolution Evidence Package (CREP) is an immutable manifest binding the following typed proof objects:

- **SICP — Source Inventory Closure Proof:** the bounded source universe and its inventory-of-inventories.
- **ECP — Event Enumeration Completeness Proof:** complete enumeration of candidate events within the declared source universe, snapshot and query.
- **SPP — Scope Partition Proof:** deterministic, disjoint and covering partition of the affected scope within the declared boundary.
- **PRP — Precedence Registry Proof:** current authority/delegation/precedence rules, their provenance, version continuity and anti-rollback evidence.
- **DIP — Dependency Independence Proof:** relevant shared-control dependencies and the bounded independence claim for reviewers, witnesses, sources and validators.
- **RIP — Review Integrity Proof:** reviewer eligibility, assignment, conflict-of-interest disclosure, separation of duties, challenge and dissent records.
- **LCP — Ledger Consistency Proof:** append-only history, inclusion/consistency evidence, checkpoint continuity and split-view monitoring for Conflict Ledger.
- **RVP — Reproducibility/Validation Proof:** deterministic replay of scope classification and the resolution procedure against the pinned inputs and software.
- **Residual Unknowns Statement:** explicit inaccessible systems, unverified issuers, unresolved legal/epistemic questions, timing gaps and assurance limits.

CREP binds each proof digest, schema/version, verifier identity/build, trust generation, source snapshot, creation-time interval, validity window, scope, use tier and dependency graph root. Any change to a bound field creates a new package and invalidates approvals over the old digest.

## 4. Source Inventory Closure Proof (SICP)

### 4.1 Inventory-of-inventories

The source universe must be assembled from typed inventories, not a single administrator-maintained list. Depending on the conflict class, inventories may include:

- source registries, data catalogs, event brokers and API integrations;
- databases, object stores, replicas, caches, exports, backups and restore catalogs;
- identity/role/authority registries and delegated mandate registries;
- provider/recipient/processor lists and route registries;
- regulatory/legal-hold/retention instruction intake channels;
- Claim/Revision and typed lineage registries;
- operational logs, incident systems, transparency witnesses and external checkpoints.

Each inventory record binds owner, system identity, generation, control plane, enumeration method, snapshot/checkpoint, coverage interval, known exclusions and attestation. Duplicate inventories sharing one administrative/control plane are not independent corroboration.

### 4.2 Closure levels

- **SIC-MACHINE-BOUNDED:** authenticated machine enumeration over a fixed, independently anchored inventory boundary; all declared partitions and query results are verifiable.
- **SIC-ATTESTED-BOUNDED:** inventory completeness depends partly on accountable owner attestations, independently challenged and witnessed.
- **SIC-PARTIAL:** one or more declared inventories or partitions are inaccessible, stale or not independently reconciled.
- **SIC-OPEN:** the system boundary itself is unknown, disputed, or controlled solely by an untrusted party.

Even SIC-MACHINE-BOUNDED does not prove that the organization discovered every real-world system or off-platform communication channel. A scope requiring sources outside the bounded inventory cannot be certified complete.

### 4.3 Independence challenge

At least one independent reconciliation path must compare the inventory against a source not administered by the inventory owner (for example, contract/recipient records, network integration records, billing/vendor records, external regulatory intake receipts or independently held backup catalogs). This is not a fixed universal list: owners must select evidence appropriate to the domain and disclose common dependencies. If all paths derive from the same control plane, the result remains attested or open, not machine-independent.

## 5. Event Enumeration Completeness Proof (ECP)

ECP binds:

- source inventory root and assurance level;
- immutable source snapshot/checkpoint per inventory partition;
- canonical event query, query language/version, authorization context and time window;
- schema, normalization, deduplication and event-family classification versions;
- index/query engine build digest and independent verifier digest;
- total candidate count, accepted count, rejected count, duplicate count, malformed count, late-arrival count, inaccessible partition count and unresolved count;
- ordered event-ID/digest commitment, partition roots and authenticated range boundaries;
- explicit exclusions with reason and authority;
- source sequence continuity, checkpoint freshness and gap/equivocation findings;
- independent challenge/query result and signed receipt.

### 5.1 What proves completeness

For a finite, ordered, authenticated event index, use authenticated range/ordered-set proofs that demonstrate both membership and boundary coverage over the fixed snapshot. A Merkle inclusion proof proves a listed item is included; it does not prove that all matching items were listed. A plain digest over the returned list proves only that this list has not changed since commitment. A non-inclusion proof for a key proves absence of that key under the data structure's semantics; it does not prove no other unindexed source or alias exists.

For query-based stores, the query result must be bound to a snapshot and canonical query, and the engine's completeness guarantee must be independently validated or attested. If the underlying engine cannot provide a verifiable range/completeness proof, classify ECP as ATTESTED or OPEN rather than MACHINE.

### 5.2 Late arrival and freeze detection

A signed checkpoint is not enough if the issuer can freeze the stream. Require independent checkpoint freshness observations, monotonic source sequence/checkpoint continuity, a bounded maximum observation delay, and reconciliation against external receipts or downstream mirrors. Unknown delay or an unobservable freeze window means ECP cannot certify the interval as complete.

## 6. Scope Partition Proof (SPP)

SPP binds the canonical scope algebra version, input selectors, relation/inheritance semantics, resource graph snapshot, partition algorithm/build digest, resulting disjoint partitions and excluded/unresolved regions.

For finite selector domains, prove:
- **coverage:** union of partitions equals the declared affected scope;
- **disjointness:** pairwise intersections are empty unless an explicit overlap partition is retained for adjudication;
- **conservation:** input scope cardinality/measure equals partitioned plus explicitly excluded plus unresolved scope;
- **determinism:** same canonical inputs and version yield the same normalized partition set;
- **lineage:** every partition maps back to the source selector and relation path that generated it.

For non-finite or predicate-defined scopes, a symbolic proof is acceptable only if the predicate language, domain assumptions and solver are pinned and independently replayable. If predicates include unknown aliases, dynamic group membership, external relation paths or mutable resource hierarchies, the affected portion is UNKNOWN until snapshot and closure evidence exist.

Never claim that all affected subjects/resources were enumerated merely because the returned partition list has a Merkle root. SPP proves partitioning of the declared input boundary, not completeness of the input boundary; it depends on SICP/ECP and the source Scope Algebra authority.

## 7. Precedence Registry Proof (PRP)

PRP binds the exact registry of authority types, mandate/delegation records, jurisdiction and purpose mappings, precedence edges, scope restrictions, effective intervals, revocation state, policy version, approver set and activation checkpoint.

Required anti-rollback controls:
- monotonic policy generation and sequence;
- authenticated predecessor hash and signed checkpoint;
- independent witness/monitor observations;
- explicit expiry and freshness policy;
- rejection of unrecognized downgrade paths and forked registry histories;
- old/new registry diff with impact analysis over open and previously resolved conflicts;
- proof that every precedence edge is authorized for its exact event family and scope.

A higher policy version is not automatically more legitimate. Emergency replacement requires the separately governed recovery/bootstrap protocol. A precedence registry cannot create legal authority: it records verified mandates and governance decisions under a named legal review process. Legal validity remains a bounded external determination.

## 8. Dependency Independence Proof (DIP)

### 8.1 Typed graph

DIP models relevant dependencies as typed nodes/edges, including:
- natural persons, legal entities, employer/contracting relationships and beneficial control;
- IdP, federation, MFA/recovery, HR/role systems and privileged-access management;
- devices, key custody, HSM/KMS, cloud accounts, administrators and support operators;
- source repositories, builders, compilers, package registries, validators and deployment systems;
- data providers, collection instruments, labelers, annotators, upstream registries and model providers;
- time sources, DNS/network, monitoring, backups and recovery channels;
- witness/log operators, governance bodies, legal reviewers and appeal authorities.

Edges represent control, administration, funding, identity federation, key custody, build dependency, data derivation, common source, shared infrastructure, appointment/removal power or recovery dependency.

### 8.2 Independence is purpose-specific

For each required independent role or source, state the adversary/failure assumptions and compute shared dependency cut sets over the relevant graph. A person using a different key but the same compromised IdP is not an independent reviewer. Two organizations using the same outsourced administrator, KMS tenant, source registry or data acquisition pipeline may not be independent for the threat being tested.

DIP reports:
- dependency graph snapshot and completeness assurance;
- declared failure/adversary budget;
- minimal shared dependency cut sets found;
- unobserved/unknown dependencies;
- whether the required threshold survives the stated compromise assumptions;
- which proof claims are downgraded by common-mode risk.

No finite graph proves absolute independence. DIP is always bounded by inventory coverage and the threat model.

## 9. Review Integrity Proof (RIP)

RIP is an auditable process proof, not a proof that a human is honest or correct. It binds:

- reviewer identity proofing and role appointment evidence;
- scope- and task-specific decision capability;
- assignment algorithm/version and selection seed or auditable draw;
- recusals, declared financial/organizational/personal conflicts and dependency links;
- separation between evidence producer, query operator, reviewer, approver and enforcement operator;
- blinded review where feasible, independent second review for high-impact cases, recorded dissent and appeal;
- exact evidence bundle shown to each reviewer, including excluded evidence and unresolved unknowns;
- review timestamps as bounded intervals with time-source evidence;
- reviewer rationale, signed decision and any conditions;
- post-decision challenge window, correction channel and supersession chain.

A reviewer may not approve a claim outside their competence or authority. A statistical reviewer does not decide legal precedence; a legal reviewer does not certify causal identification; a source steward does not independently validate their own disputed correction. The required reviewer composition depends on the conflict class.

For U3/U4, the evidence producer, source owner, primary reviewer and final approver must not collapse into one actor or one common-control domain. If no independent qualified reviewer is available, the outcome is DEFER/ABSTAIN, not self-approval.

## 10. Conflict Ledger Consistency Proof (LCP)

LCP binds the Conflict Ledger's append-only sequence, event IDs/digests, case/partition references, prior checkpoint, current checkpoint, inclusion and consistency proofs, witness policy version, witness signatures, gossip/monitor observations and retention/availability status.

Required controls:
- every received event, rejection, exclusion, reviewer action, recusal, dissent, resolution and propagation receipt is logged;
- ledger entries are append-only; corrections are new entries referencing the superseded record;
- clients retain/pin checkpoints and compare consistency proofs;
- independent monitors gossip checkpoints and report same-size/different-root or inconsistent-history forks;
- witness set and threshold come from relying-party policy, not from the log operator's receipt;
- log operator's own witness does not count as independent witness;
- missing gossip connectivity or stale checkpoints is surfaced as SPLIT_VIEW_UNCHECKED / FRESHNESS_UNKNOWN, not PASS;
- ledger availability failure does not authorize rewriting or silently dropping events; local signed queue plus reconciliation is required.

A transparency log proves committed history properties, not truth of submitted content, completeness of all event intake channels, or legitimacy of issuer authority.

## 11. Reproducibility and anti-p-hacking controls (RVP)

For scientific conflict resolutions, RVP binds:
- preregistered estimand, target population, effect scale, outcome and intervention version;
- hypotheses, inclusion/exclusion criteria, subgroup definitions and sensitivity parameter ranges fixed before result inspection where feasible;
- source snapshot and measurement/label mapping digests;
- causal graph, selection diagram, formula AST, identification proof and solver version;
- all attempted specifications, failed runs, discarded models and reasons, not only the selected successful run;
- random seeds, software/environment digests, numerical tolerances and convergence diagnostics;
- independent rerun or independently implemented verifier for high-impact conclusions;
- sensitivity/multiverse analysis and the full identified/plausible set, not just a selected point estimate.

Exploratory analysis is allowed but must be labeled exploratory. A post-hoc hypothesis cannot be presented as preregistered. Independent reproduction checks computational reproducibility under pinned inputs; it does not prove that the assumptions, source data or causal graph are true.

## 12. Assurance composition and fail-closed rules

CREP reports a vector, never a scalar:

`(inventory, event-enumeration, scope-partition, precedence-registry, dependency-independence, review-integrity, ledger-consistency, scientific-reproducibility, freshness)`.

Each component is one of `MACHINE_VERIFIED_BOUNDED`, `INDEPENDENTLY_ATTESTED_BOUNDED`, `PARTIAL`, `OPEN`, `FAILED`, or `NOT_APPLICABLE_WITH_REASON`. The report also states the boundary and residual unknowns.

A CREP can be:
- `CREP-CLOSED-BOUNDED`: all required components meet the use-tier assurance profile within an explicit boundary;
- `CREP-ATTESTED-BOUNDED`: one or more required components rely on independent accountable attestations;
- `CREP-PARTIAL`: a declared partition or required proof is incomplete;
- `CREP-OPEN`: the source universe, scope boundary or trust assumptions are not closed;
- `CREP-CONFLICTED`: proofs or witnesses disagree;
- `CREP-STALE`: freshness/sequence/checkpoint constraints exceeded.

No aggregate score can upgrade a failed hard component. For U3/U4, required proof failure, open completeness, stale authority registry, unverified reviewer independence, ledger fork, or unresolved scope partition is a hard stop for the affected scope. U0 may preserve historical inspection with explicit warning; U1/U2 must disclose limits and cannot present bounded proof as universal completeness.

## 13. Protocol and mutation ordering

1. Freeze a conflict-case snapshot and create a unique case generation/nonce.
2. Collect source inventory attestations and independent challenge evidence.
3. Build SICP; if OPEN/PARTIAL, record boundary and stop any global-completeness claim.
4. Execute canonical event query and produce ECP against fixed snapshots.
5. Canonicalize selectors and produce SPP; quarantine unresolved partitions.
6. Resolve precedence registry version and produce PRP; reject rollback/fork/stale state.
7. Build DIP and assign qualified reviewers under RIP.
8. Commit every intake, exclusion, challenge, reviewer action and dissent to the Conflict Ledger; obtain LCP checkpoints.
9. Execute pinned resolution procedure and produce RVP.
10. Compose CREP; bind exact evidence digest, scope, use tier and residual unknowns.
11. For any consequential policy/enforcement effect, current PA validates the resolution and issues typed TED/ICP; EFA applies its own barrier/order protocol. CREP never directly authorizes.
12. Monitor late arrivals, inventory changes, registry supersession, witness forks and dependency graph changes. Any material change creates a new CREP and triggers scoped re-evaluation.

No stage may silently reuse an old completeness proof after its inventory, query, scope, authority registry, dependency graph or checkpoint changes.

## 14. Threat and failure cases

1. Inventory owner hides an event broker: SICP downgraded unless independent reconciliation detects/ bounds it.
2. Query operator omits one partition: ECP fails range/count/partition reconciliation; no closed claim.
3. Source freezes its event stream: freshness/checkpoint observations fail; ECP stale or open.
4. Event is late after closure: new event reopens affected partition and produces new CREP; old resolution remains historical.
5. Scope parser drops a wildcard/alias: SPP fails coverage or unresolved predicate check.
6. Dynamic group membership changes after snapshot: new generation/re-evaluation required.
7. Authority registry is rolled back: PRP monotonic generation/checkpoint mismatch.
8. Registry owner inserts self-serving precedence: independent mandate proof and governance review fail or downgrade PRP.
9. Two witnesses share operator/IdP/KMS: DIP detects common cut; threshold assurance reduced.
10. Reviewer and source owner share control: RIP requires recusal/independent reviewer; U3/U4 stops if unmet.
11. Reviewer omits dissent: append-only audit and reviewer-signed evidence-bundle digest expose mismatch where controls hold; otherwise assurance remains attested/open.
12. Statistical analyst searches many models and reports only one: RVP requires full attempted-specification ledger and exploratory label.
13. Transparency log shows two roots: LCP becomes CONFLICTED; no timestamp-based winner.
14. Witness network is partitioned: split-view status unchecked; cannot claim global non-equivocation.
15. Signed receipt is valid but issuer unauthorized: authenticity passes, authority proof fails independently.
16. Merkle root is valid but source inventory incomplete: integrity passes, completeness remains open.
17. Independent reruns share compromised source/spec: DIP records common dependency; reproducibility does not upgrade epistemic validity.
18. Legal review is unavailable: legal precedence remains unresolved; system does not infer a winner.
19. CREP package is replayed after policy change: generation/nonce/expiry mismatch rejects it.
20. One affected partition remains unenumerated: no global case closure.
21. Conflict Ledger is unavailable: signed local intake queue retained; affected high-impact action remains held until reconciliation.
22. New dependency graph reveals common-mode control: affected independence proofs are invalidated and reviewer/source evidence reclassified.
23. An excluded event is later shown relevant: exclusion rationale is superseded, affected case reopened and new resolution revision created.
24. A proof verifier is compromised: all outputs within its build/config/operator scope are quarantined and independently revalidated; old proofs are not rewritten.

## 15. Required acceptance criteria

A future implementation must demonstrate, at minimum:

- exact replay of SICP/ECP/SPP/PRP/LCP against pinned snapshots and independently supplied test vectors;
- omission, hidden-partition, late-arrival, stream-freeze and same-sequence equivocation detection;
- proof that partition union/disjointness and conservation hold for finite scopes, and safe UNKNOWN for unsupported predicates;
- registry rollback, fork, stale checkpoint and unauthorized precedence insertion rejection;
- dependency cut-set detection for shared IdP, KMS, cloud admin, builder, source data and governance dependencies;
- reviewer recusal, assignment manipulation, common-control, missing dissent and evidence-bundle substitution tests;
- ledger split-view, stale witness, disconnected gossip and restore/replay tests;
- scientific multiverse/specification-hiding and independent-reproduction tests;
- per-partition partial closure with no global-success overclaim;
- U0–U4 behavior under each proof assurance level;
- proof invalidation after any bound snapshot, query, scope, registry, dependency or verifier change.

These are future acceptance criteria, not tests run or implementation claims.

## 16. P0 owner decisions

Before implementation freeze, accountable owners must select:
- authoritative inventory owners and independent reconciliation sources per event family;
- event intake channels, maximum observation delay, sequence/checkpoint retention and late-event reopen policy;
- canonical query language, authenticated index/proof format and verifier governance;
- scope algebra, predicate language, resource snapshot and partition proof method;
- authority/precedence registry governance, legal review boundary and emergency rollback/re-root process;
- threat model, independence graph completeness and accepted shared-dependency cut sets;
- reviewer qualifications, recusal thresholds, assignment and appeal policy;
- statistical preregistration, exploratory-analysis and independent reproduction standards;
- Conflict Ledger operators, witness set, quorum, gossip and checkpoint retention;
- U0–U4 assurance profiles, freshness limits and affected-scope fail-closed rules.

## 17. Normative relationships

- Cross-Authority Conflict Resolution defines conflict semantics; this contract adds proof requirements and does not change its event relation taxonomy.
- Enforcement Completeness/Recovery governs TED/ICP/ABR and impact-set enforcement; ECP/SPP are evidence for bounded enumeration, not substitutes for ICP or EFA.
- Recovery Quorum/Witness Intersection governs RAQ/TWQ independence; DIP applies dependency analysis to the reviewers, inventory authorities and ledger witnesses.
- Evidence Lineage/Migration governs typed provenance and inventory closure; SICP/ECP extend it for conflict-case completeness.
- P0 Authority Scope/Revocation governs current PA/EFA authority; PRP does not create legal authority or an alternate PA.
- Decision Risk Policy governs U0–U4 use; CREP assurance is a proof vector consumed by that policy.
- Cross-Generation Revocation/Late Evidence governs late events and reopening; no closed CREP suppresses a valid later event.

## 18. References and limitations

- RFC 9162, *Certificate Transparency Version 2.0*: Merkle inclusion and consistency proofs support committed-log integrity and append-only verification, not completeness of every real-world event source or issuer authority. https://www.rfc-editor.org/rfc/rfc9162.html
- IETF SCITT Architecture (Internet-Draft): describes signed statements, append-only transparency services, receipts, non-equivocation and replayability; transparency does not prevent dishonest or compromised issuers. Draft status and version must be checked at implementation time. https://datatracker.ietf.org/doc/html/draft-ietf-scitt-architecture-10
- IETF SCITT transparency profile drafts discuss operator-only receipts versus witness-quorum/split-view-resistant receipts; these remain drafts and are design inputs, not final standards. https://datatracker.ietf.org/doc/html/draft-laurie-scitt-tmif-profile-01
- Lamport, *Time, Clocks, and the Ordering of Events in a Distributed System* (1978): causal partial order is distinct from a total timestamp order. https://lamport.azurewebsites.net/pubs/time-clocks.pdf

These references support component design only. They do not prove ADGI's future inventory boundary, human reviewer honesty, legal conclusions, scientific assumptions or implementation security.

---

**Freeze:** Research-only. No code, tests, CI, PR, merge or deployment.


## 19. Long-term preservation and proof renewal

The [Long-Term Proof Preservation, Cryptographic Agility and Erasure Contract v1](causal-transportability-long-term-proof-preservation-crypto-agility-and-erasure-v1.md) defines EPM/ATPM/ARR/HVD objects for preserving and revalidating CREP proof packages across algorithm, key, trust-generation and schema transitions. Archive renewal preserves a bounded historical verification chain; it does not prove source truth, current authority or universal inventory completeness. Privacy erasure remains independent and may make reproduction unavailable.


## 20. Verifier conformance and proof interpretation

The [Cross-Verifier Semantic Consistency and Reproducible Validation Contract v1](causal-transportability-cross-verifier-semantic-consistency-and-reproducible-validation-v1.md) adds versioned Validation Profile Manifests, execution records, replay bundles, semantic migration proofs and append-only verifier disagreement records. CREP proof completeness remains bounded by its declared inventory/query/scope; verifier agreement does not prove correctness, and unresolved material semantic disagreement blocks consequential use.


## 21. Governance proof for normative profile changes

The [Validation Specification Governance and Anti-Rollback Contract v1](causal-transportability-validation-specification-governance-and-anti-rollback-v1.md) defines NCP, typed C0–C5 change classes, role separation, test-corpus stewardship, approval-to-activation separation, anti-rollback and emergency containment. CREP may verify only the declared governance inventory and checkpoint boundary; transparency does not confer authority or semantic correctness.



## Related research update — independent audit and monitor manipulation proof

See [Continuous Assurance Governance, Monitor Integrity, Independent Audit and Accountability Contract v1](causal-transportability-continuous-assurance-governance-monitor-integrity-independent-audit-and-accountability-v1.md). CREP's SICP/ECP/SPP/DIP/RIP/LCP/RVP proof families are extended with MTP/MCR/MPR/MIR and AAP/AWP/AFR/RMR: prove monitor identity/runtime, coverage denominator and exclusions, detector calibration/ground truth, auditor mandate/independence, reproducible workpapers and remediation. A sampled audit cannot claim exhaustive closure; curated dashboards are not raw evidence; auditor agreement is not truth. Findings, dissent, challenge and appeals are append-only and bounded by declared scope. Audit output cannot issue ALLOW or clear an EFA barrier.
