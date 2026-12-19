# Verifier Runtime Conformance and Adoption Proof Contract v1

**Status:** Research specification only; NOT IMPLEMENTED; no implementation-freeze authorization.  
**Scope:** Evidence that each deployed/running ADGI verifier actually executes the approved VPM, schema, canonicalization, test-corpus and policy tuple, including runtime configuration, hot updates, caches, offline nodes, heterogeneous fleets and partitioned rollout.

## 1. Problem statement

The Validation Specification Governance contract establishes who may approve and publish a normative profile. It does not by itself prove that a running verifier has loaded that exact profile, that its runtime behavior remains bound to it, or that every verifier capable of processing consequential evidence has been inventoried.

A registry may correctly report profile generation G while a node:
- runs an older or unauthorized verifier binary;
- loads a different schema or canonicalization table from a mutable mount;
- uses a stale policy cache or feature flag;
- partially applies a hot update and mixes components from two generations;
- resumes after a long pause with expired attestation;
- runs from an offline image whose trust checkpoint is stale;
- has been rolled back at container, VM, firmware or configuration layer;
- loads unmeasured plugins, native libraries, locale/timezone data or dynamically fetched rules;
- reports a signed deployment manifest while executing a different in-memory configuration;
- is omitted from the fleet inventory, service mesh, queue consumer, batch worker or disaster-recovery pool.

Therefore **approved profile ≠ deployed profile ≠ loaded profile ≠ executing behavior**. Runtime conformance requires a chain of separately scoped evidence, freshness, inventory closure and enforcement.

## 2. Normative invariants

1. **Exact tuple binding:** every verification execution binds exact verifier artifact, VPM, schema, canonicalization, test corpus, algorithm/trust policy, configuration and relevant runtime dependencies.
2. **Measured state is bounded:** boot/firmware/container measurements prove only what the measurement chain actually covers; they do not prove source correctness or semantic validity.
3. **No self-attested runtime PASS:** a verifier's own log is not sufficient proof that it ran the declared binary/configuration.
4. **No mutable unbound inputs:** every behavior-affecting input is immutable, measured, version-pinned or explicitly recorded as external dynamic input.
5. **Atomic profile activation:** no execution may observe a mixed profile tuple during update.
6. **Freshness is execution-specific:** a prior attestation cannot be replayed as proof of current runtime state.
7. **Inventory is explicit and bounded:** fleet coverage claims must state the authenticated inventory/query boundary, exclusions and unknowns.
8. **Offline is not current:** offline nodes may perform only explicitly permitted historical/local operations under bounded policy; they cannot claim current U3/U4 eligibility without fresh reconciliation.
9. **Partitioned adoption is reported honestly:** partial rollout never becomes global ACTIVE by averaging or dashboard aggregation.
10. **Admission checks actual executor:** the node that will perform validation must satisfy the required conformance gate; a healthy coordinator cannot vouch for an unmeasured worker.
11. **Revocation is enforced at execution boundary:** stale nodes cannot continue high-impact validation merely because they hold cached ALLOW or prior profile authorization.
12. **No evidence conflation:** software identity, runtime integrity, profile conformance, scientific correctness, authority, freshness and fleet completeness remain separate dimensions.

## 3. Runtime Conformance Tuple (RCT)

Define a canonical RCT for each verifier execution:

- verifier product and implementation identity;
- immutable executable/image/package digest;
- source tree, build recipe, compiler/toolchain and dependency closure digests;
- firmware/boot chain and relevant OS/runtime identity;
- VPM digest and generation;
- schema digest and generation;
- canonicalization/parser profile digest;
- test corpus digest and generation;
- cryptographic/algorithm policy digest;
- semantic policy snapshot and effective generation;
- verifier configuration digest, including defaults and environment-derived settings;
- plugin/extension/native library identities;
- model/runtime dependency identity where applicable (model weights, tokenizer, inference runtime, prompt/template/rule bundle if they can affect validation);
- locale, timezone, numeric implementation and relevant external data tables;
- feature flags, fallback modes, compatibility switches and debug/degraded modes;
- loaded-at and execution interval with time-source identity and uncertainty;
- node/partition identity and deployment generation;
- attestation evidence references and freshness nonce;
- execution input manifest digest and output/result record digest.

The RCT MUST distinguish **declared**, **built**, **deployed**, **loaded**, and **observed-at-execution** values. If an input cannot be measured, it is listed as UNMEASURED with a bounded risk statement; it is not silently omitted.

## 4. Runtime evidence objects

### 4.1 Runtime Deployment Manifest (RDM)

RDM describes intended deployment:
- deployment ID and rollout generation;
- exact RCT tuple expected;
- artifact digests and provenance;
- target service, cluster, region, partition and node class;
- allowed configuration values and forbidden overrides;
- update strategy and activation boundary;
- rollback/recovery policy;
- expected node inventory query and inventory authority;
- minimum runtime security posture;
- policy/VPM effective interval;
- signed approval and transparency checkpoint references.

RDM is an intent declaration, not proof of actual execution.

### 4.2 Runtime Attestation Evidence (RAE)

RAE is a fresh, challenge-bound statement from a supported hardware/software measurement chain. It binds:
- verifier/node identity and key;
- verifier-generated unpredictable nonce supplied by verifier coordinator or admission authority;
- measured boot/firmware chain where available;
- executable/image and configuration measurements;
- loaded profile component measurements;
- relevant runtime policy state;
- attester identity, implementation and known limitations;
- monotonic boot/session counter or anti-replay context;
- time interval/uncertainty and freshness policy;
- evidence signature and certificate/revocation context.

RAE proves only the measured claims under the attester's trust and measurement model. TPM/TEE/secure boot evidence does not prove that the measured source code is benign, that the VPM is scientifically correct, or that all behavior-affecting inputs were measured.

### 4.3 Runtime Load Record (RLR)

RLR is emitted at the point the verifier atomically loads a complete RCT tuple. It binds RDM, RAE, actual loaded digests, config resolution, plugin closure, policy generation and activation transaction. It records any mismatch as a typed failure.

### 4.4 Verification Execution Receipt (VERX)

VERX binds a single validation run to:
- execution ID and input manifest digest;
- exact RCT tuple and RLR;
- fresh RAE or explicitly permitted attestation lease;
- validation profile and policy snapshot;
- stage-level outputs and error/degraded states;
- runtime configuration snapshot;
- external dynamic inputs;
- node identity and partition;
- output bundle digest;
- execution start/end interval and clock uncertainty.

A VERX is not a scientific correctness certificate or action authorization. It is evidence of which declared runtime context performed a particular validation execution, within the measured boundary.

### 4.5 Fleet Adoption Proof (FAP)

FAP reports adoption for a bounded inventory snapshot:
- inventory authority and query/snapshot identity;
- expected nodes/services/workers and partitions;
- observed nodes and unique identities;
- per-node RDM/RLR/RAE/VERX status;
- excluded, unavailable, unknown, duplicate and late-joining nodes;
- queue consumers, autoscaling pools, standby/DR regions and batch jobs;
- coverage numerator/denominator and proof boundary;
- inventory completeness level and residual unknowns;
- witness/checkpoint and freshness.

A signed list or dashboard count does not prove completeness of the fleet. FAP must state the inventory boundary and how hidden service accounts, autoscaling, ephemeral workers and alternate execution paths are discovered.

## 5. Runtime conformance dimensions

Report independent dimensions, not one “compliant” score:

- **Artifact identity:** binary/image digest matches approved release.
- **Boot/runtime integrity:** measured chain satisfies required baseline.
- **Profile identity:** VPM/schema/canonicalization/test corpus/policy digests match approved tuple.
- **Configuration integrity:** effective runtime settings and flags match allowed values.
- **Dependency closure:** loaded plugins/libraries/data tables are identified and within approved closure.
- **Execution binding:** a specific VERX binds the actual run to the tuple.
- **Freshness:** challenge, revocation and policy checkpoints are current for the use tier.
- **Inventory coverage:** all nodes capable of relevant execution are inside the declared inventory boundary.
- **Enforcement coverage:** nonconforming nodes are technically prevented from consequential execution.
- **Semantic conformance:** separate verifier conformance evidence and independent differential tests; runtime attestation alone does not establish this.
- **Scientific validity:** separate causal/evidence assessment; runtime conformance does not validate scientific assumptions.

Each dimension uses PASS_BOUNDED, ATTESTED_BOUNDED, PARTIAL, OPEN, FAILED, NOT_MEASURED or NOT_APPLICABLE_WITH_REASON. A hard failure cannot be offset by another dimension's pass.

## 6. Load and activation protocol

A profile update is a transaction over the entire RCT tuple:

1. **STAGED:** download candidate artifacts into an isolated immutable slot; verify signatures, digests, governance approval and transparency checkpoint.
2. **PREVALIDATED:** verify compatibility, dependency closure, configuration policy, anti-rollback generation and local health.
3. **QUIESCING:** stop admitting new runs to the old slot; existing runs either finish under pinned old tuple or are cancelled/marked incomplete under explicit policy.
4. **ATOMIC_SWITCH:** atomically switch the execution pointer to the complete new tuple; do not hot-reload components independently.
5. **POST_SWITCH_ATTESTED:** obtain fresh attestation and RLR for the new tuple.
6. **CANARY:** execute approved non-consequential conformance vectors and differential checks; canary outputs are not business decisions.
7. **ACTIVE_PARTITIONED:** mark only verified nodes/partitions active; unknown nodes remain ineligible for gated uses.
8. **RECONCILED:** produce FAP, compare expected and observed inventory, close exclusions or retain explicit unknowns.

If atomic switching cannot be guaranteed, use process replacement or node drain/restart. Never allow one execution to combine parser from generation G, schema G+1 and policy G-1.

## 7. Hot update, cache and dynamic configuration

### Hot update
- Every behavior-affecting component is part of the RCT.
- Updates are staged as immutable complete bundles; mutable in-place file replacement is prohibited for consequential verifiers.
- A running execution pins one RCT for its full lifetime.
- A profile switch creates a new RLR and generation; it does not mutate prior VERX.
- Partial load, failed component or unknown dependency yields LOAD_INCOMPLETE and blocks U3/U4.

### Configuration and feature flags
- Defaults are explicit and hashed; “unset” is not equivalent to a default unless the profile defines it.
- Environment variables, remote config, tenant overrides, command-line flags and emergency toggles are captured in effective configuration.
- Dynamic flags require signed, scoped, expiring configuration records and current policy checks.
- Debug, fallback, permissive parser, legacy compatibility and fail-open modes are separately declared and normally prohibited for U3/U4.
- Runtime changes outside the approved config policy create a new RCT and require re-attestation.

### Caches
- Cache keys include RCT digest, policy generation, tenant/scope and input identity as applicable.
- Cached validation results cannot be reused across profile generations unless an explicit equivalence proof covers the exact result class and scope.
- Cached attestation is not a fresh challenge response.
- Cache invalidation is not authorization revocation; current execution gate checks the latest required revocation/policy epoch.
- Cache miss or unavailable freshness source must fail according to use tier, not silently use stale ALLOW.

### External dependencies
- Remote schemas, plugin registries, tokenizer files, model endpoints, time services and feature-flag services are either pinned/versioned and included in RCT or recorded as dynamic inputs with their own authority/freshness proof.
- DNS/service discovery destination identity and TLS trust are operational security inputs, not semantic profile identity.
- If an external dependency changes during a run, the execution must either pin a stable snapshot or record a bounded mixed-time dependency and downgrade/stop according to policy.

## 8. Offline nodes and stale attestations

Offline operation is a distinct capability mode, not a way to bypass freshness.

- Offline package must include signed RDM/RCT, profile artifacts, trust bundle, minimum generation/checkpoint, expiry policy, allowed use tier and revocation freshness assumptions.
- Offline node must persist monotonic local generation and detect rollback across reboot; if secure monotonic storage is unavailable, state that limitation.
- It must not issue current U3/U4 eligibility when unable to establish current trust/revocation/policy state.
- U0 historical inspection may be allowed with conspicuous OFFLINE_HISTORICAL_ONLY status.
- U1 explanation may be allowed only if policy permits and output states the last verified checkpoint and time uncertainty.
- U2 recommendations require explicit offline risk policy and should abstain when new evidence or policy may have arrived.
- U3/U4 require online or otherwise independently verifiable freshness and admission fence; stale cached authorization is insufficient.
- On reconnect, node enters RECONCILIATION_REQUIRED, verifies current governance checkpoint, trust/revocation state, incident events and generation floor, then re-attests before consequential work.
- Any detected rollback, missed revocation window or unknown event gap quarantines the node until reconciliation.

## 9. Attestation freshness and challenge protocol

Freshness must be tied to the specific execution/admission, not just periodic heartbeat.

A challenge binds:
- unpredictable nonce and intended verifier identity;
- target node and execution/partition;
- required RCT digest and minimum generations;
- policy/revocation checkpoint;
- attestation profile and allowed evidence age;
- use tier and purpose;
- challenge expiry and replay scope.

The verifier checks nonce uniqueness, response signature, attester trust, measured fields, certificate status, freshness interval, boot/session counter and consistency with RDM. A nonce prevents replay of a prior response but does not prevent a compromised attester from lying about unmeasured state.

A short-lived attestation lease may reduce overhead only if:
- it is scoped to one node, exact RCT, use tier and bounded time interval;
- revocation and policy changes invalidate it through a reliable fence;
- node restart, config mutation, plugin load, profile switch or trust change forces new attestation;
- lease expiry blocks new consequential executions;
- no lease is treated as a bearer authorization token.

## 10. Admission enforcement and execution routing

The scheduler/coordinator must route only to a node with valid current conformance evidence for the requested use tier and scope.

Admission sequence:
1. resolve target Claim/Revision and validation purpose;
2. choose eligible verifier partition;
3. verify FAP/inventory status for the relevant pool;
4. challenge or validate bounded attestation lease;
5. verify RCT and RLR exact match;
6. check current policy, revocation and trust epochs;
7. acquire execution admission fence bound to node, RCT, purpose and input digest;
8. dispatch the validation run;
9. emit VERX and reconcile actual execution identity.

If the worker is replaced after admission, the fence must bind to the replacement's identity and evidence; a scheduler's earlier approval cannot be transferred blindly. A stale worker must be unable to bypass the controlled execution path. The design must account for pause/resume, lease expiry and split-brain coordinators using fencing tokens enforced at the execution owner.

This gate is distinct from the existing ASC/Admission Fence for provider dispatch. Reuse of terminology does not imply the same authority or transaction domain. Verifier execution admission and external provider egress remain separate enforcement boundaries.

## 11. Fleet inventory and completeness

The inventory boundary must include every component capable of executing or influencing verification:
- API services and synchronous workers;
- queue consumers, scheduled jobs and retry/dead-letter processors;
- autoscaling and ephemeral containers;
- batch/offline processing;
- disaster recovery, warm standby and regional failover;
- administrative/debug tools and break-glass paths;
- plugin or extension execution;
- third-party managed verifier services;
- shadow/canary instances that may emit results.

Inventory proof requires authenticated sources, query snapshot, canonical filters, duplicate/late joiner accounting, partition mapping, expected-versus-observed reconciliation and independent challenge of omissions. Multiple inventory feeds derived from the same cloud control plane do not count as independent evidence.

Completeness levels:
- **FIC-MACHINE-BOUNDED:** machine-verifiable membership within a fixed authenticated control-plane/query boundary.
- **FIC-INDEPENDENTLY-ATTESTED:** bounded inventory independently reconciled by an authorized reviewer.
- **FIC-PARTIAL:** known gaps/exclusions remain.
- **FIC-OPEN:** boundary or enumeration cannot be established.

Even FIC-MACHINE-BOUNDED does not prove that no unregistered execution path exists outside the declared boundary. Consequential global claims require explicit organization/system boundary and residual unknowns.

## 12. Failure and quarantine states

Per node/partition:
- EXPECTED_NOT_SEEN;
- ATTESTATION_PENDING;
- ATTESTED_BOUNDED;
- PROFILE_MISMATCH;
- CONFIG_MISMATCH;
- DEPENDENCY_UNKNOWN;
- LOAD_INCOMPLETE;
- STALE_ATTESTATION;
- INVENTORY_UNRECONCILED;
- ROLLBACK_DETECTED;
- ATTESTATION_CONFLICT;
- QUARANTINED;
- ACTIVE_BOUNDED;
- OFFLINE_HISTORICAL_ONLY;
- RETIRED.

Per fleet:
- ADOPTION_COMPLETE_BOUNDED;
- ADOPTION_PARTIAL;
- ADOPTION_UNKNOWN;
- ADOPTION_FORKED;
- ADOPTION_STALE;
- ADOPTION_QUARANTINED.

A fleet-level ACTIVE status is permitted only for the exact bounded inventory snapshot, with every required partition accounted for and all hard gates satisfied. Any omitted or unknown execution-capable partition prevents a global-complete claim.

## 13. Typed change and incident propagation

Map events to runtime effects without collapsing all state:
- VPM/schema semantic change → new RCT generation, compatibility check and possible revalidation.
- verifier binary compromise → quarantine affected build and all dependent runtime attestations.
- configuration drift → invalidate RLR/lease and block new runs.
- attester/root compromise → trust re-evaluation; do not infer scientific data falsehood automatically.
- policy/revocation update → invalidate stale admission and caches under current enforcement epoch.
- inventory source compromise → FAP completeness becomes UNKNOWN/PARTIAL.
- node loss/offline → adoption status changes; does not automatically invalidate independent nodes.
- privacy erasure → execution evidence retention follows data minimization; do not preserve forbidden payload merely to maintain runtime auditability.

A node may return only through fresh reconciliation and scoped reactivation. Historical VERX remains immutable and is re-evaluated under the relevant incident impact; it is not rewritten in place.

## 14. Use-tier gates

- **U0:** may inspect historical VERX and last-known runtime tuple; clearly label stale/offline/unmeasured status.
- **U1:** explain which verifier/profile/config executed and identify missing measurements.
- **U2:** require current enough runtime evidence for the recommendation policy; disclose partial fleet coverage and abstain if a relevant worker pool is unknown.
- **U3:** require fresh node-specific attestation, exact RCT/RLR, current policy/revocation fence, bounded inventory and enforcement of nonconforming-node exclusion.
- **U4:** additionally require independent attestation/inventory controls, tested rollback/quarantine, full relevant fleet adoption evidence, operational monitoring and explicit reauthorization.

A passing runtime attestation cannot override scientific hard stops, missing causal identification, invalid authority, privacy restrictions or decision-risk policy.

## 15. Adversarial acceptance scenarios

1. Registry advertises approved VPM G, but node loads G-1; RCT mismatch blocks.
2. Container digest matches but mutable mounted schema differs; dependency/config measurement catches mismatch.
3. Parser is hot-updated while an execution is running; execution remains pinned or is aborted, never mixed.
4. Feature flag switches to permissive mode after attestation; lease invalidated and new execution blocked.
5. Cached PASS from prior VPM is replayed; RCT cache key prevents cross-generation reuse.
6. Old attestation response is replayed for a new run; nonce mismatch rejects it.
7. Attester reports only boot measurement while plugin closure is unmeasured; dimension remains OPEN/NOT_MEASURED.
8. Offline node misses a revocation event; it cannot claim U3/U4 current eligibility on reconnect until reconciliation.
9. Node resumes from snapshot with lower monotonic generation; rollback detected or limitation explicitly prevents consequential use.
10. Autoscaling creates an unregistered worker; FAP becomes partial/unknown and scheduler excludes it.
11. Queue retry consumer runs old binary after main API rollout; inventory/adoption proof exposes mixed fleet.
12. DR region remains on stale schema; global adoption cannot be marked complete.
13. Dashboard averages 99% adoption while one high-risk partition is unknown; partition-specific hard gate blocks.
14. Worker is replaced after admission; execution fence requires fresh identity and evidence.
15. Registry freeze serves same old digest with increasing local timestamps; independent freshness challenge detects stale head.
16. Signed RDM is correct but deployed artifact differs; RAE/RLR detects actual mismatch.
17. TPM quote is valid but code has a semantic vulnerability; runtime integrity does not imply correctness, and independent validation remains required.
18. Two attesters share compromised firmware/update control plane; independence assessment downgrades assurance.
19. Locale/timezone changes numeric/date parsing; effective runtime input is bound to RCT.
20. Remote plugin endpoint changes during run; pinned snapshot or external dependency record required.
21. One node is quarantined but scheduler still routes via alternate endpoint; enforcement coverage test fails.
22. Verifier emits VERX without input manifest digest; receipt is incomplete and unusable for reproducibility.
23. Profile rollback is attempted after a faulty release; only forward recovery generation is accepted.
24. Inventory query omits scheduled jobs; independent inventory reconciliation marks closure open.
25. Node key is valid but role appointment was revoked; identity authentication cannot satisfy runtime admission.
26. Attestation lease survives a policy revocation due cache delay; enforcement epoch/fence must prevent new runs.
27. A verifier's self-reported RLR claims a digest different from measured runtime; contradiction enters ATTESTATION_CONFLICT.
28. Privacy erasure removes payload but leaves VERX; receipt reports replay limits without retaining prohibited content.

## 16. P0 owner decisions

Before implementation freeze, accountable owners must select:
- supported attestation technologies and their measurement boundaries;
- RCT canonical schema and component coverage;
- immutable artifact and configuration packaging;
- atomic update/process replacement strategy;
- attestation challenge, freshness and lease policies by U0–U4;
- trusted inventory sources, control-plane independence and FIC proof level;
- autoscaling, queue, batch, DR and third-party verifier discovery;
- node identity, key lifecycle and role appointment checks;
- runtime admission/fencing enforcement owner and bypass prevention;
- offline capability and monotonic storage requirements;
- cache key, invalidation and policy-epoch behavior;
- telemetry/VERX retention, privacy minimization and erasure handling;
- incident containment, fleet quarantine and scoped reactivation procedures;
- independent conformance test ownership and operational red-team plan.

## 17. Normative relationships

- Validation Specification Governance governs normative changes and profile activation; this contract proves runtime adoption and execution binding.
- Cross-Verifier Semantic Consistency defines VPM/VER/VRB/SMP/VDR semantics; VERX records which runtime tuple performed a particular validation execution.
- Long-Term Proof Preservation governs durable evidence and historical verification; runtime receipts must preserve their own profile and trust lineage without retaining prohibited payload.
- OGM Runtime Compatibility defines Claim/Revision/Run/Handle and storage/ACL boundaries; RCT/VERX must bind to the correct Run identity and must not confuse global memory identity with shared model context.
- ASC/Dispatch Runtime Boundary governs external provider handoff; verifier execution admission is a separate boundary and cannot reuse provider egress receipts as runtime proof.
- Implementation Readiness Audit remains the controlling readiness summary; this document adds P0 dependencies and does not imply production implementation.

## 18. References and limitations

- IETF RATS Architecture (RFC 9334) describes attester, verifier, relying party and appraisal concepts; attestation conclusions remain bounded by Evidence and Endorsement claims. https://www.rfc-editor.org/rfc/rfc9334
- TPM 2.0 specifications define measured boot and quote mechanisms; a valid quote does not prove application semantics or absence of all runtime compromise. https://trustedcomputinggroup.org/resource/tpm-library-specification/
- IETF SUIT architecture (RFC 9019) informs firmware/software update manifest design; it does not establish that an application profile is scientifically correct. https://www.rfc-editor.org/rfc/rfc9019
- NIST SP 800-193, Platform Firmware Resiliency Guidelines, informs protect/detect/recover concepts for platform firmware; application-level RCT and fleet completeness remain ADGI design obligations. https://csrc.nist.gov/pubs/sp/800/193/final
- SLSA provenance can describe build provenance and artifact relationships; builder trust and runtime loaded-state proof remain separate. https://slsa.dev/spec/v1.0/

These references are design inputs only. They do not certify ADGI runtime conformance, prove full fleet discovery, establish implementation completion or authorize consequential use.

---

**Freeze:** Research-only. No code, tests, CI, PR, merge or deployment.


## 19. Remote-attestation trust appraisal and coverage

The [Remote Attestation Trust-Chain and Measurement-Coverage Contract v1](causal-transportability-remote-attestation-trust-chain-and-measurement-coverage-v1.md) defines the ATG/MCM trust and coverage conditions for RAE. A valid quote or fresh nonce does not prove complete measurement, collector integrity, correct Reference Values, sound appraisal policy or Relying Party authorization. Runtime RCT/VERX evidence must preserve the attestation appraisal lineage and residual unknowns.


## 20. Asset identity and runtime exposure binding

The [Asset Identity, SBOM/VEX/CSAF Correlation and Runtime Exposure Proof Contract v1](causal-transportability-asset-identity-sbom-vex-csaf-runtime-exposure-proof-v1.md) adds AIR asset-generation identity, inventory closure, immutable artifact/SBOM binding, runtime component observations, reachability and remediation proof. RCT/VERX/FAP evidence must bind to the exact asset generation and runtime execution context; fleet adoption or runtime attestation alone does not establish component applicability, vulnerable-code reachability or effective patch activation.

## Related research update — post-recovery continuous assurance

See [Post-Recovery Continuous Assurance, Drift Detection and Re-Quarantine](causal-transportability-post-recovery-continuous-assurance-drift-detection-and-requarantine-v1.md). RAC is only a scoped activation-time decision; ongoing eligibility requires AP-bound PRAP/CAO/AER, drift classification, freshness/freeze detection, fleet adoption and monitor independence. Re-quarantine must use typed authority and EFA ordering; monitoring alerts and SLOs are not enforcement proofs.


## Related research update — monitor and audit runtime conformance

See [Continuous Assurance Governance, Monitor Integrity, Independent Audit and Accountability Contract v1](causal-transportability-continuous-assurance-governance-monitor-integrity-independent-audit-and-accountability-v1.md). Monitors, meta-monitors, audit agents, evidence-acquisition tools and remediation workers are themselves runtime subjects: bind their binary/build/dependencies, loaded MTP/PRAP, detector/corpus/policy, configuration, source path, privilege and execution node into RCT/RLR/VERX/FAP evidence. A signed deployment manifest does not prove active observation, complete inventory or independent audit. Include monitor silence, alert routing, queue consumers, audit jobs, stale workers and common KMS/IdP/cloud/time/build dependencies in fleet adoption and runtime coverage. No runtime conformance result authorizes policy or clears EFA barriers.
