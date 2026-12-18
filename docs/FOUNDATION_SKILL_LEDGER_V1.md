# FoundationSkill Ledger v1 — implementation contract

Status: initial implementation committed; runtime execution integration and external custody remain open.

## What this component is

`adgi.foundation_skill_ledger` implements a versioned artifact lifecycle for bounded, declarative, non-parametric skills. It is not a neural parameterized model, does not update parameterized model parameters, and does not infer a skill from raw documents by itself.

A skill artifact contains:
- stable `skill_id` and `task_family`;
- immutable source-example lineage: dataset ID/version, SYNTHESIS_INPUT-only split, unique source example IDs and SHA-256 hashes, generator ID, code/dependency/validator versions;
- human-readable description;
- input/output contract objects;
- an allowlisted sequence of declarative operator references;
- explicit preconditions and failure boundaries.

Arbitrary Python, shell, SQL, dynamic imports, and executable code are not accepted as skill operators. The initial allowlist is intentionally small. **Current skill expressiveness is limited to declarative field/contract validation; it is not Python programming, SQL query generation, or general software-engineering competence.** An operator name is not proof that its semantics are correct; implementations and task-specific oracles still need to be added and independently tested before production execution.

## Lifecycle

`synthesized -> eligible -> promoted -> deprecated; any non-revoked state -> revoked (with an audited reason)`

A candidate is created in `synthesized`. The persisted lifecycle enum contains only reachable states; unused `proposed` and `validated` labels are excluded rather than advertised as transitions. A synthesized candidate cannot be loaded as active. Eligibility requires all of:
1. `license_status` is `approved_reuse` or `not_applicable`;
2. `content_review_status` is `expert_approved`, with reviewer identity, domain and evidence reference;
3. `verification_status` is `passed`;
4. `oracle_kind` is a closed non-generative enum (`python3_exec`, `sqlite3_exec`, `json_schema`, `shell_exec`, `human_expert`);
5. generator, oracle and reviewer identities are distinct, and the generator matches immutable source-example lineage;
6. a negative-case test passed with its own evidence reference;
7. a unique validation run ID, SHA-256 of the validation report and validation dataset, an explicit VALIDATION split marker, and positive record/pass counts (all records must pass).

Promotion is a separate explicit operation requiring approver identity and approval reference. No operation automatically promotes a candidate. Only the active pointer to a hash-verified `promoted` version is returned by `load_active_skill`.

Rollback is explicit and audited. A prior promoted version can be restored by an identified approver with an approval reference; rolling back to the already-active version is rejected as a no-op. `revoke_skill` provides an audited terminal revocation path and removes an active pointer so revoked skills cannot load.

## Persistence and integrity

The ledger is JSON with schema version `foundation-skill-ledger.v1`. Every artifact stores a canonical SHA-256 digest over version, parent version, skill body, creation time, lifecycle state and evidence. Validation evidence is deep-copied into an immutable event snapshot; promotion evidence is separately bound to a `promoted` or `rollback` event. The ledger validator reconstructs lifecycle proof from the event chain and rejects promoted artifacts without matching validation and promotion events. Validation run ID, report digest, dataset digest, split name and sample/pass counts are included in the immutable validation evidence snapshot. The audit event list is hash-chained with contiguous revisions. Load validates schema, artifact digests, event-chain hashes, lifecycle state, and active pointers. Save validates first and uses a temporary file plus atomic replace to avoid partial JSON writes.

The event list records monotonically increasing ledger revisions and lifecycle actions. The event chain detects partial edits, but an attacker able to rewrite the whole ledger can recompute it. The module therefore exposes an external HMAC anchor contract (`create_ledger_anchor` / `verify_ledger_anchor`); the anchor and a key of at least 32 bytes must be held outside the repository by an independent custodian. `load_ledger(..., require_anchor=True)` refuses unanchored loading. HMAC is a shared-secret integrity mechanism, not non-repudiation; production still needs independent key custody, append-only remote audit, access control, concurrency control, backup and signed human approvals.

## SYNTHESIS_INPUT-only symbolic rule synthesis prototype

adgi.foundation_skill_rule synthesizer is the first bounded symbolic rule synthesizer. It consumes only explicitly labelled SYNTHESIS_INPUT records with verified canonical record hashes, groups them by one task family, and induces a declarative JSON payload validator from repeated positive/negative examples (field types, observed finite enums, and numeric bounds only where counterexamples support a side). A candidate is stored as synthesized; no rule synthesizer operation can mark it eligible or promote it.

screen_rule_candidate_on_validation accepts only VALIDATION records and reports screening accuracy. It deliberately reports independent_oracle_required=true: the current screening interpreter is not an independent oracle. SEALED_TEST is not accepted by either induction or this evaluator, and no sealed data is read. Promotion still requires separate machine-oracle evidence, negative-case evidence, expert review and explicit human approval. This prototype is limited to JSON payload-validation task families; it is not a general Python/SQL rule synthesizer.

## Runtime execution

`adgi.foundation_skill_runtime` interprets only the allowlisted, declarative validators. It supports a deliberately small JSON Schema subset and rejects unknown schema keywords. `foundation_skill_execute_active` exposes execution through the unified Runtime; it loads only a hash-verified promoted version and does not mutate business state. It is not a general code execution engine.

## Current limitations — do not overclaim

- This module is not yet registered as a production Runtime capability.
- The allowlisted operators are currently contract names; the module does not execute them.
- JSON Schema semantics are not yet fully enforced against inputs/outputs.
- Reviewer/oracle identities and evidence references are recorded and cross-checked for separation, but are not cryptographically authenticated attestations.
- Expert approval identity is recorded, not authenticated by this library.
- The ledger is local-file persistence, not a distributed transactional store. The external HMAC anchor is a verification interface; the repository does not provision or operate an independent custodian.
- Hash chaining detects partial/tampering changes but does not stop a privileged actor from rewriting the entire file and recomputing hashes.
- SYNTHESIS_INPUT lineage is required for candidate creation; VALIDATION and SEALED_TEST must not be included in the skill's source-example list.
- A negative-case evidence reference is mandatory, but the ledger does not itself execute or authenticate the external negative-case test.
- SYNTHESIS_INPUT/VALIDATION/SEALED_TEST custody is not implemented here. A local `sealed_test` label is not an external blind-test guarantee.
- The bounded synthesizer generates only JSON payload-validation rule candidates from labelled examples; it does not produce a general parameterized model, dense representation or checkpoint.

## Minimum acceptance tests

The test module covers: candidate cannot be loaded before promotion; unregistered operators rejected; license and expert-review gates fail closed; clean-process JSON reload; artifact hash tampering detection; duplicate artifact rejection; explicit version promotion and rollback; atomic persistence round-trip.

Passing these tests demonstrates this module's local lifecycle behavior only. It does not certify end-to-end learning, skill correctness, production authorization, or full repository health.
