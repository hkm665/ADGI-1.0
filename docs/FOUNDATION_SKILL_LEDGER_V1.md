# FoundationSkill Ledger v1 — implementation contract

Status: initial implementation committed; runtime execution integration and external custody remain open.

## What this component is

`adgi.foundation_skill_ledger` implements a versioned artifact lifecycle for bounded, declarative, non-parametric skills. It is not a neural model, does not update model parameters, and does not infer a skill from raw documents by itself.

A skill artifact contains:
- stable `skill_id` and `task_family`;
- human-readable description;
- input/output contract objects;
- an allowlisted sequence of declarative operator references;
- explicit preconditions and failure boundaries.

Arbitrary Python, shell, SQL, dynamic imports, and executable code are not accepted as skill operators. The initial allowlist is intentionally small. An operator name is not proof that its semantics are correct; implementations and task-specific oracles still need to be added and independently tested before production execution.

## Lifecycle

`synthesized -> eligible -> promoted -> deprecated`

A candidate is created in `synthesized`. It cannot be loaded as active. Eligibility requires all of:
1. `license_status` is `approved_reuse` or `not_applicable`;
2. `content_review_status` is `expert_approved`;
3. `verification_status` is `passed`;
4. non-empty independent oracle identity and evidence reference.

Promotion is a separate explicit operation requiring approver identity and approval reference. No operation automatically promotes a candidate. Only the active pointer to a hash-verified `promoted` version is returned by `load_active_skill`.

Rollback is explicit and audited. A prior promoted version can be restored by an identified approver with an approval reference.

## Persistence and integrity

The ledger is JSON with schema version `foundation-skill-ledger.v1`. Every artifact stores a canonical SHA-256 digest. Load validates schema, each artifact, its digest, lifecycle state, and active pointers. Save validates first and uses a temporary file plus atomic replace to avoid partial JSON writes.

The event list records monotonically increasing ledger revisions and lifecycle actions. This is an application-level audit trail, not tamper-proof storage: a user able to rewrite the whole ledger can rewrite events too. Production deployment must add append-only/remote audit storage, access control, concurrency control, backup, and signed approvals.

## Current limitations — do not overclaim

- This module is not yet registered as a production Runtime capability.
- The allowlisted operators are currently contract names; the module does not execute them.
- JSON Schema semantics are not yet fully enforced against inputs/outputs.
- Oracle evidence references are required strings, not cryptographically authenticated attestations.
- Expert approval identity is recorded, not authenticated by this library.
- The ledger is local-file persistence, not a distributed transactional store.
- TRAIN/VALIDATION/SEALED_TEST custody is not implemented here. A local `sealed_test` label is not an external blind-test guarantee.
- The module does not generate skills from examples. A separate induction engine must produce candidate artifacts and retain training-data lineage.

## Minimum acceptance tests

The test module covers: candidate cannot be loaded before promotion; unregistered operators rejected; license and expert-review gates fail closed; clean-process JSON reload; artifact hash tampering detection; duplicate artifact rejection; explicit version promotion and rollback; atomic persistence round-trip.

Passing these tests demonstrates this module's local lifecycle behavior only. It does not certify end-to-end learning, skill correctness, production authorization, or full repository health.
