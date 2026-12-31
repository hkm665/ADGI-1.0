# Dynamic-capacity growth-event manifest contract

**Status:** implementation contract / pre-integration audit. No native checkpoint schema or production training behavior is changed by this document.

## 1. Why the current test is not the final manifest contract

The passing growth-event store test currently records `growth_event` inside `training_state`. The durable store's outer manifest metadata records the native checkpoint schema, `model_config`, tokenizer metadata, and checkpoint-state digest. It does not expose a separately validated growth-history/architecture manifest. Consequently, the current test proves the event survives as training metadata, but not that the durable architecture manifest itself describes the growth history.

Static source audit:
- `save_native_checkpoint()` serializes `model_config`, `model_state`, optimizer/training/trainability/runtime/data states; it currently has no first-class capacity-growth manifest field.
- `load_native_checkpoint()` validates the model config and state-dict shapes before mutating the model/optimizer. It currently does not validate a growth-event chain.
- `save_native_checkpoint_to_store()` builds outer metadata from native schema, `model.config.to_dict()`, tokenizer metadata and a checkpoint-state digest.
- `CheckpointStore.commit_checkpoint()` canonicalizes and hashes the complete outer manifest metadata as part of the idempotent commit request, and atomically advances the generation only after its lease/CAS checks.
- `restore_native_checkpoint_candidate()` restores an isolated deep-copied model/optimizer candidate and returns training state, runtime state and store head. It can carry an additional validated manifest without mutating the live model.

## 2. Required first-class representation

The growth history must be a separate, versioned object, not an undocumented dictionary hidden in arbitrary training metadata.

Top-level contract (schema v1):
- `schema = "adgi-capacity-growth-manifest-v1"`
- `representation = "shared_ffn_basis"`
- `coordinate_id_scheme = "append_only_integer_v1"`
- `initial_width`: positive integer.
- `current_width`: positive integer, equal to the final event's `to_width`, or `initial_width` when there are no events.
- `capacity_levels`: strictly increasing unique positive absolute capacities, each no larger than `current_width`.
- `events`: ordered list of growth events.
- `head_event_sha256`: null for no events, otherwise the final event digest.

Each event:
- `schema = "adgi-capacity-growth-event-v1"`
- `sequence`: zero-based contiguous event index.
- `from_width`, `to_width`: strictly increasing; `from_width` must equal the prior manifest width.
- `added_coordinates`: exactly the append-only integer range [from_width, to_width).
- `ewc_policy = "reject_growth_while_active"` for this pilot.
- `previous_event_sha256`: null for first event, otherwise previous event digest.
- `event_sha256`: SHA-256 of canonical JSON of the event with the digest field omitted.

The event chain is immutable and append-only. Existing coordinate IDs are never renumbered, reused, or reinterpreted. Width reductions, coordinate compaction/reordering, and silent changes to capacity-level semantics are rejected by this schema and require a new explicit migration schema.

## 3. Binding to model configuration and checkpoint

The manifest's `current_width` must equal `model_config.dynamic_capacity_width`. Its `capacity_levels` must equal the model config's serialized absolute capacity levels. A mismatch must fail before any live model, optimizer, RNG, replay, or data-provider mutation.

The native checkpoint payload should carry the validated manifest as a dedicated top-level field. The durable CheckpointStore outer metadata should include the same manifest plus its canonical digest. The duplicated values must be byte-for-byte canonical-equivalent; disagreement is corruption, not a precedence rule.

Legacy checkpoints without this field remain loadable only when no dynamic-capacity growth manifest is expected. If the caller supplies an expected manifest, absence is a hard failure. A checkpoint that contains a manifest must validate it even if the caller did not request strict matching.

The candidate restore result should expose the validated manifest explicitly, not force callers to extract it from `training_state`.

## 4. Atomicity and idempotency

- Validate the complete manifest, event chain, config binding, tensor shapes, optimizer parameter mapping, and EWC policy before mutating live objects.
- Store commit metadata must include the manifest and its digest, so reusing an idempotency key with a different growth history is rejected by the existing request-digest contract.
- A failed store commit must not advance the durable generation. It may leave only an unreferenced immutable object, consistent with existing CheckpointStore semantics.
- Candidate restore must not alter live model/optimizer/RNG. Activation remains an explicit caller action after the candidate is accepted.
- This manifest layer does not by itself make live model growth and store commit one atomic cross-object transaction. Growth must remain staged on candidate model/optimizer objects until the durable commit succeeds; only then may the trainer swap its active references.

## 5. Required tests before any NativeTransformer forward integration

1. Empty initial manifest validation and canonical digest stability.
2. One growth event: append-only coordinate IDs and exact event digest.
3. Multiple growth events: contiguous widths, sequence numbers and hash chain.
4. Reject reordered/duplicated/missing coordinates, non-monotonic widths, invalid EWC policy, tampered event digest, broken parent digest, invalid capacity levels and unsupported schema.
5. Reject model-config width/levels mismatch before any model/optimizer/RNG mutation.
6. Native checkpoint round-trip carries the manifest as a dedicated payload field.
7. Durable store outer metadata carries the same manifest and digest; idempotency conflict occurs if the event history changes.
8. Candidate restore returns the validated manifest and leaves live model/optimizer/RNG untouched.
9. Legacy checkpoint compatibility: no manifest accepted only for a non-growth target; strict expected-manifest restore rejects its absence.
10. Failure injection between candidate growth and store commit proves active model/optimizer/config remain unchanged and store generation does not advance.
11. After a committed growth, uninterrupted next optimizer update must match candidate restore + next update exactly, including optimizer moments and RNG stream.
12. EWC-active growth is rejected before any candidate/live mutation.

## 6. Scope boundary

This contract covers metadata identity, history integrity, checkpoint compatibility, and recovery safety. It does not establish that dynamic capacity improves language-model quality, token efficiency, memory, throughput, or generalization. It does not authorize dynamic routing in the production Transformer forward path. The current Python sparse reference remains a correctness prototype; CPU measurements favor fixed-width compact dense execution. A fused sparse kernel and target-GPU evidence are separate gates.


## Manifest validator prototype status (2026-12-31)

Implemented the isolated pure-Python validator/builder in `adgi/experimental_capacity_manifest.py`:
- schema v1 with fixed representation and append-only integer coordinate IDs;
- canonical JSON serialization and SHA-256 event digests;
- contiguous sequence/width validation and parent-event hash chain;
- exact coordinate-range checks, fixed EWC-active rejection policy, and strictly increasing absolute capacity levels;
- builder APIs for an empty manifest and append-only growth events.

Added `tests/test_experimental_capacity_manifest.py` with eight focused cases covering empty manifest canonicalization, one and multiple growth events, coordinate tampering, digest/parent tampering, EWC policy/capacity-level rejection, width/schema mismatch, and EWC-active no-mutation rejection. The workflow now compiles and runs this suite on both push and pull-request path filters.

Cloud PR workflow [52952709493](https://github.com/hkm665/ADGI-1.0/actions/runs/52952709493) passed on commit `479720f5a9e6974951a0be795bee433936ae5a7a`: compile passed, all **56/56** focused tests passed (including the new 8-case manifest suite), and the CPU benchmark completed. The benchmark continues to show fixed-width compact dense outperforming grouped dynamic sparse across most sampled conditions; for 12.5% activity, fixed compact forward was ~0.0566ms versus grouped sparse ~0.1524ms with one mask, and greater mask diversity increased grouped latency. This is CPU microbenchmark evidence only.

This remains an isolated manifest utility: native checkpoint payload, store metadata, restore candidate, and production training are not yet wired to it.


## First-class native checkpoint/store integration prototype (CI pending)

The manifest is now wired as an optional first-class field, while preserving legacy checkpoint compatibility when no manifest is present:
- `save_native_checkpoint()` validates manifest schema and binds current width/capacity levels to `model.config`, then stores the manifest in a dedicated payload field.
- `load_native_checkpoint()` validates any saved manifest before model/optimizer mutation; an explicitly expected manifest must be present and canonically identical.
- `save_native_checkpoint_to_store()` writes the same manifest into durable outer metadata and stores its canonical SHA-256 digest, so idempotency includes growth history.
- `restore_native_checkpoint_candidate()` verifies outer metadata digest, requires payload/outer-manifest equality, and exposes the validated manifest on the isolated candidate.
- `NativeCheckpointStoreWriter` accepts and forwards the optional manifest.

The growth-event store round-trip test now asserts first-class payload/store persistence and candidate exposure. A second test constructs two valid but different growth histories with identical final width and capacity levels, then verifies that an explicitly requested alternate history is rejected without changing live model or RNG. An earlier test fixture had a capacity-level mismatch and was correctly rejected by CI; the fixture was corrected by using two valid histories with identical final config. PR workflow [52953384300](https://github.com/hkm665/ADGI-1.0/actions/runs/52953384300) passed on commit `5c726b655a715b637cc4f0ece72f27a16f9c4231`: compile passed, **57/57 focused tests passed**, and the CPU benchmark completed. The growth manifest is now verified end-to-end through native payload, durable metadata, digest, candidate restore, and strict alternate-history rejection.

Scope remains optional checkpoint metadata only. The dynamic router/basis is still not connected to NativeTransformer forward or formal training.


## Outer-manifest tamper rejection test (CI pending)

Added a durable-store corruption test that commits a valid native checkpoint payload, then advances the store head with the same payload but a deliberately corrupted outer `capacity_growth_manifest_sha256`. Candidate restore must reject the corrupted outer digest before activating or mutating the caller's live model/RNG. This complements the alternate-history mismatch test by directly testing the integrity binding between outer store metadata and the first-class payload manifest.

Cloud push run [52953683249](https://github.com/hkm665/ADGI-1.0/actions/runs/52953683249) on commit `39b3c6f14caefc0bb73bf9a649a2da2ff77d1a37` completed successfully: compile passed, **58/58 focused tests passed** across eight suites, and the CPU benchmark completed. The new outer-manifest tamper rejection case passed. At 12.5% activity and one mask pattern, fixed-width compact forward was ~0.0983ms versus grouped sparse ~0.2415ms; at four patterns grouped sparse was ~0.5203ms. The current Python dynamic sparse path therefore remains slower than fixed-width compact execution on this CPU benchmark.


## Post-growth resume equivalence and staged-commit failure isolation (CI pending)

Extended the durable growth round-trip test to execute one identical deterministic optimizer update on (a) the uninterrupted grown model/optimizer and (b) the restored candidate. It compares the full model state and AdamW state tensors exactly after the update.

Added a failure-injection test that deep-copies the live model/optimizer, grows only the candidate pair, and forces the durable `commit_checkpoint` call to fail. It asserts the live model, optimizer groups/moments, RNG, and store head remain unchanged. This validates the required caller-side staging discipline; it does not make the growth helper itself transactional with a store commit.

Cloud run [52954030935](https://github.com/hkm665/ADGI-1.0/actions/runs/52954030935) on `cc14676f5b7fc313fdc21a08e4b039fa98599f27` completed successfully: compile passed, **59/59 focused tests passed**, and the CPU benchmark completed. The new post-growth exact-resume and injected commit-failure isolation tests both passed.


## Strict manifest integer and capacity-level validation hardening (CI pending)

A follow-up source audit found two permissive Python equality cases in the manifest validator: `0.0 == 0` allowed a floating-point event sequence, and `True == 1` could allow a boolean coordinate ID to compare equal to integer 1. The validator now requires exact Python integer types for event sequence and every coordinate ID. It also requires the largest declared capacity level to equal `current_width`, preventing a manifest from claiming a width larger than its maximum selectable capacity level.

Two regression tests cover float sequence tampering with a recomputed valid event digest, boolean coordinate tampering with a recomputed digest, and a capacity-level maximum below current width. Latest PR run on `03d7db515c53140af47364b4361bd8d429b123f5` is in progress; focused suite expected **61 tests**. No pass is claimed for this hardening until cloud CI completes.


A follow-up review also found that the append helper silently sorted/deduplicated caller-supplied capacity levels. This could conceal invalid configuration rather than reject it. The append API now rejects unsorted, duplicate, boolean, or otherwise invalid supplied levels; only the internally added target width is appended. A regression test covers these cases. The corrected empty-manifest fixture was updated to include the initial maximum level. A previous run on `160b444382f604ded93bb6d5b25e98f52ef53dfa` failed only because one test fixture still used levels ending below its declared width; the validator's rejection was correct. Current head `cff3eaefec0fc9b623fe16371929b0d441d54bab` has **62 expected focused tests**; PR CI is queued/in progress. No pass claimed for the strict-validation batch yet.


## Checkpoint manifest safety and legacy compatibility gate passed

Exact-head GitHub Actions push run [52956557366](https://github.com/hkm665/ADGI-1.0/actions/runs/52956557366) and PR run [52956562443](https://github.com/hkm665/ADGI-1.0/actions/runs/52956562443) both completed successfully on commit `376f62c6498a164ed9e259ef7564434f02440fd9`. Compile passed and **66/66 focused tests passed across eight suites**. This includes:
- legacy checkpoint without a manifest remains loadable when no manifest is expected;
- an explicit expected manifest rejects a legacy checkpoint missing that manifest before mutating model, optimizer, or RNG;
- durable restore rejects an outer model-config/manifest type mismatch before live mutation;
- existing payload/outer metadata digest, alternate history, expanded-shape optimizer restore, post-growth exact-resume, and injected failed-commit isolation tests remain passing.

The CPU benchmark completed on CPU/float32 at width 128, FFN width 256, batch 2, sequence 32. Fixed-width compact forward medians were approximately **0.082/0.098/0.131 ms** at 12.5/25/50% active width. Grouped sparse medians ranged from **0.249 to 0.868 ms** at 12.5%, **0.283 to 2.747 ms** at 25%, and **0.327 to 3.447 ms** at 50% as mask diversity increased; dense masked execution was about 0.198–0.204 ms. Thus this Python grouped-sparse implementation remains slower than fixed-width compact and even dense masked execution in these measured cases. This is a CPU microbenchmark only, not GPU or end-to-end evidence.

A PyTorch warning noted NumPy was unavailable in the CI environment; it did not fail the tests or benchmark. The run does not establish model quality or justify production integration. Dynamic-capacity forward remains isolated, and no formal language-model training was started. PR #377 remains Draft and unmerged.
