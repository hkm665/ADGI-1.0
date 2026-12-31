# Dynamic-capacity parameter growth and optimizer-state migration contract

Date: 2026-12-31
Status: design contract only; implementation and training are not authorized by this document.

## 1. Why this gate is required

The durable checkpoint/store contract now passes for a router and shared basis that are registered before optimizer construction. That is not yet true expandable capacity. train_native_transformer() creates AdamW from model.parameters() when no optimizer is supplied. Replacing a parameter tensor or changing its shape after that point does not automatically update optimizer parameter groups or AdamW moments. The current native checkpoint loader also validates model tensor shapes and optimizer state before mutating live objects.

Therefore a growth event must be an explicit, versioned state transition. It must not silently replace a Parameter and leave AdamW holding the old object.

## 2. Scope boundary

The first growth experiment is limited to one shared FFN representation basis. It does not resize d_model, attention Q/K/V/O, RoPE, residual stream, RMSNorm, KV cache, embeddings, output head, LCSI, or MoE. Those remain fixed.

This separates two ideas:
- within-capacity allocation: router selects different active coordinate blocks from an already allocated maximum width;
- capacity growth: the maximum allocated shared-basis width itself increases by one or more blocks.

A mask change is not capacity growth. A wider tensor with no optimizer migration is not a valid growth implementation.

## 3. Growth invariants

For a growth from width R to R+g, with g a positive multiple of the configured block size:

1. Existing coordinate indices [0, R) retain their identity and exact parameter values.
2. New coordinates receive new stable coordinate IDs; IDs are never reused or renumbered.
3. The expanded gate/up matrices append g input columns; the down matrix appends g output rows. Old submatrices remain bit-identical.
4. Before any new coordinate is activated, the expanded model must produce exactly the same output as the pre-growth model within deterministic arithmetic tolerance. The preferred safe initialization is zero contribution from new coordinates at the growth boundary; later learning may move them away from zero.
5. Growth changes the versioned architecture manifest and invalidates old shape assumptions. A checkpoint with the old manifest cannot be loaded as if it were the new architecture.
6. Growth is all-or-nothing across all affected parameters, optimizer state, model config, router metadata, and checkpoint manifest.

## 4. Router semantics are a separate design decision

The current router pilot expresses levels as fractions of R (R/4, R/2, 3R/4) and enforces a batch mean of R/2. If R grows, these levels change even when the old coordinates are untouched. That changes allocation behavior and invalidates a simple function-preservation claim.

Before implementation, freeze one explicit policy:
- absolute capacity levels: existing active-coordinate counts remain stable and new levels are added only by a versioned policy; or
- fractional levels: all levels are recomputed from the new R and the behavioral change is treated as an explicit new experimental condition.

The initial growth pilot should prefer absolute levels and stable block IDs so old allocation semantics remain comparable. The budget and router output dimensionality must be specified in the new manifest; no implicit reinterpretation is allowed.

## 5. AdamW migration contract

For every expanded nn.Parameter:
- replace the old Parameter object in exactly one optimizer param-group slot;
- preserve that param group's hyperparameters and ordering;
- migrate scalar state such as AdamW step unchanged;
- for known moment tensors (exp_avg, exp_avg_sq, and max_exp_avg_sq when present), allocate a zero-initialized tensor with the new parameter shape and copy the old tensor into the exact old-coordinate slice;
- reject unknown non-scalar optimizer-state tensors or shape mismatches rather than guessing how to pad them;
- the first pilot rejects every growth request while EWC is active; EWC Fisher/anchor migration is deferred until a separate versioned contract exists;
- ensure no old Parameter remains in any optimizer group or state map;
- ensure each new trainable Parameter occurs exactly once across optimizer groups;
- preserve optimizer state for unaffected parameters bit-for-bit.

The migration utility must support the actual optimizer variants used by ADGI or explicitly reject unsupported variants. It must not silently assume AdamW-only semantics for arbitrary optimizers.

## 6. Atomicity and failure behavior

Construct expanded model parameters, migrated optimizer groups/state, router metadata, and the next architecture manifest as isolated candidates. Validate all shapes, stable IDs, optimizer membership, finite values, and state tensor layouts before mutating the live model.

On any failure:
- live model parameters and object identities remain unchanged;
- optimizer param groups and state remain unchanged;
- model config/manifest remain unchanged;
- RNG state remains unchanged;
- no checkpoint-store generation is committed.

On success, commit the model, optimizer, and manifest as one logical transition, then write a durable checkpoint. The checkpoint must contain both the growth event record and the resulting architecture manifest.

## 7. EWC, replay, and resume

EWC Fisher/anchor tensors are shape-bound. The first growth pilot must explicitly choose one of:
- migrate old-coordinate Fisher/anchor values and initialize new-coordinate importance to zero;
- keep EWC disabled for newly added coordinates while preserving old-coordinate constraints; or
- reject growth while EWC is active.

The first pilot now freezes the conservative third option: growth is rejected while EWC is active. This avoids silently dropping or reshaping Fisher/anchor constraints. The guard is explicit at the growth API boundary and must be covered by a no-mutation negative test. Enabling growth with EWC later requires a separate versioned migration contract and resume-equivalence tests. No silent truncation, broadcast, or reset is allowed.

Replay examples and tokenizer state are independent of FFN width, but checkpoint resume must verify that their fingerprints and data-source state still match. Growth must not reset training step, data cursor, RNG, replay state, or old optimizer moments.

## 8. Required validation matrix before a growth implementation is accepted

1. No-op equivalence: grow by one block with new coordinates inactive; compare old and expanded model outputs on fixed inputs.
2. Parameter identity: old slices are bit-identical and new coordinate IDs are unique/stable.
3. AdamW migration: after prior optimizer updates, compare preserved old moments/step and verify new moment slices are zero.
4. Next-step behavior: run one deterministic update after growth; verify new parameters receive finite gradients and update while old parameters continue updating.
5. Negative paths: reject wrong growth multiple, duplicate IDs, missing optimizer membership, duplicate optimizer membership, unsupported state layout, manifest mismatch, non-finite candidate tensors, and any growth request while EWC is active.
6. Atomic failure: inject failure at each pre-commit stage and prove live model/optimizer/config/RNG/store head unchanged.
7. Checkpoint round-trip: save after growth, restore into the expanded architecture, and compare model, optimizer, RNG, manifest, EWC policy, replay/data state.
8. Resume equivalence: compare uninterrupted training with a run that grows, checkpoints, restores, and continues from the same fixed batches.
9. No-growth control: compare against an otherwise identical model that does not grow; growth is not presumed beneficial.

## 9. Acceptance boundary

Passing these tests would establish a safe parameter/optimizer migration mechanism only. It would not establish that growing width improves held-out NLL, sample efficiency, generalization, or wall-clock efficiency. Those require a separately preregistered fixed-capacity comparison at matched token exposure, parameter/compute budget, initialization, data order, and seeds.

No production NativeTransformer path is changed by this contract. No formal language-model training is started.

## Isolated parameter-growth and AdamW migration gate passed

Exact-head GitHub Actions run [52950884057](https://github.com/hkm665/ADGI-1.0/actions/runs/52950884057) completed successfully on commit `be45f856a4b4531ee04704f800608e7f149bccab`:
- Python compile check passed.
- Focused correctness suites passed: 19 sparse FFN/RMSNorm + 7 router + 4 dynamic FFN + 4 pilot checkpoint/resume + 4 native registered-submodule checkpoint + 3 durable NativeCheckpointStore + 5 parameter-growth/optimizer-migration tests = **46/46**.
- The five growth tests verify preserved old-coordinate function within explicit floating-point tolerance, zero contribution from new output coordinates before activation, AdamW step/moment migration with zero-initialized new moment slices, successful post-growth optimizer update, nonzero finite learning signals and actual updates for new gate/up/down coordinates, and rejection/atomicity for unsupported state layouts, missing optimizer membership, invalid shapes, and aliased parameters.
- CPU microbenchmark completed. Across the measured 12.5%, 25%, and 50% active-width cases, fixed-width compact dense was faster than the current Python grouped-sparse path; per-position sparse was substantially slower. This remains a small CPU microbenchmark, not GPU or end-to-end evidence.

This pass establishes the isolated parameter/optimizer migration primitive's tested mechanics only. It does not yet validate a growth event through NativeCheckpointStore, growth-event manifest persistence, EWC migration, GPU kernels, full Transformer integration, held-out language-model quality, or efficiency gains. Production NativeTransformer forward and formal training remain unchanged. PR remains Draft/unmerged.


## EWC-active growth rejection gate passed

Exact-head GitHub Actions run [52951372729](https://github.com/hkm665/ADGI-1.0/actions/runs/52951372729) completed successfully on test commit `3f4a3a4b706c5e0d86f473e948fb9a87b06ba4b7`:
- Compile check passed.
- **47/47 focused tests passed**: 19 sparse FFN/RMSNorm + 7 router + 4 dynamic FFN + 4 pilot checkpoint/resume + 4 native registered-submodule checkpoint + 3 durable NativeCheckpointStore + 6 parameter-growth/optimizer-migration tests.
- New test `test_growth_is_rejected_while_ewc_is_active_without_mutation` passed. The growth API now explicitly rejects `ewc_active=True` before touching module parameters, optimizer groups, or optimizer state. This is a conservative pilot policy; no Fisher/anchor migration is implemented.
- CPU benchmark completed. For W=128, H=256, B=2, T=32, float32 CPU, fixed-width compact forward medians were about 0.0415ms at 12.5% active width, 0.0505ms at 25%, and 0.0694ms at 50%. Grouped dynamic sparse medians were about 0.1126ms, 0.1339ms, and 0.1646ms respectively with one unique mask; increasing mask diversity made grouped sparse slower still. This remains a small CPU microbenchmark, not GPU or end-to-end evidence.

This validates the EWC guard and isolated parameter/optimizer migration mechanics only. It does not validate growth-event persistence through NativeCheckpointStore, EWC migration, GPU kernels, Transformer integration, language-model quality, or efficiency gains. Production forward and formal training remain unchanged.
