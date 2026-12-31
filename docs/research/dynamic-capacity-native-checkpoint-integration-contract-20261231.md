# Dynamic-capacity pilot to native checkpoint integration contract

**Status:** design/audit only. No NativeTransformer or native checkpoint code is changed by the dynamic-capacity pilot.

## 1. Existing native checkpoint invariants

Static audit of adgi/native_training.py and adgi/native_checkpoint_store.py confirms:

1. Native save records a versioned native schema, model.config.to_dict(), strict model state, optional optimizer state, training state, trainability state, tokenizer metadata, continual-learning/EWC state, replay state, execution profile, runtime RNG state, and data-source state.
2. Native load first checks schema and model configuration/state structure. It requires strict state-dict compatibility; adding/removing router parameters or changing tensor shapes is not a transparent restore.
3. When an optimizer is supplied, native load deep-copies it and preflights load_state_dict before mutating the live model/optimizer. It then restores model state and optimizer state.
4. train_native_transformer() creates AdamW from model.parameters() when no optimizer is supplied. A router intended to train with the model must therefore be registered as a model submodule before optimizer construction, not kept in an untracked side object.
5. EWC/Fisher/anchor state is keyed by named parameters and tensor shapes. A router or expanded basis changes this contract and needs an explicit policy for old anchors and new parameters.
6. The durable checkpoint store wraps the native payload and records model configuration and a stable payload digest; a dynamic architecture manifest must be part of the native payload/config before store-level compatibility can be meaningful.

## 2. Required native integration shape

Before integrating the router, the architecture must expose a stable, versioned configuration section, including representation maximum width and basis layout; capacity levels and coordinate-selection semantics; routing rule/version and deterministic tie-break; gradient estimator and temperature schedule; router module architecture and initialization version; and mask semantics plus whether execution is dense or sparse.

The router and shared basis must be registered nn.Module children of the model so that named parameters, optimizer groups, model state, trainability snapshots, and strict checkpoint loading all see them.

Do not hide routing configuration only in arbitrary Python attributes: it must be serialized in a schema-validated model config or an explicitly versioned training-state manifest with load-time compatibility checks.

## 3. Optimizer identity and resume requirements

- Build the optimizer only after all router and basis parameters have been registered.
- Keep parameter-group ordering and hyperparameters deterministic across save and restore.
- Validate that every trainable router/basis parameter appears exactly once in the optimizer and that no stale parameter object remains after model reconstruction.
- If capacity growth adds parameters, do not rely on optimizer.load_state_dict() to infer how old state maps to changed parameter groups. Define a named-parameter migration table and explicit initialization for new optimizer moments, or reject resume.
- Test both same-shape round-trip and a deliberately incompatible router manifest. The latter must fail before live model/optimizer mutation.

## 4. EWC and continual-learning interaction

A dynamic router must not silently enter an existing EWC run without matching Fisher/anchor entries. Decide and test one policy before integration: router included in EWC from a documented consolidation point; router excluded by an explicit, checkpointed policy; or router receives a separate consolidation lifecycle.

For actual capacity growth, old parameter anchors must be shape-compatible and new coordinates need an explicit initial importance policy. Never pad Fisher/anchor tensors implicitly or silently drop old entries.

## 5. Required validation sequence

1. Mechanics checkpoint round-trip (already implemented in the isolated pilot helper).
2. Native model config round-trip with router registered as a submodule.
3. Native save/load with optimizer state and exact parameter-group mapping.
4. Native save/load with trainability state and runtime RNG.
5. EWC enabled/disabled compatibility, with router policy explicit.
6. Durable checkpoint-store commit/restore and digest validation.
7. Uninterrupted versus resumed multi-step training equivalence, including identical next-batch and RNG behavior.
8. Negative tests for wrong routing manifest, missing router keys, changed capacity levels, stale optimizer groups, and incompatible EWC anchors.

Only after these pass may a separate proposal consider a tiny language-model training pilot. No such training is authorized by this document.

## 6. Boundary

The standalone experimental_capacity_checkpoint.py file is a synthetic pilot checkpoint helper. It is not a native checkpoint adapter and does not migrate its file format into CHECKPOINT_SCHEMA. The native implementation remains unchanged. No GPU performance, language-model quality, or production-readiness claim follows from the static audit.

## 7. Registered-submodule native checkpoint contract pilot (2026-12-31)

Added `tests/test_native_dynamic_capacity_checkpoint_contract.py`. A small `NativeTransformer` fixture uses a frozen, versioned config subclass and registers the router and shared basis as actual child modules before AdamW construction. No production forward path or default model configuration was changed.

Cloud run `52949357953` on commit `a2fe7e9950973a5ff865d12ae7addd2056a182f8` completed successfully:
- compile check passed;
- 38/38 focused tests passed across sparse FFN/RMSNorm (19), router (7), dynamic FFN (4), isolated pilot checkpoint (4), and native registered-submodule checkpoint contract (4);
- preliminary CPU benchmark completed.

The native tests prove strict native checkpoint round-trip includes router/basis state, optimizer state and parameter-group references remain aligned, native RNG/trainability restore flags are present, configuration mismatch is rejected before model mutation, and the same fixed batches produce bit-exact model/AdamW state after uninterrupted versus save/restore/resume updates.

The CPU benchmark continues to show no robust case for claiming the current dynamic sparse implementation is generally faster: at 12.5% active width, fixed compact dense forward was about 0.040 ms, while grouped sparse ranged about 0.096 ms for one mask pattern and became substantially slower as pattern diversity rose. At 25% and 50%, fixed compact dense remained generally competitive or faster; per-position sparse was much slower. These are CPU microbenchmarks, not GPU or end-to-end Transformer performance evidence.

This completes only the native model checkpoint contract pilot. The next gate is a separate durable `NativeCheckpointStore` commit/restore test with the registered router/basis modules, including metadata/digest and candidate isolation. No production router integration, full model training, or quality claim is authorized by this result.


## 8. Durable NativeCheckpointStore contract pilot (2026-12-31)

Added `tests/test_native_dynamic_capacity_store_contract.py` and verified it in cloud run `52949616991` on commit `b40e3e511bf22efd8e607eeb4b0d8ed74466d883`.

Results: compile passed; all 41 focused tests passed across sparse FFN/RMSNorm (19), capacity router (7), dynamic FFN (4), pilot checkpoint/resume (4), native registered-submodule checkpoint (4), and durable NativeCheckpointStore (3). The CPU benchmark step also completed.

The three durable-store tests establish:
- A committed checkpoint preserves capacity schema/levels and state digest metadata; isolated candidate restore reconstructs router/basis tensors and optimizer state while leaving the live model and RNG unchanged.
- Reusing an idempotency key after changing router weights is rejected and does not advance the store generation.
- A different capacity manifest is rejected before live model or RNG mutation.

This closes the current checkpoint/store safety gate for registered router and shared-basis submodules. It does not establish a production dynamic-capacity forward path, dynamic architecture growth migration, GPU sparse-kernel speed, end-to-end training efficiency, or language-model quality. Production NativeTransformer forward remains unchanged; no formal training was started.


## Capacity-growth event durable-store round-trip (2026-12-31)

Added a test-only integration case in `tests/test_native_dynamic_capacity_store_contract.py` to execute the isolated parameter-growth primitive, migrate AdamW state, update the versioned model config, record a growth-event manifest in training state, commit through the actual `NativeCheckpointStore`, and restore an isolated candidate model/optimizer.

Cloud run [52951723490](https://github.com/hkm665/ADGI-1.0/actions/runs/52951723490) passed on commit `c6d7b4a6ac835519b11cc996f2d86b403631a011`:
- compile passed;
- all focused correctness suites passed: 19 sparse FFN/RMSNorm + 7 router + 4 dynamic FFN + 4 pilot checkpoint/resume + 4 native registered-submodule checkpoint + 4 durable store + 6 parameter-growth/optimizer migration = **48/48**;
- CPU benchmark completed.

The growth-event test confirms the expanded 32x40 shared-basis weight, migrated AdamW moments, growth-event training metadata, and expanded model config survive durable commit and candidate restore. The restore target is constructed with the expanded shape; this is not an automatic architecture factory or a production growth scheduler.

Benchmark evidence on CPU (W=128, H=256, B=2, T=32, float32): fixed-width compact forward medians were ~0.093ms at 12.5% active width, ~0.111ms at 25%, and ~0.150ms at 50%. Grouped sparse was ~0.234ms for 12.5% with one mask and ~0.234ms at 25% with one mask; increasing mask diversity made it much slower (up to multiple milliseconds). Per-position sparse was also substantially slower. CPU microbenchmark only; no GPU or end-to-end claim.

The first follow-up fixture correction changed the restore target to maximum absolute capacity 40 but left the source growth-event config at 32; CI correctly rejected that manifest mismatch before mutation. The second correction aligned both source and restore target to `(8, 16, 24, 40)`. Final cloud run [52952022265](https://github.com/hkm665/ADGI-1.0/actions/runs/52952022265) passed on commit `c4131f17341d590508365d79e234c7e4c008a11a`: compile passed, all **48/48** focused tests passed, and the CPU benchmark completed. The corrected growth-event store round-trip is therefore verified. Production NativeTransformer forward and formal training remain unchanged.


## Corrected growth-event fixture performance details

Final run `52952022265` measured CPU forward medians (W=128, H=256, B=2, T=32, float32): fixed-width compact dense ~0.041ms at 12.5% active width, ~0.050ms at 25%, and ~0.068ms at 50%. Grouped sparse with one mask was ~0.114ms, ~0.131ms, and ~0.166ms respectively. Increasing mask diversity increased grouped-sparse latency substantially (up to ~1.73ms at 50% and ~1.31ms at 25% in the sampled cases). Per-position sparse was also substantially slower. This reinforces the existing decision: do not integrate the current Python sparse reference as a performance optimization; a fused kernel and target-GPU evaluation are still required.
