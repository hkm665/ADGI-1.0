# Tiled AdamW state offload design (2026-12-31)

## Scope

This note defines the next isolated experiment after the tile-wise AdamW update prototype. It is not a production optimizer design and is not wired into the ADGI trainer.

## What the current prototype does and does not save

`adgi/tiled_adamw.py` applies elementwise AdamW arithmetic to flattened parameter slices. The denominator temporary is bounded by `tile_size`, but the parameter, gradient, first moment, and second moment remain full-sized tensors on their existing device. Therefore, it bounds one explicit update temporary; it does **not** reduce the persistent optimizer-state footprint.

For a parameter with (P) elements and state dtype width (b_s), the two Adam moments still occupy (2Pb_s) bytes. A tile of (T) elements bounds the explicit denominator temporary to at most (Tb_s) bytes, excluding framework/kernel internals.

## Distinguish three different strategies

1. **Tiled arithmetic (current):** moments stay on the parameter device; update arithmetic iterates over slices. This only bounds explicit temporary tensors.
2. **CPU state offload:** moments remain full-sized in host memory; only the current moment slices are copied to the accelerator, updated, and copied back. This can reduce accelerator-resident optimizer state, but does not reduce total host-plus-device state storage. It introduces transfer latency and host-memory bandwidth pressure.
3. **Disk-backed state shards:** moment shards are persisted to durable storage and loaded on demand. This may reduce host RAM only if shards are not all cached, but storage latency and checkpoint consistency become central constraints. It is a separate and more expensive experiment.

These strategies must not be conflated or described as generic “state sharding.”

## Correctness contract for an offloaded tiled state prototype

For each parameter tensor and optimizer step:

- Keep the same global step counter and hyperparameters for every tile.
- Load the exact prior (m) and (v) tile, in the same dtype as the reference optimizer state.
- Apply the same operation order and rounding points as the reference AdamW implementation.
- Apply decoupled weight decay exactly once to each parameter element.
- Persist updated (m) and (v) before marking the step/checkpoint as complete.
- Preserve parameter-group ordering and parameter identity mapping across save/load.
- Leave parameters with `grad is None` and their states untouched.
- Reject unsupported modes explicitly (sparse gradients, fused/foreach/capturable variants, AMSGrad, differentiable updates) rather than silently approximating them.

The required numerical contract is comparison against the exact selected PyTorch AdamW mode, not an assertion that every AdamW backend has identical rounding.

## Checkpoint and crash consistency

A valid checkpoint must contain parameter values, optimizer group metadata, per-parameter step values, and both moment shards. A manifest should identify each shard by parameter key, tensor shape, dtype, tile interval, byte length, and checksum.

A checkpoint should be published transactionally:
1. Write new shard files under a temporary checkpoint generation.
2. Flush and verify each shard and checksum.
3. Write the generation manifest.
4. Atomically publish the manifest/pointer only after all shards are durable.
5. On restore, reject missing, duplicate, overlapping, out-of-range, wrong-dtype, or checksum-invalid shards.

An interrupted write must leave the previous committed generation usable. A partially updated optimizer step must never be mistaken for a committed checkpoint.

## Minimum experiment sequence

1. **Reference contract:** record PyTorch version, optimizer backend, state dtypes, operation semantics, and supported options.
2. **CPU semantic prototype:** use a storage interface with in-memory CPU shards; compare parameters and both moments after every step against standard AdamW. Exercise uneven final tiles and multiple parameter tensors.
3. **Checkpoint round trip:** interrupt after several completed steps, save, reload into a fresh optimizer, then compare the resumed trajectory with an uninterrupted reference.
4. **Failure injection:** simulate missing/corrupt shard and interrupted manifest publication; restore must fail closed or fall back to the previous committed generation.
5. **Accelerator offload test:** only when a supported CUDA runner is available, measure peak allocated/reserved VRAM, host RAM, transfer bytes, step time, and end-to-end throughput. Compare against standard AdamW and current TiledAdamW at matched shapes and precision.

## Current evidence and limits

- The existing tile-wise optimizer tests compare FP32 and direct BF16 updates on CPU for the covered configurations.
- A state-dict resume parity test has been added to the equivalence workflow; its run is tracked at [52959997784](https://github.com/hkm665/ADGI-1.0/actions/runs/52959997784).
- No CUDA offload, disk-backed shard, transfer-throughput, or accelerator peak-memory result is established.
- The current state-dict format is PyTorch optimizer state, not a shard manifest or transactional disk format.

## Decision

Do not implement disk-backed state or integrate an offloaded optimizer yet. First validate the state-dict resume test and build a small CPU in-memory shard-store contract. Only proceed to CUDA offload when a real GPU runner is available. Keep this work isolated from the formal ADGI training path.


## First CPU shard-store prototype

Added `adgi/optimizer_state_shards.py` with `InMemoryCPUShardStore`. This is a storage primitive, not an optimizer and not a disk-backed store.

- Initializes first/second-moment-like tensors as fixed-size CPU shards.
- Reads and writes exact shard intervals; rejects non-boundary intervals.
- Preserves tensor shape and dtype metadata.
- Computes SHA-256 per shard and verifies it on read and restore.
- Exports/imports a versioned state dictionary.
- Restore rejects missing/extra shards, invalid intervals, wrong tensor metadata, and checksum mismatch.

Tests are in `tests/test_optimizer_state_shards.py`; the cloud equivalence workflow compiles and runs them. The initial run [52960422069](https://github.com/hkm665/ADGI-1.0/actions/runs/52960422069) failed because its checksum implementation depended on unavailable NumPy. The checksum was changed to hash tensor bytes directly, and the corrected store passed in [run 52960558519](https://github.com/hkm665/ADGI-1.0/actions/runs/52960558519).

Limitations:
- All shards remain resident in host RAM; this is not disk-backed paging.
- No optimizer update currently consumes this store.
- CPU-only tests do not establish GPU memory savings or transfer performance.
- The state dictionary is an in-memory Python structure; atomic disk checkpoint publication and crash recovery are not implemented.

**Decision:** keep this as an isolated storage-contract experiment. The next implementation step, only after its tests pass, is a CPU reference optimizer adapter that reads/writes moment tiles through this interface and compares each step against standard AdamW.


## CPU shard-backed AdamW adapter: preliminary evidence

Added `adgi/cpu_shard_adamw.py`, an experimental CPU-only AdamW adapter that stores first and second moments through `InMemoryCPUShardStore`. It currently supports FP32 CPU parameters, dense gradients, scalar per-parameter steps, and the basic AdamW update. It deliberately does not claim full `torch.optim.AdamW` option compatibility.

The first cloud run of the combined suite established:
- Per-step parameter and both-moment comparisons passed for tile sizes 1, 4, 7, and 64, including uneven final tiles and multiple parameters.
- Resume-after-three-steps trajectory comparison passed against an uninterrupted AdamW reference.
- The no-gradient test itself had an incorrect assertion: a parameter never seen by the optimizer has no `_steps` entry. The test was corrected to treat an absent entry as step zero; this does not require allocating moment state.
- The suite also exposed an unrelated BF16-moment characterization assertion that was subsequently changed to report quantization drift rather than require exact FP32 moment parity. The measured 100-step CPU sample had relative L2 drift about 0.00352 for `exp_avg` and 0.00989 for `exp_avg_sq`, with cosine similarities about 0.999994 and 0.999967 respectively. This is evidence of small but nonzero state quantization error, not equivalence.

The no-gradient assertion fix passed cloud validation in [run 52961035260](https://github.com/hkm665/ADGI-1.0/actions/runs/52961035260): the combined equivalence job completed successfully with 55 tests. The per-step parameter/moment parity, resume trajectory, no-gradient behavior, shard-store integrity, and existing output-loss equivalence tests all passed in that run.

Limitations remain: the adapter stores moments in host RAM, performs no GPU transfer, and has not been benchmarked for throughput or memory savings. It is a correctness prototype only and is not integrated into ADGI training.


## GPU-parameter / CPU-moment offload: interface contract before implementation

### Integration boundary discovered

The current native trainer explicitly requires `isinstance(optimizer, torch.optim.AdamW)` in `adgi/native_training.py::_validate_training_optimizer`. The CPU reference adapter is a plain `Optimizer`, not an AdamW subclass, and its parameters must be CPU FP32. Therefore it cannot be passed to the current native training entry point. Do not bypass this check or change the production trainer merely to make the experiment fit.

The trainer also checkpoints optimizer state through the generic `state_dict()` path and validates optimizer slots before restore. Any future offload optimizer must define a complete, deterministic checkpoint contract and pass native checkpoint preflight/restore tests before integration.

### Candidate dataflow

For each model parameter, keep the parameter and gradient on the accelerator and keep FP32 first/second moments in host memory. For each parameter tile:

1. Read the matching gradient tile from the accelerator into a reusable host staging buffer.
2. Update the FP32 moment tiles on the host using the same scalar step and AdamW hyperparameters as the reference.
3. Transfer only the updated moment tiles (or a derived update tile) to the accelerator.
4. Apply decoupled weight decay and the parameter update to the matching accelerator parameter tile.
5. Commit the host moment tile only after the tile update has completed successfully.

This is a candidate design, not implemented behavior. It requires explicit stream/event synchronization and staging-buffer lifetime rules. A failed or interrupted optimizer step must not produce a checkpoint that mixes old and new moment tiles. The first prototype should use synchronous copies and a single in-flight tile to establish correctness; asynchronous/pinned-memory overlap is a later optimization.

### Transfer and memory accounting

For FP32 moments, host storage is 8 bytes per parameter element, independent of tile size. If the implementation transfers one FP32 gradient tile to the host (4 bytes/element) and transfers both updated FP32 moment tiles back to the device (8 bytes/element), the lower-bound traffic is approximately 12 bytes per parameter element per optimizer step, excluding metadata, staging copies, parameter traffic, and retries. This is a model of the proposed dataflow, not a measured result.

Tile size bounds staging and transient update buffers, but does not reduce the total host-resident moment size. The experiment must separately report:
- peak allocated and reserved accelerator memory;
- host resident memory and pinned staging memory;
- bytes transferred in each direction per step;
- optimizer-step latency and end-to-end tokens/second;
- warm-up and steady-state measurements;
- numerical differences in parameters and both moments after every step.

Compare at matched model shape, dtype, batch/sequence, optimizer options, and training steps against stock AdamW with device-resident FP32 moments. Include at least one uneven final tile and multiple parameter shapes. Do not compare only total training time from runs with different data or schedules.

### Runner availability gate

The existing focused equivalence workflow uses `ubuntu-latest` and explicitly installs CPU-only PyTorch. It has validated CPU semantics but cannot execute CUDA tests. The repository workflow configuration inspected for this milestone does not establish the presence of a self-hosted CUDA runner. The GitHub Actions runner-list endpoint was not available through the connected repository interface, so runner absence is not asserted as an account-wide fact; no GPU runner has been verified.

Before writing a CUDA-specific implementation or claiming accelerator results, identify an actual CUDA runner and record its GPU model, driver, CUDA/PyTorch versions, and available memory. Until then, keep the work at the contract and CPU reference level.

### Current decision

Do not modify `native_training.py`, do not relax its AdamW type guard, and do not integrate the CPU adapter. The CPU reference prototype has passed 55 tests in [run 52961035260](https://github.com/hkm665/ADGI-1.0/actions/runs/52961035260). The next admissible milestone is a separately gated CUDA environment and a minimal device/host transfer correctness prototype; performance claims remain blocked until real accelerator measurements exist.


## Mid-step exception safety review

A review of the CPU reference adapter found that its original update loop incremented the live step counter and wrote each tile as it went. An exception during a later tile could therefore leave a partially advanced optimizer state.

The adapter now has a three-phase update path:
1. Validate all active parameters, gradients, and mutable group hyperparameters before computation.
2. Compute candidate parameter tensors and moment tiles without mutating live parameters, live steps, or the live shard store.
3. Commit the staged moment tiles, parameters, and step metadata only after the computation phase completes.

The implementation change passed compile and the existing focused equivalence suite in [run 52961934261](https://github.com/hkm665/ADGI-1.0/actions/runs/52961934261). A dedicated injected mid-computation read failure test passed in [run 52961963189](https://github.com/hkm665/ADGI-1.0/actions/runs/52961963189); the complete focused workflow ran 61 tests successfully, including the new failure-injection case.

This is scoped exception safety for failures during validation and candidate computation. It is not a claim of crash consistency or a fully transactional persistent checkpoint. The commit phase still uses in-memory writes and parameter copies, and the adapter is a CPU-only correctness reference, not a production optimizer.


## Staging-memory cost and runner audit (2026-12-31)

The staged CPU reference implementation is safer against failures during candidate computation, but it deliberately retains all candidate moment tiles and a candidate parameter copy until commit. For a parameter set with P FP32 elements, this adds approximately:
- 8P bytes for staged FP32 first/second moments;
- 4P bytes for candidate parameter copies.

The live CPU moment store already occupies approximately 8P bytes. Thus, during staging, the adapter can temporarily require about 20P bytes for live moments + staged moments + candidate parameters, excluding live parameters, gradients, Python objects, and allocator overhead. This is an explicit correctness-versus-host-memory tradeoff, not a bounded-by-tile transient-memory design. It must not be presented as the eventual GPU-parameter/CPU-moment offload implementation.

Before any CUDA implementation, this staging strategy must be redesigned around bounded tile buffers and a clearly stated failure/commit contract. Do not simply transplant this CPU reference step into the GPU training path.

Runner audit: the current branch's focused test workflow and the inspected output-memory/streaming benchmark workflows use `ubuntu-latest` and explicitly install CPU-only PyTorch. No CUDA-enabled runner or CUDA test job is configured in the inspected workflow set. This confirms the absence of a configured GPU path in these inspected workflows; it does not establish that no separately managed self-hosted runner exists outside the repository configuration. GPU memory, transfer throughput, and CUDA optimizer parity remain unmeasured.


## Required redesign before scaling beyond the CPU reference

The next implementation must choose and test an explicit failure contract rather than inheriting the current all-tile staging behavior.

Candidate approaches:
- **Bounded tile staging (O(tile) transient memory):** validate all metadata and tensor shapes first, then process one tile at a time. This minimizes extra memory but cannot promise whole-step rollback if an unexpected error occurs after earlier tiles have committed.
- **Two-pass deterministic update (O(tile) transient memory, extra compute/reads):** first pass reads and computes every candidate tile without writes; second pass recomputes and commits. This catches deterministic validation/arithmetic/read failures before mutation, but it still depends on the store/gradient not changing between passes and does not provide crash consistency.
- **Full transactional staging (O(P) transient memory):** retain all candidate moments/parameters until commit, as the current CPU reference does. This gives a stronger in-process computation-failure guarantee but is unsuitable as the default for large-scale host-memory offload.
- **Journal/checkpoint rollback:** persist enough pre-step state to recover after interrupted commits. This has storage, I/O, and recovery complexity and requires a separately specified durability model.

Decision: keep the current implementation as a CPU correctness reference only. Do not optimize it prematurely or use its memory profile to estimate a scalable offload path. Before CUDA work, define the required failure boundary (ordinary Python exception, device error, process termination, or machine loss), select the matching strategy, and benchmark its additional host/device traffic and memory. A bounded tile strategy with explicit non-transactional failure semantics may be preferable to silently doubling host moment storage; checkpoint-level recovery can be evaluated as a separate layer.


## Checkpoint shard-schema hardening (2026-12-31)

A further restore-path review found that the store rebuilt entries by calling `entry.get(...)` before verifying that each entry and shard record was a mapping. A malformed checkpoint could therefore fail with an incidental `AttributeError` rather than a controlled validation error. The restore path now validates:
- non-empty string shard keys and mapping-shaped entry/shard records;
- exact supported dtype names;
- positive integer dimensions (rejecting booleans);
- the declared element count against the shape product;
- exact shard count and contiguous expected intervals;
- CPU tensor device, dtype, rank, and element count;
- string checksum metadata and checksum equality.

Restore still builds a separate candidate store and swaps it into the live store only after the full payload passes validation. Added malformed-record, malformed-shape, bad-element-count, bad-dtype, and non-mutation tests. A dedicated CPU-only workflow now runs both shard-store and CPUShardAdamW suites on pushes affecting these files. The dedicated workflow [52962971673](https://github.com/hkm665/ADGI-1.0/actions/runs/52962971673) passed: all 7 shard-store tests and all 6 CPUShardAdamW tests succeeded, including malformed-record non-mutation, parameter/moment parity, resume, and injected mid-computation failure. The run compiled the changed modules and tests before executing both suites. This validates the covered CPU restore contract only; it does not establish disk durability, GPU transfer correctness, or full-step transactional commit under arbitrary failures.


## Bounded-memory two-pass CPU reference (2026-12-31)

Replaced the all-parameter staging implementation in `CPUShardAdamW.step()` with a two-pass algorithm:

1. Validate all active parameter groups, parameters, and gradients; construct scalar per-parameter update plans.
2. **Preflight pass:** read every existing moment tile and perform the update arithmetic into temporary tile-local tensors, discarding the candidates. This catches deterministic read/checksum/arithmetic failures before any live state is modified.
3. **Commit pass:** recompute one tile, write its two moment shards, and copy the candidate parameter tile. Only O(tile_size) moment/parameter temporaries are retained; the previous O(P) list of all moment tiles and full candidate parameter copies is removed.

For FP32, the explicit candidate working set is now bounded by a small constant multiple of tile size (moment pair plus parameter candidate and arithmetic temporaries), rather than approximately 12P bytes of retained candidates. The live CPU moment store remains 8P bytes; tile size does not change that persistent host-RAM requirement.

**Failure contract is intentionally narrower:** failures during the complete preflight pass leave live parameters, moments, and step metadata unchanged. An unexpected failure during the second/commit pass can still leave a partially committed step. This is not whole-step transactional atomicity or crash consistency. The training/checkpoint owner must only publish checkpoints at completed-step boundaries; a future durable generation/rollback protocol is separate work.

The existing injected mid-computation read failure test fails during preflight and continues to assert non-mutation. The dedicated workflow subsequently completed successfully; see the validation result below. The validated scope remains CPU-only and covers preflight failures, not arbitrary commit-pass interruption.


### Two-pass bounded-memory CPU validation result

The two-pass CPU reference implementation completed its dedicated cloud workflow successfully in [run 52963234742](https://github.com/hkm665/ADGI-1.0/actions/runs/52963234742). The workflow compiled the changed optimizer/store modules and tests, then passed all 7 shard-store tests and all 6 CPUShardAdamW tests (13/13 total). The optimizer suite covered per-step parameter and both-moment parity against `torch.optim.AdamW` across uneven tile sizes, resume trajectory parity, no-gradient behavior, malformed-checkpoint non-mutation, and an injected read failure during preflight. The injected failure confirms that this tested preflight failure leaves parameters, moment shards, and step metadata unchanged.

This result does **not** test arbitrary failures during the second/commit pass, process termination, durable checkpoint recovery, CUDA transfers, or GPU memory/throughput. The workflow installs `torch==2.6.0+cpu`; all results are CPU-only. The two-pass implementation remains an experimental reference and is not integrated into the native trainer.


## Existing native checkpoint boundary and recovery implication

A source review of `adgi/native_training.py` confirms that `save_native_checkpoint()` already writes a complete payload containing model state, optimizer state, training metadata, runtime RNG state, and data-source state to a temporary file in the destination directory, then publishes it with `os.replace()`. This gives atomic path replacement for a completed checkpoint on the same filesystem; the inspected implementation does not call `fsync()` on the file or parent directory, so it should not be described as guaranteed power-loss durability.

This suggests a practical recovery boundary for a future bounded-memory optimizer: on any exception during the optimizer commit pass, treat the in-memory training process as tainted, discard its model/optimizer/data-source objects, and reconstruct them from the last successfully published checkpoint. The amount of lost work is the number of optimizer steps since that checkpoint. A checkpoint written only every N steps cannot roll back just the current step; it rolls back to the previous checkpoint boundary. This strategy avoids retaining an O(P) duplicate of all moments in RAM, but recovery is process-level restart/restore, not in-place rollback.

Two integration blockers remain explicit: (1) `_validate_training_optimizer()` requires `torch.optim.AdamW`, so `CPUShardAdamW` is not accepted by the native trainer; do not weaken that guard as part of this experiment; (2) the current shard store is in-memory and its state_dict clones shard tensors, so it is not yet a disk-backed/offloaded checkpoint representation. A future integration needs a versioned external shard manifest, durable shard publication, integrity validation, and a checkpoint pointer/generation that is switched only after all shard data is safely published. The existing atomic monolithic checkpoint path is useful precedent, not proof that this protocol already exists.


## Proposed durable shard-generation protocol (design only; not implemented)

The next storage layer should be separate from `InMemoryCPUShardStore`. The in-memory store remains the small CPU correctness reference. The disk-backed protocol should publish immutable generations and use a small manifest as the sole commit point.

### On-disk layout

```text
optimizer_state/
  generations/
    gen-00000041/
      manifest.json
      shard-<stable-key>-m-000000.bin
      shard-<stable-key>-v-000000.bin
    gen-00000042.tmp/
      ...
  CURRENT
```

- Generation IDs are monotonically increasing integers; never overwrite a published generation.
- Stable parameter keys must be derived from the model/optimizer parameter manifest, not Python object IDs or iteration order alone.
- Each generation manifest records schema/version, generation ID, parent generation, optimizer algorithm and hyperparameters, parameter-manifest digest, tensor shape/dtype/numel, tile boundaries, per-shard byte length and SHA-256, and completed optimizer step.
- `CURRENT` contains only the selected complete generation ID plus the manifest digest. It is not a directory scan heuristic.

### Publication protocol

1. Read and validate the current generation; leave it untouched.
2. Create a unique temporary generation directory on the same filesystem as the final generation directory.
3. Write each immutable shard file; flush and `fsync` each file after its contents are complete.
4. Write the generation manifest last; flush and `fsync` it.
5. `fsync` the temporary generation directory, then rename it to its immutable final generation name.
6. `fsync` the parent `generations/` directory so the rename is persisted.
7. Write a temporary `CURRENT` file containing the new generation ID and manifest digest; flush and `fsync` it.
8. Atomically replace `CURRENT` with the temporary pointer file, then `fsync` the containing `optimizer_state/` directory.
9. Only after step 8 reports success may the caller report the generation as committed.

This protocol assumes local filesystem semantics that support same-filesystem atomic rename and meaningful file/directory `fsync`. Network filesystems and object stores require a different conditional-write/consistency contract; do not assume POSIX guarantees transfer to them.

### Recovery rules

- If a crash occurs before the `CURRENT` replacement, the previous generation remains authoritative. Temporary or newly renamed but unreferenced generations are orphans and may be garbage-collected later.
- If `CURRENT` points to a generation whose manifest or any shard fails validation, fail closed. Do not silently fall back to an older generation unless an explicit operator recovery mode is invoked and records the rollback.
- A valid `CURRENT` must match the generation ID and manifest digest; every shard must match declared length, dtype/shape metadata, and checksum before it is admitted.
- Retain at least the current and its parent generation until a later generation is fully committed and verified. Garbage collection must never delete a generation referenced by `CURRENT` or needed by an in-progress reader.
- A partially written generation is never loadable, even if its directory exists.

### Required tests before implementation can be called safe

1. Round-trip generation write/read with multiple parameters, uneven final tiles, and both Adam moments.
2. Corrupt/truncate a shard; load rejects it without mutating any live optimizer state.
3. Corrupt manifest fields, duplicate/missing tile ranges, wrong digest, wrong parent, wrong step, and unknown schema; all fail closed.
4. Inject failure after each publication stage (shard write, manifest write, generation rename, CURRENT temp write, CURRENT replace); after restart, either the old generation is selected or the new fully validated generation is selected—never a partial generation.
5. Simulate orphan temporary and renamed-but-unreferenced generations; recovery selects only `CURRENT`.
6. Verify stale writers cannot overwrite a newer generation: publication must compare the expected parent/current generation immediately before pointer replacement or use an exclusive lock/conditional update.
7. Verify two concurrent writers cannot both publish from the same parent without an explicit conflict.
8. Verify process restart reconstructs optimizer state and next-step trajectory matches uninterrupted reference within defined numeric tolerances.
9. Run filesystem-specific crash/power-loss tests on the actual deployment filesystem; mocked exceptions alone do not establish durability.

### Deliberate non-goals for the first disk-backed prototype

- No asynchronous GPU transfer, pinned-memory staging, or overlap.
- No direct integration into the native trainer and no weakening of its AdamW type guard.
- No claim of machine-loss durability on untested filesystems.
- No automatic fallback to older checkpoints after checksum failure.
- No deletion/compaction of old generations until publication and recovery tests pass.

The next implementation slice should be a standalone CPU-only generation store with these contracts, then fault-injection tests. Only after that should it be adapted to hold optimizer moment shards. This avoids conflating storage correctness, optimizer arithmetic, and CUDA transport in one change.


## First disk-backed generation-store prototype (2026-12-31)

Added `adgi/disk_generation_store.py` and `tests/test_disk_generation_store.py`. This is a standalone CPU-only storage primitive; it is deliberately not integrated with `CPUShardAdamW` or the native trainer.

Implemented contract:
- Accepts named dense CPU FP16/BF16/FP32/FP64 tensors and writes immutable tensor tiles into a unique generation directory.
- Writes and fsyncs each shard, writes/fsyncs the manifest, fsyncs the temporary generation directory, renames it into place, and fsyncs the generations parent.
- Publishes the generation only by atomically replacing `CURRENT` after writing/fsyncing the pointer temp file, then fsyncs the store root.
- Uses an exclusive POSIX `flock` around parent comparison and publication; stale expected-parent writers fail with a conflict.
- Loader follows only `CURRENT`, validates manifest digest, metadata, safe filenames, contiguous tile coverage, byte lengths, SHA-256, and decoded tensor dtype/shape before returning tensors.
- Orphaned generation directories are not selected by readers and their identifiers are not reused by later writers.

Tests cover uneven tile round-trip, parent progression, stale writer rejection, corrupt shard fail-closed behavior, orphan generation handling, and invalid input rejection.

**Validation status:** code and tests are committed, but no cloud workflow result is available yet for these new files. The CPU workflow was updated to compile and run this test module; the commit-triggered workflow lookup did not return a run. Do not report the prototype as tested until a run is observed and passes.

**Scope and limits:** this prototype assumes a local POSIX filesystem with working `flock`, same-filesystem atomic rename, and file/directory fsync semantics. It is not validated for NFS, object stores, Windows, sudden power loss, or concurrent multi-host writers. It stores arbitrary named CPU tensors, not yet optimizer moments bound to a stable model parameter manifest. It also does not implement garbage collection or reader leases. Those remain separate work before production use.


## Disk generation store fault-injection validation (2026-12-31)

The first CI run for the initial store implementation failed: generation-directory matching used an incorrectly escaped digit expression, so a second publication selected generation 0 again and collided with the immutable directory. The expression was corrected, and orphan generation identifiers are now scanned without reusing an already-created generation directory.

The corrected implementation added a stage hook for deterministic fault injection and tests for failures after shard writes, manifest write, generation rename, CURRENT temp write, and CURRENT replacement. The expected contract is explicit: failures before CURRENT replacement leave the prior generation authoritative; a failure after CURRENT replacement means the new generation is already visible/committed to readers, although directory fsync may not yet have completed. This is not a power-loss durability test.

GitHub Actions run `52964015890` completed successfully on commit `6cb8c49289484f9ce4febee8f526fa2fda011025`: 8 disk-generation tests passed, along with the existing 7 shard-store tests and 6 CPUShardAdamW tests. This run included scalar-tensor round-trip and empty-tensor rejection. A subsequent manifest/shard-layout validation hardening commit (`29351f67838f1f07729c696a7e0534ab60357692`) has its own CI run pending; do not treat that latest hardening as validated until that run completes.

The store remains experimental and standalone. No trainer integration, CUDA transfer test, multi-host concurrency test, filesystem crash test, or power-loss test has been performed.


### Latest validation update

The manifest/shard-layout hardening commit `29351f67838f1f07729c696a7e0534ab60357692` also passed GitHub Actions run `52964061952` (success). The disk-generation suite remained 8/8, including scalar round-trip, empty tensor rejection, invalid CURRENT digest, pre-publication failure preservation, and post-CURRENT-replacement commit visibility. Existing CPU shard store and CPUShardAdamW suites also passed in the same workflow. This validates the tested code on the pinned CPU PyTorch / Ubuntu GitHub-hosted runner only; it does not expand the filesystem or power-loss guarantees above.


## Avoiding full-tensor copies in disk publication (2026-12-31)

The disk generation writer previously cloned every complete input tensor into a normalized staging map before writing its tiles. That doubled the resident memory for the input state during publication and defeated the intended bounded-staging behavior. The writer now requires contiguous CPU tensors and stores only detached views in its staging map; serialization still clones only the individual tile. Callers must not mutate source tensors until publication returns. Non-contiguous tensors are rejected rather than silently materialized as full-size copies. `expected_parent` now rejects booleans and invalid negative/non-integer values, and the fault-injection hook must be callable.

Tests were extended for invalid parent values and non-contiguous tensor rejection. CI runs for commits `23b03a16` and `845b6438` were triggered, and a corrected non-contiguous test (using a genuinely strided multi-element view) was committed as `52323204`; its CI run `52964455686` is queued at the time of this note. The latest change is therefore not yet validated by a completed workflow.

This removes the writer's avoidable full-size clone, but it does not yet provide a direct `InMemoryCPUShardStore`-to-disk streaming API: adapting optimizer state currently still requires an explicit tile-level interface. The next implementation slice should add that interface and restore tiles directly into a candidate in-memory store, with trajectory-parity and failed-restore non-mutation tests. Do not integrate into native training yet.


## Follow-up disposition: BF16 residual-feedback screen closed

The five-seed per-step and cumulative diagnostics are recorded in `chunked-output-loss-prototype-20261231.md` (cloud run `52964298257`, 66 tests passed). In brief:
- Plain BF16 moments: mean per-step update-norm relative error 5.99946%, maximum 12.6345%; mean per-step cosine 0.99977404.
- First-moment residual feedback is effectively indistinguishable from plain BF16 on these aggregate metrics.
- Second-moment residual feedback reduces mean per-step norm error to 4.17611% and maximum to 9.86018%, but lowers mean per-step cosine to 0.99925244 and minimum to 0.99727285.
- Cumulative displacement diagnostics show the same magnitude/direction trade-off. These synthetic CPU measurements do not establish which variant trains a Transformer better.

Close this ablation without further tuning the residual recurrence. Keep FP32 moments as the reference/default and leave BF16/residual modes opt-in and isolated. Do not integrate them into the native trainer.

## Runner audit and next gate

The relevant repository Actions workflows inspected for this experiment use `ubuntu-latest` and install CPU-only PyTorch 2.6.0. No CUDA-capable runner has been established by this workflow configuration. Therefore, the GPU-parameter/CPU-moment offload candidate remains **design-only**: do not claim GPU-memory savings, transfer performance, or throughput, and do not create a CPU simulation that could be mistaken for CUDA evidence.

Before implementing the accelerator adapter, establish an actual CUDA runner and verify device availability in the job (PyTorch CUDA availability, device name, and driver/runtime). Then implement the smallest isolated prototype with one in-flight tile and compare each step against the selected stock CUDA AdamW backend. Measure peak allocated/reserved VRAM, host RAM/pinned memory, H2D/D2H bytes, synchronization cost, optimizer-step latency, and end-to-end tokens/sec. Keep native trainer integration out of scope until numerical parity, checkpoint/resume, failure behavior, and workload-level benefit are demonstrated.


## Streaming restore and combined CPU safety validation (2026-12-31)

Added focused `InMemoryCPUShardStore.from_tiles()` coverage for a multi-tensor stream with mixed FP32/BF16 payloads, uneven final tiles, incomplete coverage, checksum corruption, and out-of-order records. This supplements the existing adapter-level streamed checkpoint/resume parity test and malformed-metadata non-mutation test. The tests validate candidate-store construction and stream rejection; they do not make the live optimizer's multi-tile update commit transactional.

The latest branch commit `ba700a20406ed26fd777727d310e300d9a6f7926` passed the dedicated CPU optimizer safety workflow [52964722760](https://github.com/hkm665/ADGI-1.0/actions/runs/52964722760): compile, shard-store schema/restore tests, CPUShardAdamW parity/resume/failure tests, and disk-generation publication/recovery tests all completed successfully. The independent chunked-output-loss equivalence workflow [52964722771](https://github.com/hkm665/ADGI-1.0/actions/runs/52964722771) also passed compile and exact loss/gradient equivalence tests.

**What this establishes:** the current CPU-only code and covered tests pass on the GitHub-hosted Ubuntu runner with pinned CPU PyTorch. The streamed restore candidate rejects the tested incomplete/corrupt streams, and the optimizer adapter's tested checkpoint/resume path preserves trajectory parity.

**What it does not establish:** whole-step rollback after an unexpected exception during the optimizer's second/commit pass; process-kill or power-loss durability; performance or memory benefit on CUDA; or native trainer compatibility. If a commit-pass exception occurs, the documented safe recovery remains to discard the in-memory training process and restore the last fully published checkpoint. Do not checkpoint or continue training from a potentially partially advanced optimizer instance.

The next implementation gate is therefore not more CPU arithmetic tuning. It is to connect the optimizer's tile iterator to the immutable disk-generation protocol without materializing complete moment tensors, then restore through a validated candidate stream. Keep the trainer integration guard intact and retain the explicit CUDA-runner gate for any GPU-parameter/CPU-moment experiment.


## CPUShardAdamW tile-stream checkpoint API and trajectory parity (2026-12-31)

Added bounded tile-stream primitives to `InMemoryCPUShardStore`: `iter_tiles()` yields one validated tile copy at a time in stable key/offset order; `from_tiles()` builds an isolated candidate store, enforcing sorted unique keys, shape/dtype/numel consistency, contiguous configured tile intervals, CPU payload type, and checksum before returning it. The existing live store is never modified by candidate construction.

Added `CPUShardAdamW.shard_checkpoint_metadata()`, `iter_shard_checkpoint_tiles()`, and `restore_shard_checkpoint_tiles()`. Metadata captures stable parameter-order keys (`parameter_<index>`), parameter shapes/dtypes, per-parameter step counts, tile size, and optimizer group hyperparameters. Restore requires the destination optimizer's parameter manifest and hyperparameter/group layout to match; it validates all streamed moment tiles and expected active moment keys in a candidate store before swapping optimizer state. Model parameter values remain the responsibility of the model checkpoint; this API restores optimizer state only.

Validation: GitHub Actions run `52964807332` passed on commit `89c705c8a0c4d691716653398a33d4dbd0966edc`. The CPU shard store suite ran 11 tests, CPUShardAdamW suite ran 8 tests, and disk generation suite ran 8 tests (27 total); compile step also passed. The new trajectory test trained a reference AdamW and CPUShardAdamW for three steps, exported/restored only bounded moment tiles into a fresh optimizer instance, then compared the remaining four-step parameter trajectory; it passed at the configured tolerances. A malformed parameter manifest restore was also verified not to mutate live optimizer state.

Important remaining gap: the tile-stream API currently bridges the in-memory store and optimizer, but it is not yet wired directly into `DiskTensorGenerationStore`. The disk store still exposes full-tensor `load_current()`/`publish()` APIs. The next slice is a disk-to/from-shard-store streaming adapter that writes and validates one tile at a time, then repeats the uninterrupted-vs-disk-resumed trajectory parity test. No formal trainer integration or CUDA offload has occurred.


## Disk generation tile-stream integration and cloud validation (2026-12-31)

Connected the optimizer shard stream to the immutable disk-generation protocol. `DiskTensorGenerationStore.publish_tiles()` consumes ordered CPU tile records, writes and fsyncs one tile at a time, validates complete tensor coverage, then publishes the manifest and `CURRENT` pointer using the existing generation commit protocol. The API accepts explicit tensor metadata and generation metadata; it does not concatenate complete moment tensors. `iter_current_tiles()` verifies the committed manifest and each shard's byte length, SHA-256, decoded dtype, shape, and tile interval before yielding one CPU tile at a time.

`CPUShardAdamW.publish_shard_checkpoint()` now publishes its moment tiles directly to the disk generation store, including parameter identity, optimizer-group, tile-size, and per-parameter step metadata. `restore_shard_checkpoint()` reads the generation metadata and feeds the tile iterator into the candidate-store restore path; live optimizer state is swapped only after the complete stream and expected moment-key set validate. This remains an explicit experimental adapter API, not a native-training integration.

Added tests for mixed FP32/BF16 multi-tensor disk round-trip, uneven final tiles, malformed tile-stream publication preserving the previous `CURRENT`, late-shard corruption rejection during restore, and disk-checkpoint resume trajectory parity/non-mutation on corrupt restore.

**Cloud validation:** CPU safety workflow [52965724548](https://github.com/hkm665/ADGI-1.0/actions/runs/52965724548) passed on the branch after these changes. Compile, shard-store tests, CPUShardAdamW parity/resume/failure tests, and disk-generation publication/recovery tests all succeeded. The independent exact loss/gradient equivalence workflow [52965724543](https://github.com/hkm665/ADGI-1.0/actions/runs/52965724543) also passed.

**Scope limits:** this confirms CPU correctness for the exercised test cases, not CUDA offload, peak-memory reduction on GPU, throughput, process-kill/power-loss durability, or whole-step rollback for a failure during the optimizer's commit pass. `load_current()` remains a full-materialization convenience API; the bounded restore path is `iter_current_tiles()`. Do not bypass the native-training optimizer guard. Next gate: add resource-accounting/large synthetic-state tests proving bounded tile payload residency and measure actual disk I/O cost before considering any CUDA runner experiment.


## Direct disk-backed CPUShardAdamW tile checkpoint loop (2026-12-31)

Connected `CPUShardAdamW` to `DiskTensorGenerationStore` without assembling complete moment tensors. The optimizer publishes its stable moment-key/shape/dtype metadata plus its optimizer-specific parameter manifest, per-parameter steps, and group hyperparameters as generation metadata; moment payloads are passed as the existing bounded tile iterator. The disk store writes each tile to an immutable shard file and publishes only through the generation `CURRENT` pointer. Restore reads and validates the current manifest and yields one verified tile at a time into `InMemoryCPUShardStore.from_tiles()`. The optimizer swaps to the candidate store only after the complete stream, parameter manifest, optimizer groups, and moment-key set validate. Model parameter values are still restored separately by the model checkpoint; this API persists optimizer moments and optimizer metadata.

A source-tile SHA-256 check is performed before writing each disk shard, so an already-corrupt in-memory tile stream is rejected before publication. Disk restore checks file length and SHA-256 before decoding each tile; a late corrupt tile raises while the candidate store is discarded, leaving the target optimizer's live state unchanged.

Validation: GitHub Actions CPU optimizer workflow [52965724548](https://github.com/hkm665/ADGI-1.0/actions/runs/52965724548) passed on commit `c6de6cacaec4a8dc588ee721f52552bf2f7fff24`: compile succeeded; CPU shard store 11/11, CPUShardAdamW 10/10, disk generation store 11/11 (32 tests total). The new disk-resume trajectory test ran three steps, published the moment tiles, reconstructed a fresh optimizer around separately restored model parameters, then continued four steps and matched uninterrupted stock AdamW within the test tolerance. A second test corrupted a published moment shard and verified that restore failed without changing the target optimizer's parameters or metadata. The independent output-loss equivalence workflow [52965724543](https://github.com/hkm665/ADGI-1.0/actions/runs/52965724543) also passed.

This closes the CPU-only disk checkpoint loop for the tested local POSIX GitHub-hosted runner. It does not establish power-loss behavior on deployment filesystems, network filesystem semantics, multi-host locking, garbage collection safety, CUDA transfer/offload performance, or native trainer compatibility. The native trainer AdamW type guard remains unchanged; no production trainer integration has occurred.


## Large synthetic tile-stream validation (2026-12-31)

The follow-up large-state test was added in commit `8acb16d69c15bbe970d00fdc2f2a0d35c5240135`. It publishes and restores two 4096-element FP32 moment tensors with a configured tile size of 128 (32 disk shards per tensor), while monkeypatching `torch.cat` to fail if either streaming path attempts full-tensor concatenation. It also checks restored tile values and manifest interval bounds.

Cloud CPU safety workflow [52965934681](https://github.com/hkm665/ADGI-1.0/actions/runs/52965934681) completed successfully, including compile, shard-store schema/restore, CPUShardAdamW parity/resume/failure, and disk-generation publication/recovery steps.

**Interpretation boundary:** this test rules out the tested full-tensor concatenation path; it is not a measured peak-RSS or allocator-level memory bound. Disk publication retains per-shard manifest metadata in memory, while tile payload serialization/decoding is incremental. Restore builds a complete isolated in-memory candidate shard store before swapping it into the optimizer, so the candidate moments still occupy host RAM. The experiment therefore demonstrates bounded per-tile I/O payloads and avoids full tensor assembly, but it does not yet demonstrate bounded total host memory or disk-backed paging. A true host-RAM reduction requires an on-demand shard cache/eviction policy and a different optimizer read/write lifecycle.

Next, measure peak process RSS and disk bytes/read-write latency on representative larger states, separating (a) source/live CPU moment storage, (b) restore candidate storage, (c) tile payload buffers, and (d) manifest metadata. Do not call this GPU offload or claim host-RAM savings from the current tests.


## Stable named-parameter identity for disk optimizer checkpoints (2026-12-31)

Hardened the disk checkpoint contract so it no longer treats flattened optimizer parameter indices as sufficient identity. `CPUShardAdamW` accepts optional `parameter_names` aligned with the flattened parameter order; the disk publish API now refuses to publish unless every parameter has an explicit unique non-empty name. The checkpoint manifest carries both the stable name and the deterministic moment key, plus shape and dtype. Restore compares the complete ordered named-parameter manifest before it consumes and installs the candidate moment store. This detects same-shape parameter reorderings that shape/dtype-only validation could not distinguish. In-memory-only checkpoint experiments may still omit names; disk persistence may not.

Tests cover (1) disk resume trajectory parity with named parameters, (2) rejecting a reversed named-parameter order without changing target state, (3) refusing disk publication when names are omitted and leaving `CURRENT` absent, and (4) corruption failure isolation. The dedicated CPU safety workflow [52966059258](https://github.com/hkm665/ADGI-1.0/actions/runs/52966059258) passed on commit `9cfb456cb2d6f354e3bf3f48c92c32e926ef09cf`: compile passed; CPU shard store 11/11, CPUShardAdamW 12/12, disk generation store 12/12 (35 tests total). The independent output-loss equivalence workflow [52966059293](https://github.com/hkm665/ADGI-1.0/actions/runs/52966059293) also passed.

The explicit names improve identity correctness but do not change the memory conclusion: restore still materializes the full candidate moments in host RAM before swapping; per-tile payloads are bounded, total candidate storage is not. No CUDA test, native trainer integration, or production readiness claim is implied.


## Synthetic CPU disk tile I/O and RSS measurement (2026-12-31)

Added `scripts/benchmark_disk_generation_tiles.py` and ran it in the CPU safety workflow. The workflow [52966265370](https://github.com/hkm665/ADGI-1.0/actions/runs/52966265370) completed successfully, including compile, shard-store schema/restore tests, CPUShardAdamW parity/resume/failure tests, disk-generation publication/recovery tests, and the measurement command.

Measured configuration: two FP32 moment tensors, 262,144 elements each (2 MiB total source state), tile size 4,096 elements. The run reported 2,267,698 disk bytes, 8.581674 seconds for publication, and 17.398271 seconds for restore. Process RSS was 276,584 KiB before publication, 277,760 KiB after publication, and 279,496 KiB after restore; reported peak RSS followed the same values at those checkpoints.

Interpretation: this is a small synthetic CPU-only measurement on a GitHub-hosted Ubuntu runner. The process baseline is much larger than the measured state, so the RSS deltas are noisy and should not be extrapolated. The observed post-restore RSS increase is about 2.85 MiB, but it includes source and restored candidate stores, Python/PyTorch allocator behavior, and process overhead. It does not show a reduction in total host RAM. The measured publication and restore times also include per-shard serialization, checksums, filesystem operations, and Python overhead; they are not a comparative speedup claim.

**Decision:** retain the benchmark as a measurement baseline, but do not scale up or optimize based on this one sample. The current restore path deliberately constructs a complete candidate in-memory moment store before swapping it into the optimizer. The next meaningful research question is whether an on-demand shard cache can preserve optimizer semantics while keeping only a bounded number of moment tiles resident. That requires redesigning the optimizer's read/write lifecycle and defining eviction, dirty-tile durability, step commit, and crash-recovery semantics. Keep it isolated from native training; do not claim bounded host RAM or CUDA savings.


## On-demand disk tile cache: design gate (2026-12-31)

The RSS/I/O benchmark confirms that the current disk API is a checkpoint transport, not an optimizer-state paging layer. `iter_current_tiles()` bounds the decoded payload yielded per iteration, but `InMemoryCPUShardStore.from_tiles()` retains every restored moment tile. A true host-RAM reduction requires replacing the in-memory moment store used by the optimizer, not changing only the restore iterator.

### Candidate cache contract

A future isolated prototype may use a bounded LRU cache keyed by (stable parameter name, moment kind, tile offset), with:
- a hard maximum resident tile count/byte budget;
- per-entry generation/version and clean/dirty state;
- pinning while a tile participates in an update, so it cannot be evicted mid-operation;
- checksum verification on disk read and write;
- dirty eviction that writes into an unpublished next-generation staging directory;
- cache invalidation only after a generation becomes authoritative;
- explicit rejection of concurrent writers/readers until leases and locking are designed.

### Step/checkpoint boundary

The immutable-generation protocol suggests a write-new-generation approach: unchanged shards may be reused, changed moment tiles are written to a staging generation, and the new CURRENT pointer is published only after all required shards and metadata validate. However, optimizer moments and model parameters are one logical training state. Publishing optimizer CURRENT independently of a model checkpoint can create a mismatched pair after process interruption. The cache prototype must therefore state whether it is only a recoverable optimizer-state journal or part of a coordinated model+optimizer checkpoint transaction.

For the first correctness experiment, do not promise rollback of an interrupted in-memory optimizer step. If an unexpected failure occurs after parameter tiles have been copied, mark the optimizer/process tainted and require process disposal plus restoration from the last coordinated model-and-optimizer checkpoint. A later journal/transaction design can strengthen this boundary. Never resume from a partially updated live instance.

### Go/no-go criteria before implementation

1. A byte-budgeted cache test proves resident moment payload never exceeds the configured budget plus one pinned working tile.
2. LRU eviction and reload preserve exact tile values and checksums across mixed tensor shapes and uneven tails.
3. A dirty-tile write failure leaves the prior committed generation readable and does not mark the new generation current.
4. Restart from the last committed generation reconstructs the exact optimizer state; parameter/model checkpoint pairing is validated separately.
5. A multi-step trajectory test matches the selected FP32 reference within the established CPU adapter tolerance.
6. Benchmarks compare the cache against the current all-in-memory adapter at the same state size, reporting peak RSS, bytes read/written, cache hit/miss rate, and step/checkpoint latency.

**Decision:** this is the next candidate architecture, not implemented code. Do not start by replacing `CPUShardAdamW.store` in place: first build and test the standalone byte-budgeted tile cache and its failure contract. Do not integrate it into the native trainer or describe it as production disk offload.


## Standalone bounded tile-cache primitive (2026-12-31)

Added `adgi/bounded_tile_cache.py` with unit tests in `tests/test_bounded_tile_cache.py`, wired into the CPU shard optimizer safety workflow. The primitive enforces a byte budget for tensors resident in its internal LRU map, returns clones from reads, marks writes dirty, writes dirty entries before eviction, and retains an entry as dirty if its writer raises.

Important limits of this first primitive:
- The budget counts only tensors retained in the cache map. Loader results, returned read clones, write inputs, writer clones, allocator reservations, and serialization buffers are outside that accounting. It is not yet a hard process-RSS bound.
- There is no pin/lease API, so it must not yet be used while optimizer operations hold references to tiles.
- The writer is an injected callback. The cache itself does not implement staging generations, checksums, atomic CURRENT publication, multi-tile transactions, or crash recovery.
- A successful writer call is assumed to mean durable write; that guarantee must be provided and tested by the future disk adapter.
- The cache is not connected to `CPUShardAdamW` or the native trainer.

The CI run for commit `1285e8e40e0376f4aa61065dce3c883a17c1deb2` is [52967215407](https://github.com/hkm665/ADGI-1.0/actions/runs/52967215407). At the time of this note, its job had reached dependency installation; the cache tests had not yet been reported as completed.

**Next gate:** wait for this workflow. If green, add a separate disk-writer adapter with staging-generation semantics and fault-injection tests before considering any optimizer integration. If red, fix the exact failing test first. Do not claim bounded process memory, transactional multi-tile updates, or production disk offload.


### Generation-level cache flush contract

The cache now exposes `flush_transaction(commit)` as a separate interface from per-tile `flush()`. It snapshots all dirty resident tiles into detached CPU tensors, calls one supplied commit callback, and clears dirty flags only after that callback returns successfully. An exception leaves the cached entries dirty for retry. Reentrant cache operations from inside the callback are rejected so a callback cannot mutate a tile and have that newer value accidentally marked clean.

This is only a transaction boundary contract at the cache layer: the callback must implement one durable generation publication and must not report success early. No concrete adapter to `DiskTensorGenerationStore.publish_tiles()` has been added. New tests cover failed-commit retry, callback payload isolation, no-op clean flush, and reentrant mutation rejection. The newest workflow is queued for commit `c34703854a0c50a5feb0ec57de29518c94431a0e`; results are pending.

## Checksum hot-path diagnosis and correction (2026-12-31)

The larger synthetic CPU checkpoint run exposed a restore-time bottleneck. Configuration: two FP32 moment tensors, 4,194,304 elements each (32 MiB total source state), 1,048,576 elements per tile (4 MiB), eight shard files total. The run before the final restore-path correction measured:

- publish: 0.287301 s;
- restore: 68.469438 s;
- disk footprint: 33,565,519 bytes;
- RSS checkpoints: 340,780 KiB before publish, 365,384 KiB after publish, and 408,432 KiB after restore.

Per-shard progress showed publication completing quickly, while each restore shard took about 8.6 seconds. Source inspection found that `iter_current_tiles()` still calculated its yielded payload checksum with `bytes(tensor.view(torch.uint8).untyped_storage())`. This iterates storage bytes through Python rather than passing a native buffer to SHA-256. The two earlier checksum call sites had already been converted, but this restore-specific call site had been missed.

The shard-store and disk-store checksum helpers now hash the contiguous CPU tensor through a `ctypes` buffer view and `hashlib.sha256`. This preserves checksums over the raw tensor bytes (rather than PyTorch's serialized archive representation), avoids a NumPy dependency, and removes the Python byte loop. The restore iterator reuses that helper.

The follow-up CPU workflow passed in full: [run 52968073198](https://github.com/hkm665/ADGI-1.0/actions/runs/52968073198). Compilation, shard schema/restore atomicity, CPUShardAdamW parity/resume/failure behavior, bounded cache eviction/write failures, disk-generation publication/recovery, cache transaction adapter, and the synthetic benchmark all succeeded.

Post-fix measurement on the same 32 MiB source state, 8 shards, 4 MiB tile payload configuration:
- publish: 0.216242 s (previous run: 0.287301 s);
- restore: 0.065069 s (previous run: 68.469438 s, approximately 1,052x faster);
- disk footprint: 33,565,519 bytes;
- RSS checkpoints: 340,676 KiB before publish, 365,280 KiB after publish, and 408,324 KiB after restore.

The timing confirms the Python-level byte traversal was the restore bottleneck. RSS is essentially unchanged versus the previous run and still includes both source and restored candidate stores. This does not establish reduced total host RAM or GPU offload: the benchmark still restores all moment tiles into an in-memory candidate store.


### Disk-generation adapter for the bounded tile cache

Added `adgi/disk_tile_cache_adapter.py`. It uses the current immutable generation as the baseline, streams every baseline tile, overlays dirty resident cache tiles, and asks `DiskTensorGenerationStore.publish_tiles()` to publish one complete replacement generation. The caller must supply the cache's expected parent generation; stale generations are rejected before overlay. Cache dirty flags clear only after publication returns successfully. Fault injection is passed through for testing pre-publication failures.

A bounded LRU cache can evict dirty tiles before generation publication, so the adapter also accepts a caller-owned mutable `staged_tiles` mapping. The cache's per-tile writer may place evicted dirty tiles there; the adapter overlays staged tiles and resident dirty tiles together, with resident values taking precedence, and clears the staging mapping only after a successful generation commit. Tests cover dirty resident overlay, failed publication/retry, unknown tile rejection, stale-parent rejection, and preserving a dirty tile evicted by LRU.

This is still a prototype, not a production memory-offload path:
- The provided mapping-based staging test is in-memory and is not itself byte-bounded or crash-durable. A production adapter needs a bounded disk-backed staging area with checksums, cleanup/recovery rules, and explicit generation ownership.
- The caller must prevent optimizer updates during publication and must pass the actual generation from which cached tiles were loaded.
- The adapter requires an existing base generation and republishes all clean tiles, so write amplification and I/O costs remain material.
- The cache byte budget still excludes clones, staging, serialization buffers, and allocator overhead.
- No connection to `CPUShardAdamW` or native training has been made.

The CPU safety workflow includes the new adapter tests. The latest run for commit `882a7759b45ed41656fa88ff604762b37941477c` is [52967987568](https://github.com/hkm665/ADGI-1.0/actions/runs/52967987568), pending at the time of this note.


### Adapter validation and benchmark update

The adapter-inclusive CPU safety workflow for commit `9daefceebf63df2142916fd2698377b877d41306` passed: compile, shard-store tests, CPUShardAdamW parity/resume/failure tests, bounded-cache tests, disk-generation tests, adapter tests, and the synthetic checkpoint benchmark. Workflow: [52968073198](https://github.com/hkm665/ADGI-1.0/actions/runs/52968073198).

Benchmark input was two FP32 moment tensors, each 4,194,304 elements (33,554,432 source-state bytes total), with 1,048,576 elements per disk tile:
- serialized disk bytes: 33,565,519
- publish: 0.216242 s
- streamed restore: 0.065069 s
- RSS before publish: 340,676 KiB
- RSS after publish: 365,280 KiB
- RSS after restore: 408,324 KiB

These are one-run CPU measurements, not a memory-saving claim. The RSS increase reflects the source and restored candidate stores as well as runtime overhead; it reinforces that this prototype does not yet bound total host memory. CUDA was not tested.

An additional fault-injection test now covers the ambiguous case where `CURRENT` has been replaced but the publisher raises before returning (for example, a post-replace failure). The cache correctly retains its dirty data; the caller must inspect the visible current generation and retry against that generation before the cache can be marked clean. Workflow for this additional test: [52968190876](https://github.com/hkm665/ADGI-1.0/actions/runs/52968190876), pending at the time of this update.

### Cache transaction concurrency gate (2026-12-31)

Added a threaded regression test to tests/test_disk_tile_cache_adapter.py for the cache-side publication boundary. While flush_transaction() is inside its generation commit callback, a concurrent cache write to the same tile must block. After publication returns, that later write proceeds and remains dirty for the next generation. The test also checks that the first generation snapshot contains only the pre-commit value.

The complete CPU safety workflow passed for commit f4ba2b78b905545b115d095b1744ab8e6a3aee34: https://github.com/hkm665/ADGI-1.0/actions/runs/52968675625. The adapter suite ran 7 tests, including the new concurrency case, all passing. Compilation and every preceding safety test also passed.

The same workflow's synthetic benchmark used two FP32 moment tensors with 4,194,304 elements each (32 MiB total source state), 1,048,576 elements per tile (4 MiB), and eight shard files:
- publish: 0.114107 s;
- streamed restore: 0.088844 s;
- disk footprint: 33,565,519 bytes;
- RSS before publish: 340,868 KiB;
- RSS after publish: 365,472 KiB;
- RSS after restore: 408,516 KiB.

This is a single CPU-run measurement. It does not show lower total host memory: the restore still builds a full in-memory candidate store, and RSS includes both source and restored state. The concurrency test proves serialization of cache API mutations during a cache transaction only. It does not automatically lock external optimizer parameter updates or make the optimizer step and model checkpoint one atomic transaction. Callers must still stop optimizer updates across publication and coordinate model weights with optimizer state. No native trainer integration or CUDA claim is authorized by this result.


## Quota-bounded disk staging for evicted dirty tiles (2026-12-31)

Added `adgi/disk_tile_staging.py` and `tests/test_disk_tile_staging.py`. The staging area persists dirty tiles as immutable content-addressed files and atomically replaces a small JSON index. Each entry records its stable cache key, byte length, and SHA-256; the staging directory is bound to the base generation from which its tiles were loaded. Startup validates the index, removes orphaned tile files left by interrupted writes, and rejects a different base-generation owner.

The configured quota counts committed serialized tile-file bytes plus the JSON index. It does **not** cap transient serialization files, filesystem metadata, Python metadata objects, temporary clones, allocator reservations, or process RSS. A write computes the prospective replacement index and quota before changing the visible index; quota overflow therefore preserves the previous staged value. Reads verify file size and SHA-256 before decoding one CPU tile.

The cache-generation adapter now looks up staged tiles by key while streaming the immutable baseline. It no longer clones all staged tensor payloads into an in-memory overlay dictionary. Only resident dirty cache tiles are held as the adapter's in-memory overlay; disk-staged payloads are loaded one at a time. After successful publication, staging is cleared and its empty owner is rebased to the new generation.

Recovery also handles the ambiguous post-publication error case: if CURRENT advanced but the call raised, a retry against the visible generation compares each staged tile with the corresponding committed tile. If every staged value is already present, it safely clears/rebases the staging area instead of replaying stale ownership. If any value differs or any key is absent, the stale staging area is rejected.

The CPU workflow [52969044949](https://github.com/hkm665/ADGI-1.0/actions/runs/52969044949) passed all 12 steps, including staging restart/ownership, quota overflow, duplicate replacement, corruption detection, generation publication, failed-publication retention, and post-CURRENT-replacement reconciliation. A subsequent code review removed whole-file `read_bytes()` checksum copies: staging file hashes now stream in 1 MiB blocks, so checksum verification does not allocate an additional serialized-tile-sized bytes object.

**Limitations remain:** this is a local POSIX filesystem prototype; it is not a complete optimizer step journal, does not coordinate model-weight and optimizer-state checkpoints, does not bound total process memory, and is not integrated into `CPUShardAdamW` or the native trainer. No CUDA or production offload claim is made.

### Shared optimizer-step / checkpoint exclusion lock

The cache-only concurrency test showed that cache API writes are serialized during flush, but it could not protect parameter updates performed outside the cache. The adapter now accepts an optional context-manager step_lock. If supplied, the entire generation publication runs while holding that lock; every optimizer-state and model-parameter update must acquire the same lock. Two threaded tests cover both directions: publication waits for an active optimizer step, and a new optimizer step waits until publication completes. A later update remains dirty for the next generation.

The full CPU safety workflow passed for commit 5a644406bd812c59f9e5ce2422f3468d7ef50f47: https://github.com/hkm665/ADGI-1.0/actions/runs/52969044949. The adapter suite ran 9 tests, including both shared-lock cases; disk-staging tests ran 8 tests, including restart reconciliation after CURRENT replacement. Compilation, all other CPU correctness suites, and the synthetic checkpoint benchmark passed.

Benchmark configuration remained two FP32 moment tensors with 4,194,304 elements each (32 MiB source state), 1,048,576 elements per tile (4 MiB), and eight shard files:
- publish: 0.251389 s;
- streamed restore: 0.073963 s;
- disk footprint: 33,565,519 bytes;
- RSS before publish: 340,776 KiB;
- RSS after publish: 365,376 KiB;
- RSS after restore: 408,420 KiB.

The lock is opt-in and only provides exclusion if all relevant update paths use the exact same lock. It is not wired into CPUShardAdamW or the native trainer. The run still does not establish lower total host memory or CUDA offload; it restores into a full in-memory candidate store. The latest follow-up commit also replaces whole-file byte copies in disk-stage checksum calculation; that newer checksum change has a separate workflow run pending and is not covered by the passing run cited above.

### Disk-staging checksum memory refinement

The disk staging checksum path now hashes serialized tile files in 1 MiB streaming blocks instead of reading each complete file into one bytes object. This removes an avoidable whole-file temporary allocation during stage writes and validation; it does not change the configured disk quota or make the staging area a process-RSS bound.

The follow-up CPU workflow passed for commit 0b5127231c12acd3611fba01f4c9867fc9df91a2: https://github.com/hkm665/ADGI-1.0/actions/runs/52969216070. All compile, shard-state, AdamW, bounded-cache, disk-generation, cache-adapter, disk-staging, and benchmark steps passed. The adapter suite includes both shared step-lock concurrency tests; the staging suite includes post-CURRENT-replacement restart reconciliation.

Benchmark (same 32 MiB source state, eight 4 MiB tile files):
- publish: 0.244546 s;
- streamed restore: 0.069182 s;
- disk footprint: 33,565,519 bytes;
- RSS before publish: 340,776 KiB;
- RSS after publish: 365,380 KiB;
- RSS after restore: 408,424 KiB.

These are single-run CPU measurements. The checksum change is an allocation-path improvement only; it does not establish lower total RSS, bounded host memory, CUDA offload, or production readiness.

### Staging index-failure and generation-ownership boundary validation

Added fault injection for an index replacement failure during a staged-tile update. The prior indexed value remains readable after reopening, and the unreferenced newly written tile is treated as an orphan. Added a second ownership boundary: a staged tile from generation N may only be reconciled against the immediate child generation N+1, not an arbitrary later generation that happens to contain the same tile bytes. This prevents a stale stage from being silently rebased across unrelated checkpoint generations.

The complete CPU workflow passed for commit 161748eb331ac2d454b8e5f5acac81b0110e6f7a: https://github.com/hkm665/ADGI-1.0/actions/runs/52969343270. The staging suite ran 10 tests, including index-failure preservation and immediate-child reconciliation; the adapter suite ran 9 tests, including shared optimizer-step/checkpoint lock coverage. All other CPU correctness suites and the benchmark passed.

Benchmark (two FP32 moments, 4,194,304 elements each; 32 MiB source state; 8 files; 4 MiB tile payloads):
- publish: 0.267840 s;
- streamed restore: 0.102694 s;
- disk footprint: 33,565,519 bytes;
- RSS before publish: 340,820 KiB;
- RSS after publish: 365,424 KiB;
- RSS after restore: 408,468 KiB.

The additional tests improve failure detection and generation ownership; they do not change the prototype's scope. It remains a CPU/POSIX experimental staging path with full in-memory restore, no total-RSS bound, no native trainer or CPUShardAdamW integration, and no CUDA offload evidence.


### Multi-round cache/staging fault validation (2026-12-31)

The expanded CPU workflow [52969893993](https://github.com/hkm665/ADGI-1.0/actions/runs/52969893993) passed all 12 steps. Its staging suite exercised (a) two update rounds over a one-tile resident cache, (b) eviction-writer failure with dirty resident data retained and retryable, and (c) pre-commit fault injection at `after_shard`, `after_manifest`, `after_generation_rename`, and `after_current_temp`. For each publication fault, the committed CURRENT remained on the base generation, staged data remained available, and retry produced the exact expected tensor values. The test run also revalidated the full CPU shard optimizer safety suite and synthetic checkpoint benchmark.

The consecutive-generation extension has now passed in workflow [52970100472](https://github.com/hkm665/ADGI-1.0/actions/runs/52970100472): the same live cache was reused after generation 1, updated again across all tiles, and committed as generation 2. The test confirmed parent generation 1, staging rebase to generation 2, empty staging, and exact cumulative tensor values. That workflow also includes the benchmark's newly added per-restored-tile value verification.

**Interpretation:** these tests establish CPU correctness for the tested synthetic tile schedule and injected filesystem failure points. They do not establish power-loss behavior on arbitrary filesystems, concurrent multi-process staging safety, end-to-end optimizer-step atomicity, GPU offload performance, or training throughput.

### Incremental immutable-generation shard reuse

The incremental publication path now records two distinct checksums for every shard: `sha256` covers the serialized `.pt` file, while `tensor_sha256` covers the raw contiguous tensor payload. These values serve different purposes and must never be compared with each other. The publisher first verifies the incoming tile checksum, then compares its raw tensor checksum and tensor metadata with the parent manifest. An unchanged tile is hard-linked into the new immutable generation only after the parent file's recorded byte length and serialized-file SHA-256 have been verified. Changed tiles are serialized as new files. The new manifest records per-shard reuse and aggregate reused/written shard counts.

The initial implementation compared the raw incoming checksum to the parent's serialized-file checksum. The safety workflow exposed this mismatch; the fix is in commit `02795a8dfcab4088a0c6b6a5dfd11b31a2129d8c`. The full CPU safety workflow [52970572147](https://github.com/hkm665/ADGI-1.0/actions/runs/52970572147) passed all 12 validation steps, including incremental hard-link reuse and rejection of a corrupt parent shard. The test verifies inode identity for three unchanged shards, a distinct inode for the changed shard, the manifest summary (3 reused, 1 written), and exact restored tensor values.

This validates the tested local-filesystem hard-link behavior and the checksum separation. It does not yet quantify wall-clock savings, write amplification, storage consumption across long generation histories, or behavior on filesystems without hard-link support. It also does not introduce generation garbage collection: old generation directories remain present, and hard links do not replace a deliberate retention/GC policy. The feature remains experimental and is not integrated into the optimizer or native trainer.

#### Incremental publication measurement

The follow-up benchmark commit `b6c416a23661920c524225b1fd8da0b5c23bbf1b` extends the synthetic CPU checkpoint benchmark: after the initial 32 MiB generation (two FP32 moment tensors, 4,194,304 elements each, 4 MiB tiles), it changes exactly one tile and publishes generation 1. The complete workflow [52970708761](https://github.com/hkm665/ADGI-1.0/actions/runs/52970708761) passed, including restore and exact validation of all eight tiles.

Observed in this single CI run:
- initial full-generation publish: 0.254308 s;
- one-tile incremental publish: 0.110726 s;
- incremental storage summary: 7 parent shards reused, 1 shard written;
- all 8 restored tiles validated;
- summed file sizes across both generation directories: 67,132,834 bytes;
- unique-inode file bytes across both generations: 37,764,446 bytes.

The summed path size counts hard-linked data once per generation path; the unique-inode figure counts each inode once and is the more relevant estimate of file payload bytes retained by this two-generation test. Neither is a direct measurement of filesystem allocated blocks, and the result is one synthetic CPU run rather than a general speedup guarantee. The timing comparison also differs in work performed (one tile versus all eight), so it should not be read as a like-for-like throughput comparison. There is still no generation garbage collection or long-history storage benchmark.

#### Retention and garbage-collection safety gate — superseded

The earlier warning below described the state before reader-lifetime leases and GC were implemented. It is superseded by the later **Reader-lifetime leases and lock-safe generation collection** section and its passing workflow [52971569533](https://github.com/hkm665/ADGI-1.0/actions/runs/52971569533). The tested single-host POSIX implementation now holds shared locks for reader lifetimes and an exclusive lock for collection. The remaining filesystem and multi-process staging limitations are still in force.

### Reader-lifetime leases and lock-safe generation collection (2026-12-31)

The generation store now uses the same POSIX advisory lock file, `.publish.lock`, for readers, publishers, and collection:

- `current_generation_metadata()` and `load_current()` take a shared lock for the duration of their read.
- `iter_current_tiles()` holds a shared lock across the complete generator lifetime, releasing it on exhaustion, explicit close, or an exception raised by the underlying iterator.
- `publish_tiles()` and `collect_garbage()` take the exclusive lock. A publisher therefore waits for active readers, and collection cannot unlink generation directories while a streaming reader is using them.
- `collect_garbage(keep_latest=N)` validates a positive integer retention count, retains the newest N generation directories plus CURRENT (even if CURRENT is not among the newest directory IDs), removes other generation directories, and fsyncs the generations directory after deletion. Hard-linked shard payloads referenced by retained generations remain available.

The full CPU safety workflow [52971569533](https://github.com/hkm665/ADGI-1.0/actions/runs/52971569533) passed on commit `38f236bed7e90c0d7dcc5e6eacd9a433363229e4`. It includes tests for:
- a streaming reader holding its shared lease until explicitly closed while collection waits;
- iterator failure releasing the shared lease so a later publisher is not blocked;
- collection preserving CURRENT when its ID is not the newest directory ID;
- hard-linked payload validity after old generation directories are removed;
- invalid retention values being rejected without mutation;
- the broader CPU shard, AdamW, bounded-cache, transaction-adapter, staging/fault-recovery, and synthetic RSS/I/O suites.

This closes the previously documented missing reader-lifetime/GC safety gate for the tested single-host POSIX filesystem workflow. It is not a distributed lock or a cross-host protocol. The lock depends on filesystem `flock` semantics; network filesystems, object stores, Windows, power-loss durability across arbitrary storage stacks, and concurrent independent staging writers remain outside the evidence. `keep_latest` is a directory-retention count, not a semantic rollback policy. GC is an explicit store operation and is not automatically invoked by publication. This remains an experimental checkpoint-store capability, not an integrated optimizer runtime or native-training feature.


#### Reader-lease and GC regression benchmark record

For workflow `52971569533` (commit `38f236bed7e90c0d7dcc5e6eacd9a433363229e4`), the disk-generation suite ran 22 tests and passed, including all reader-lease and collection cases. The complete workflow also passed the other CPU optimizer/cache/staging suites and synthetic checkpoint benchmark.

The benchmark used 33,554,432 bytes of source FP32 optimizer state (two tensors, 4,194,304 elements each) and 4,194,304-byte tile payloads. Observed single-run values:
- full publish: 0.117292 s;
- streamed restore: 0.094562 s;
- one-tile incremental publish: 0.105095 s;
- half-update publish: 0.104390 s;
- disk bytes for initial generation: 33,566,463;
- incremental logical bytes across generation paths: 67,132,834; unique-inode bytes: 37,764,446;
- half-update logical bytes across generation paths: 100,699,229; unique-inode bytes: 54,548,905;
- RSS before publish: 341,052 KiB; after publish: 365,664 KiB; after restore: 408,704 KiB.

The benchmark validates all 8 tiles after full, incremental, and half-update restore. Timings are single-run CI observations, not stable performance claims. RSS includes source and restored candidate stores and is not a bound on total host memory. No CUDA execution or GPU-memory result is implied.


### Staging concurrency audit finding — superseded

The single-writer restriction recorded below was accurate before the staging-specific lock was added. It is superseded by **Staging process-lock implementation and validation** at the end of this document. The newer implementation and tests establish cooperating independent-instance and multi-process writer serialization on a local POSIX filesystem; the caveats in that later section remain authoritative.


### Staging process-lock implementation and validation (2026-12-31)

Added a dedicated per-directory `.staging.lock` using POSIX `fcntl.flock(LOCK_EX)`. Each public staging operation now acquires the lock and refreshes `STAGING.json` while holding it. The lock covers construction and orphan cleanup, index reads, tile reads and writes, deletion, clear, rebase, validation, key snapshots, membership/length queries, and byte accounting. A per-instance `threading.RLock` also serializes threads using the same object. `__iter__` and `keys()` return sorted key snapshots rather than exposing a live unlocked dictionary view.

The CPU safety workflow [52972441768](https://github.com/hkm665/ADGI-1.0/actions/runs/52972441768) passed all 12 steps on commit `63b38fec7fa9460b3e713903dbe9779c3ae66d1e`. In particular, the disk-staging validation step passed:
- independent instances refreshing stale indexes before mutation without losing either tile;
- two spawned processes writing distinct tiles concurrently while preserving both index updates;
- restart, quota, corruption, and staging-owner checks;
- pre-index-replacement failure cleanup and post-index-replacement directory-fsync recovery;
- multi-round one-tile-cache eviction, generation commit, and retry after injected publication faults.

The final synthetic CPU checkpoint benchmark used two FP32 moment tensors with 4,194,304 elements each (33,554,432 source-state bytes), 1,048,576 elements per tile (4 MiB), and eight shard files. This run observed: full publish 0.300043 s; streamed restore 0.076187 s; one-tile incremental publish 0.107296 s with 7 shards reused and 1 written; half-update publish 0.167923 s with 4 reused and 4 written. All 8 tiles were validated after each restore. Disk bytes for the initial generation were 33,566,463; unique-inode bytes across two generations were 37,764,446 and across three generations 54,548,905. RSS was 340,996 KiB before publish, 365,608 KiB after publish, and 408,652 KiB after restore. These are single-run CI observations, not stable performance claims or evidence of bounded total host memory.

**Concurrency boundary:** the lock is advisory and only coordinates cooperating processes on a local POSIX filesystem with compatible `flock` semantics. It is not a distributed lock and does not establish correctness on NFS, object storage, Windows, or multi-host deployments. Individual public methods are serialized, but a multi-method sequence such as iterating staged keys and loading their values is not one atomic snapshot against a concurrent writer. Therefore callers must still prevent staging mutations for the full duration of `publish_cached_tiles`; this adapter-level transaction is not made atomic merely by the per-method lock. The process lock also does not coordinate optimizer parameter updates or model-weight checkpoints. The feature remains experimental and is not integrated into CPUShardAdamW or the native trainer; no CUDA offload or GPU-memory savings are established.

### Multi-operation staging transaction validation (2026-12-31)

The staging map now exposes `transaction()`, which holds its per-directory exclusive lock across a caller's complete multi-operation sequence. Public methods invoked by the owning thread are reentrant and reuse the already-held process lock; other threads using the same instance and cooperating processes block until the transaction exits. `publish_cached_tiles` uses this lease around staged-tile snapshot/overlay, immutable generation publication, staging cleanup, and base-generation rebase. If a separate `step_lock` is supplied, it is held inside the staging lease as well.

The latest CPU workflow [52972870505](https://github.com/hkm665/ADGI-1.0/actions/runs/52972870505) passed all 12 steps on commit `cd6775f1997f91b28734edb4ee8d320b6971480a`. Its staging validation includes a coordinated thread test: while generation publication is paused after a shard write, a second thread attempts to stage a different tile; that writer remains blocked until publication completes, then writes under the newly rebased generation owner. The published generation contains only the pre-transaction staged tile, and the waiting write remains staged for the next generation. This verifies thread-level exclusion and generation ownership for this adapter path on the tested local POSIX runner.

The benchmark in this run observed full publish 0.242211 s, streamed restore 0.085278 s, one-tile incremental publish 0.109969 s (7 parent shards reused, 1 written), and half-update publish 0.149658 s (4 reused, 4 written). Source state was 33,554,432 bytes; initial generation files totaled 33,566,463 bytes. RSS was 340,944 KiB before publish, 365,556 KiB after publish, and 408,596 KiB after restore. These are single-run synthetic CPU observations only.

**Remaining boundary:** the new test demonstrates thread-level exclusion during publication; it does not yet test a second process blocked for the entire adapter transaction, abrupt process termination while holding the transaction, or crash/power-loss durability across all filesystems. The process lock remains advisory and local-POSIX-only. Do not claim distributed, NFS, object-store, Windows, multi-host, or CUDA safety. The feature remains experimental and isolated from the native trainer.

### Cross-process publication and staging fault-recovery validation (2026-12-31)

The earlier concurrency boundary above is superseded for the built-in `DiskTileStagingArea` path by the following additional validation. Workflow [52973571226](https://github.com/hkm665/ADGI-1.0/actions/runs/52973571226) completed successfully on commit `4681f85ad7d7198c3269943ff17dd6363e2fa094`; all 12 workflow steps passed, including the complete staging suite.

The staging suite now verifies:
- a spawned second process attempting a staged-tile write remains blocked while another thread holds the adapter's full publication transaction; after publication and rebase, the process write completes and is owned by the new base generation, while the published generation contains only the transaction's initial staged tile;
- independent spawned processes preserve concurrent distinct-key updates;
- partial tile-unlink failure during `clear()` leaves the index authoritative and restart removes orphan payloads;
- payload-unlink failure during `del` leaves the key absent and restart cleans the orphan;
- an ambiguous `os.replace`-committed index followed by directory-fsync failure reconciles in-memory state from the authoritative on-disk index;
- both tile reads and `validate_all()` reject symlinked payloads;
- generation publication fault/retry and post-pointer reconciliation tests pass.

The above validates cooperating-process exclusion and these injected filesystem-failure cases on the tested local POSIX CI runner. It is not a proof against arbitrary power loss, filesystem corruption, non-cooperating writers, or every crash point. In particular, publication of the immutable generation and subsequent staging cleanup/rebase are still sequential operations, not one cross-directory atomic transaction. Recovery relies on the generation pointer as the committed generation and staging reconciliation logic; do not generalize beyond the tested fault cases.

The latest run's synthetic CPU benchmark observed full publish 0.245861 s, streamed restore 0.100314 s, one-tile incremental publish 0.134183 s (7 parent shards reused, 1 written), and half-update publish 0.186073 s (4 reused, 4 written). Source state was 33,554,432 bytes; initial generation files totaled 33,566,463 bytes. RSS was 340,952 KiB before publish, 365,560 KiB after publish, and 408,604 KiB after restore. Single-run synthetic CPU observations only; not stable performance claims, bounded total host-memory evidence, or CUDA offload evidence.

**Still unsupported:** NFS, object storage, Windows, multi-host/distributed locks, arbitrary power-loss guarantees, and CUDA/GPU-memory savings. Custom `staged_tiles` mappings without a `transaction()` method do not receive the built-in whole-publication staging lease. The experimental path remains isolated from the native trainer.


### Forced publisher-process termination and restart recovery (2026-12-31)

The earlier statement that full adapter-level process-death behavior was untested is superseded for the tested local POSIX path by workflow [52974373846](https://github.com/hkm665/ADGI-1.0/actions/runs/52974373846), which passed all 12 workflow steps on commit `81f286140b6a9ecec8811acde44beb245ecfa3aa`.

A spawned publisher was forcibly killed at four publication boundaries:
- after writing a shard into the temporary generation directory;
- after renaming the complete generation directory but before replacing `CURRENT`;
- after writing and syncing the temporary `CURRENT` pointer but before replacing `CURRENT`;
- immediately after replacing `CURRENT`, before the parent-directory fsync and before staging cleanup/rebase.

On the next publication attempt, while holding the store's exclusive publication lock, recovery treats `CURRENT` as authoritative. It removes abandoned temporary generation directories, unreferenced final generation directories newer than `CURRENT`, and stale `.CURRENT.<pid>.tmp` files, syncing affected directories. If `CURRENT` already advanced, the adapter compares the retained staged tile values with the committed generation and reconciles the staging index/base generation without replaying the update.

The test confirms that process termination releases both the OS-managed publication and staging `flock` leases; pre-commit termination leaves the old `CURRENT` and staged update recoverable; post-pointer-replacement termination preserves the complete new generation and safely reconciles stale staging; and a retry leaves only the expected committed generation directories and no abandoned publication artifacts.

**Scope of this evidence:** this is a forced process-termination test on the GitHub Actions local POSIX runner. It is not a machine power-loss, kernel crash, storage-controller failure, or filesystem durability test. It does not establish guarantees for NFS, object storage, Windows, multi-host deployments, or non-cooperating writers. Recovery cleanup is performed on a subsequent publication attempt, not as a general startup scrubber. The experimental path remains isolated from the native trainer and does not establish CUDA offload or GPU-memory savings.


### Forced termination during generation garbage collection (2026-12-31)

Workflow [52974703223](https://github.com/hkm665/ADGI-1.0/actions/runs/52974703223) passed all 12 steps on commit `02b4f11b8e3d03a33d3016674363801d9f40a411`. A spawned GC process was killed after unlinking a shard from an obsolete generation but before completing directory removal. The current generation remained readable and checksum-valid; process death released the exclusive publication lock; a subsequent `collect_garbage(keep_latest=1)` completed removal of the partially deleted obsolete directory, was idempotent on retry, and left CURRENT unchanged.

This supplements the publisher-termination test above. It covers process termination during local POSIX GC, not power loss or storage failure. The current generation is protected by retention and the shared/exclusive store lock protocol; partial obsolete directories are retryable cleanup work.
