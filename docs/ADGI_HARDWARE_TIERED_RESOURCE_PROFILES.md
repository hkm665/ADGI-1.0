# ADGI hardware-tiered resource profiles

**Status:** engineering policy and acceptance contract; not a claim that every workload has already passed on every GPU tier.

## 1. Product decision

The 4 GiB GPU target is the **minimum-device compatibility floor**, not a maximum supported VRAM size and not the only deployment profile. ADGI must remain usable on 8, 12, 16, 32 GiB and larger devices. A larger device must be allowed to use its additional resources for throughput, concurrency, larger micro-batches, fewer transfers, and larger resident working sets.

There is one canonical 48-layer model architecture. Hardware profiles change execution/resource policy, not the model's layer count, tensor shapes, tokenizer identity, or semantic objective. Do not fork the model into a special 4-GiB architecture.

The current context roadmap remains independent of GPU tiers:
- 128K tokens: first stable end-to-end acceptance milestone.
- 256K tokens: formal design target.
- 512K and 1M: later research targets, not present capability claims.

A device tier does not automatically qualify a context length. Context admission, memory use, quality, and throughput must be measured independently.

## 2. Device classes

The following are planning classes, not promises of a particular batch size or tokens/second. Use **usable free VRAM**, not the marketing capacity printed on the GPU. Reserve memory for the driver, display, CUDA context, other processes, allocator fragmentation, and transient workspaces.

| Physical VRAM class | Intended policy | Typical resource response |
|---|---|---|
| 4 GiB | Minimum compatibility floor | Smallest micro-batch, gradient accumulation, activation checkpointing, bounded active windows, CPU optimizer/model-state offload where supported; strict memory telemetry |
| 8 GiB | Entry-level expanded | Increase micro-batch or reduce offload/transfer where measured safe |
| 12 GiB | Mid-tier | More resident activations/state, larger micro-batch or concurrency |
| 16 GiB | Mainstream workstation | Further batch/concurrency growth; reduce host-device transfer |
| 32 GiB | High-memory workstation/server | Larger batches, higher concurrency, larger resident working set and faster experiments |
| >32 GiB | Scalable | Continue scaling within measured memory and compute budgets; no artificial 32-GiB ceiling |

Do not encode a single fixed micro-batch for a VRAM label. The actual choice depends on parameter storage, active sequence length, hidden width, attention implementation, optimizer, precision, activation checkpointing, gradient accumulation, concurrent requests, and non-model allocations.

## 3. Separate workload contracts

### 3.1 Inference

The runtime must:
1. Read the actual device and usable free-memory budget.
2. Select a bounded execution plan without changing model identity.
3. Keep the whole-request token budget and output reserve enforced.
4. Keep active attention windows bounded; never silently drop input windows or Transformer layers to fit memory.
5. Apply KV-cache policy, batch/concurrency limits and host offload only through explicit, observable settings.
6. Fail with a structured resource-limit result if the request cannot be executed safely.

Long-context context admission (128K/256K) is not a promise that all tokens or KV state reside simultaneously in GPU memory. The implementation must account for chunk/window processing, recurrent memory, cache policy, host memory, transfer cost and the exact tokenizer.

### 3.2 Full-parameter base pretraining

The canonical correctness baseline remains FP32 AdamW unless a separately evaluated precision policy is explicitly selected. Memory-saving controls should be applied in a measured order:
- micro-batch reduction;
- gradient accumulation while preserving the effective target-token budget;
- activation checkpointing;
- optimizer/model-state CPU offload where supported;
- bounded token blocks and length bucketing;
- optional distributed execution when multiple devices are available.

Activation checkpointing reduces retained activation memory; it does not remove parameter, gradient or optimizer-state memory. CPU offload can make a run possible but may severely reduce throughput and increase host-RAM requirements. The system must report those costs rather than hiding them.

A 4-GiB full-parameter training run is a required feasibility investigation, not a result that may be inferred from unit tests. If the full canonical workload cannot fit, report the exact limiting tensor/state and provide the smallest valid execution mode that does run. Do not silently switch to a different architecture or objective.

### 3.3 Adapter fine-tuning

LoRA/adapter fine-tuning is a separate lifecycle and requires a verified pretrained base checkpoint, matching tokenizer/vocabulary, immutable base digest and explicit adapter topology. It must not be used to freeze a randomly initialized base model and then claim useful pretrained adaptation. Adapter tuning reduces trainable gradients and optimizer state but does not eliminate frozen-base forward activations.

### 3.4 Quantization and reduced precision

FP16/BF16, FP8, INT8/INT4, quantized optimizers and other reduced-precision modes are not automatically enabled just because a device is small or large. Each mode requires:
- explicit opt-in and a versioned precision identity;
- supported-kernel/device checks;
- finite-value and overflow checks;
- numerical comparison against the FP32 baseline;
- held-out task-quality and stability evaluation;
- checkpoint save/load and exact-resume tests.

A higher-VRAM device should not be forced into quantization merely to share a 4-GiB profile.

## 4. Runtime profile selection

Implement resource selection from measured capacity rather than a hard-coded maximum.

Use two explicit quantities:

- `available_for_adgi_bytes = max(0, free_vram_at_start_bytes - configured_safety_reserve_bytes)`
- `required_peak_bytes = persistent_model_bytes + peak_gradient_bytes + peak_optimizer_state_bytes + peak_activation_bytes + peak_kv_and_recurrent_bytes + peak_workspace_bytes + allocator_fragmentation_allowance_bytes`

The plan is admissible only when `required_peak_bytes <= available_for_adgi_bytes`. The safety reserve must be configurable and must include a conservative allowance for driver/CUDA activity and unrelated processes; the fragmentation/workspace terms must be measured or conservatively estimated, not silently set to zero. Do not subtract the same workspace or fragmentation allowance twice. Physical VRAM capacity is a device descriptor, not the admission budget.

Record these as distinct measurements: physical total VRAM, free VRAM immediately before the run, PyTorch allocated and reserved bytes, peak allocated and reserved bytes, and observed transient workspace. A change in another process's allocation between planning and execution invalidates the plan and must trigger a fresh preflight.

Offload must be represented as separate policies, never one ambiguous `model_state_offload` flag:

- parameter/weight offload (which parameters move, target device, prefetch policy);
- gradient offload (which gradients move and when);
- optimizer-state offload (which moments/state move and optimizer implementation).

For each, record enabled state, target, bytes transferred per step and total, transfer time, and host-memory peak. Their memory savings and transfer costs are different and must not be conflated.
- `total_vram_bytes`, `free_vram_bytes` sampled immediately before planning, device name and compute capability;
- configured absolute/percentage VRAM safety reserve and the computed `available_for_adgi_bytes`;
- host RAM availability and configured host-memory reserve;
- model parameter bytes by dtype;
- gradient and optimizer-state bytes;
- activation peak measured for the selected micro-batch/window;
- KV-cache and recurrent-memory estimates;
- allocator/workspace reserve and safety margin.

The planner must expose both the selected plan and its reasons. It must not change semantic settings (model depth, tokenizer, objective, data split, or context contract) as an implicit memory optimization.

Resource selection should be overrideable by explicit user settings. If the requested profile exceeds available resources, fail before partially mutating a checkpoint or training state. Do not auto-select a lossy precision policy.

## 5. Acceptance matrix

Every named hardware class is validated independently with the exact GPU model, driver, CUDA/PyTorch versions, host RAM, and software commit recorded.

| Gate | 4 GiB floor | 8/12 GiB | 16/32+ GiB |
|---|---|---|---|
| Inference load / forward / generation | Required compatibility gate | Required | Required |
| Exact input/window coverage | Required | Required | Required |
| Full-parameter pretraining forward/backward/update | Separate feasibility gate; report pass or exact blocker, never infer from inference pass | Required | Required |
| At least one documented useful training mode | Required; identify whether full-parameter or a separately qualified adapter mode | Required | Required |
| Adapter fine-tuning | Separate opt-in qualification; requires a verified pretrained base | Separate opt-in qualification | Separate opt-in qualification |
| Checkpoint save/load and resume for each qualified mode | Required | Required | Required |
| Peak allocated and reserved VRAM | Record | Record | Record |
| Host RAM and transfer volume | Record, especially with offload | Record | Record |
| Throughput and latency | Record; no minimum inferred | Record | Record |
| Held-out quality vs canonical baseline | Required for any precision/objective change | Same | Same |

For every run record:
- exact commit and model/checkpoint/tokenizer digests;
- GPU model, physical and free VRAM at start;
- host RAM, OS, driver, CUDA and PyTorch versions;
- precision policy, optimizer, micro-batch, accumulation, sequence/window length and checkpointing/offload settings;
- peak allocated/reserved VRAM, peak host RAM, transfer bytes, elapsed time and tokens/sec;
- exact input/target-token coverage, finite loss/gradients and checkpoint round-trip;
- whether the run is inference, full-parameter pretraining, adapter tuning or a synthetic smoke.

A CPU-only or tiny-profile test proves code-path correctness only; it is not evidence that a 4-GiB GPU passed. A 4-GiB pass does not qualify 8/12/16/32-GiB throughput, and vice versa.

## 6. Release language

Allowed before hardware runs:
- “4 GiB is the minimum compatibility target under active validation.”
- “The design supports larger VRAM tiers through adaptive resource profiles.”

Not allowed without exact-device evidence:
- “4 GiB training is fully supported.”
- “128K/256K context fits on every GPU tier.”
- “All model training modes fit in 4 GiB.”
- “A given VRAM tier guarantees a fixed batch size or throughput.”

The acceptance objective is broad hardware compatibility with graceful scaling: the smallest supported device can complete a documented useful workload, while larger devices gain performance and concurrency without being constrained by the minimum-device profile.


## 7. Pure resource planner and policy layers

The implementation should use a pure planning function over an immutable resource/workload description. It must not initialize CUDA, allocate tensors, load a model, inspect environment globals, or mutate training state. Hardware discovery and runtime measurement belong in a separate adapter that produces the planner input.

Conceptual inputs:
- device backend and device count;
- total and currently free accelerator memory;
- host RAM total and currently available memory;
- model parameter count and storage dtype;
- active token/window length, hidden size, attention implementation and checkpointing eligibility;
- optimizer kind and measured/estimated state bytes per trainable parameter;
- workload type (inference, full-parameter pretraining, adapter tuning);
- user constraints (precision policy, maximum host offload, latency/throughput preference).

Conceptual output:
- a stable plan ID and planner version;
- micro-batch and gradient accumulation;
- activation-checkpoint policy;
- optimizer and state placement;
- parameter/compute/gradient dtype policy;
- active window and concurrency limits;
- estimated parameter, gradient, optimizer, activation, cache, workspace and reserve bytes;
- explicit feasibility status and reasons.

The pure planner is tested with synthetic budgets across 4/8/12/16/24/32/48/80 GiB and boundary values. Tests assert deterministic output, no hidden device calls, monotonic *available resource opportunity* (a larger budget must not be forced into a more restrictive plan absent an explicit user constraint), reserve enforcement, infeasible-plan rejection, and no silent precision downgrade. The planner must not assert that a synthetic plan proves the hardware can execute it; runtime measurements calibrate its estimates.

## 8. Separate semantic training identity from execution plan identity

Do **not** put the complete hardware TrainPlan into the immutable model architecture fingerprint. Also do not blindly require every execution-plan field to match for cross-device resume.

Persist distinct identities:

1. **Model architecture identity:** layer count, dimensions, attention/FFN topology, vocabulary and tensor schema. Hardware tier and activation checkpointing are not architecture dimensions.
2. **Semantic training identity:** dataset/split digests, tokenizer, objective/loss definition, target-token accounting, schedule semantics, seed and other fields that determine what is being learned.
3. **Numerical/optimizer identity:** parameter and compute precision, gradient scaling, optimizer algorithm and state format, quantization scheme/version, parameter-group topology and scheduler state.
4. **Execution plan identity:** device, micro-batch, accumulation, activation checkpointing, offload, worker count, kernel/backend and measured memory policy.

Cross-device resume is allowed only when the loader can prove compatibility:
- same model architecture and semantic training identity;
- optimizer state is loadable without lossy or ambiguous conversion;
- precision and optimizer-state policy are compatible, or an explicit audited conversion is performed;
- scheduler and global target-token/optimizer-step counters remain coherent;
- effective batch/token semantics are preserved or an explicitly supported schedule transition is recorded;
- checkpoint writes are atomic and the original checkpoint remains recoverable.

Changing GPU from 4 GiB to 16 GiB may change micro-batch, accumulation, checkpointing and offload. That is an execution-plan transition, not automatically a new model architecture. However, changing effective batch or optimizer update frequency can change optimization semantics; do not silently pretend it is bitwise-identical continuation. Record a resume-transition manifest and require a named compatibility policy. If optimizer-state dtype or algorithm changes (for example FP32 AdamW to 8-bit Adam), reject ordinary exact resume unless a tested state conversion path exists; otherwise start a clearly labelled new fine-tuning/continuation experiment from model weights only.

## 9. Why fixed VRAM-to-parameter tables are not acceptance criteria

A rough AdamW subtotal of 16 bytes per FP32 parameter (weights, gradients and two FP32 moments) is only a lower-bound component under a specific implementation. It excludes activations, temporary workspaces, allocator fragmentation, CUDA context, data staging, tied/duplicate storage details, master weights where applicable, and host/offload overhead. BF16/FP16 storage does not imply all optimizer states use the same dtype. The memory model must be derived from the actual implementation and measured state tensors.

Therefore DOUBAO-0423's parameter-count and token-budget ranges are hypotheses for experiment planning only. In particular:
- do not hard-code “16 GiB means disable 8-bit Adam”;
- do not hard-code “32 GiB means optimizer-state optimization is irrelevant”;
- do not infer 1B/4B full-parameter training feasibility from physical VRAM alone;
- do not assume larger VRAM automatically produces multi-chunk memory training if the corpus and chunking distribution do not create consumed memory writes.

Optimizer choices are evaluated per workload and model scale using paired runs with matched data, target-token budget, update semantics, seed and held-out evaluation. A lower-memory optimizer is accepted only if its measured benefit outweighs quality/stability cost for that profile.

## 10. Corpus/chunk co-design is a separate acceptance axis

Hardware capacity cannot manufacture long documents or cross-chunk supervision. The data pipeline must report the tokenized document-length distribution, chunks/document, fraction of streams with at least one memory write consumed by a later chunk, number of reads/writes, and target tokens with access to prior memory. Chunk size is selected in actual tokenizer tokens, not raw bytes.

Capacity experiments must keep the corpus split and total target-token budget matched across hardware plans. If a hardware tier increases throughput, do not let it silently consume more training tokens in one ablation arm. Report both wall-clock throughput and fixed-token-budget quality comparisons.

## 11. Implementation sequence

1. Build hardware discovery and telemetry adapter; keep it separate from the pure planner.
2. Implement a deterministic pure planner with synthetic-budget unit tests and conservative reserve accounting.
3. Integrate inference planning first, with fail-closed admission and no input/layer skipping.
4. Integrate native training plan selection while retaining FP32 AdamW as the correctness baseline.
5. Add explicit cross-device resume-transition validation; keep precision/optimizer conversion out of scope until independently tested.
6. Run named-device acceptance on 4/8/12/16/24/32+ GiB devices. Record unavailable tiers as NOT RUN rather than extrapolating.
7. Only after baseline measurements, evaluate optimizer quantization, BF16/FP16 and offload as independent opt-in arms.



## 12. Pure planner implementation boundary

The first pure planner core is implemented in `adgi.resource_planner.plan_resource_usage()` with immutable `HardwareBudget` and `WorkloadMemoryEstimate` inputs. It:
- computes usable VRAM/host budgets from free-at-start memory minus the larger of absolute and percentage reserves;
- uses explicit parameter, gradient, optimizer-state, activation, KV/recurrent, workspace and fragmentation estimates;
- scales micro-batch while preserving the requested effective sequence batch through gradient accumulation;
- enables activation checkpointing only when explicitly permitted and a separate checkpointed-activation estimate is supplied;
- reports parameter, gradient and optimizer-state offload separately, but only accounts for offload explicitly selected by the caller;
- preserves the requested precision policy and never silently changes dtype/optimizer;
- returns a deterministic plan digest and a structured infeasible result.

This is a pure planning core only. It does not discover hardware, measure free memory, calibrate estimates, allocate tensors, integrate with inference/training entry points, or prove that any physical GPU can execute the plan. Synthetic 4/8/12/16/24/32/48/80-GiB tests prove deterministic arithmetic and boundary handling only. Runtime discovery, preflight/dry-run, telemetry calibration and entry-point integration remain separate acceptance steps.
