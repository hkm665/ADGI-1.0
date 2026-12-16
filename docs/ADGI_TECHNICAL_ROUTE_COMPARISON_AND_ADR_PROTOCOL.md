# ADGI Technical Route Comparison and Architecture Decision Protocol

- Version: 0.1
- Status: proposed companion to the independent route RFC; not an approved ADR
- Applies to: 80-layer backbone, 600 KiB+ context, cross-chunk communication, HCCP, LCSI/PICE, recurrent memory, KV/parameter/activation optimization
- Decision authority: user after consolidated technical review

## 1. Purpose

Prevent architecture selection by author preference, sunk cost, paper headline, isolated unit tests, or theoretical compression ratio. Competing routes must first be independently specified, then checked against common contracts, then compared under controlled experiments. A route may win one subsystem without winning the whole architecture.

## 2. Evidence labels

Every proposal and report must label each claim:

- **PROPOSED** — design only; no implementation evidence.
- **IMPLEMENTED** — code exists at an exact commit and path.
- **UNIT-TESTED** — named tests ran at an exact commit, with counts and outcome.
- **INTEGRATION-TESTED** — end-to-end path ran with stated inputs and exact commit.
- **MEASURED** — benchmark ran on named hardware/runtime with raw or reproducible outputs.
- **QUALITY-VALIDATED** — held-out capability evaluation passed the stated statistical gate.
- **ACCEPTED** — selected by an explicit ADR decision.

A queued, pending, skipped, cancelled, or missing workflow is not a pass. A test passing does not prove throughput, quality, scale, or production readiness.

## 3. Mandatory route submission

Each independent route submission must provide:

1. Objective, non-goals, and target task classes.
2. Architecture/dataflow and module ownership.
3. Training and inference algorithms, including causal information boundaries.
4. Complexity with symbols and assumptions; separate attention, projection, FFN, communication, compression and target-side costs.
5. Activation, parameter, optimizer, KV, workspace and communication memory estimates.
6. Failure modes, exact-detail degradation, isolation and recovery behavior.
7. Integration changes and stable API contracts.
8. Minimal runnable prototype and exact test commands.
9. Hardware experiment plan and quality benchmark plan.
10. Rollback path and explicit promotion gate.

A proposal that omits an item remains reviewable, but the omission must be recorded as unresolved rather than inferred.

## 4. Common system invariants

All routes must preserve these invariants unless a separately approved ADR explicitly changes them:

- Original UTF-8 bytes and source manifest remain recoverable and integrity-checked.
- The complete reconstructed source is tokenized once before token-level chunk partitioning; tokenizer state must not reset at arbitrary byte intake boundaries.
- No valid source chunk is silently omitted from a path advertised as full-context.
- Padding contributes neither semantic attention, pooling, routing statistics nor supervised targets.
- Request-local latent state is isolated by request identity and cannot leak across batch rows or concurrent requests.
- Any compressed slot carries its source token/byte range and an explicit causal eligibility rule.
- A bidirectional block representation cannot predict tokens inside its own source block.
- Durable memory is not request-local model context; ACL, version and provenance remain explicit.
- Dense/full-resolution execution remains available as a reference/control while lossy alternatives are evaluated.
- Compute estimates distinguish actual executed padded slots from valid tokens and separate training from inference.

## 5. Experiment identity: what must be held fixed

A result is directly comparable only when the following identity fields match, or when the report explicitly declares a factorial variable:

| Dimension | Required identity |
|---|---|
| Source data | Dataset version, document-level split digest, deduplication policy |
| Evaluation | Evaluator version, exact case IDs, denominator, scoring rules |
| Tokenization | Tokenizer files/config digest and normalization policy |
| Model | Initialization/checkpoint digest, layer count, width, heads, GQA dimensions, FFN/expert dimensions |
| Training | Optimizer, scheduler, weight decay, batch/tokens per update, total valid training tokens, gradient accumulation, clipping |
| Randomness | Seed, data sampler state, dropout and augmentation seeds |
| Numerical path | Dtype, accumulation dtype, attention backend, deterministic settings |
| Runtime | Framework/CUDA/compiler versions, kernel versions, launch configuration |
| Hardware | Accelerator model/count, VRAM, interconnect, host CPU/RAM, power mode |
| Execution | Context token count, valid/padded slots, chunk size, chunk microbatch, target batch, concurrency |
| Artifact | Exact code commit, config digest, checkpoint digest, logs and benchmark artifact digest |

For a controlled architecture comparison, change one planned factor at a time or use a predeclared factorial design. Do not compare runs with different token budgets, data splits, or hardware and call the difference an architecture effect.

## 6. Required experiment matrix

### 6.1 Long-context backbone and communication

- B0: 40-layer dense baseline.
- B1: 60-layer dense baseline.
- B2: 80-layer dense baseline.
- C0: selected depth, full-resolution chunks, final latent fusion only.
- C1: same configuration with PICE exchange every 8 layers.
- C2: same configuration with PICE exchange every 4 layers.
- C3: every 2 layers only if C1/C2 establish a credible quality/resource reason.

Depth comparisons must report parameter count and compute, not just layer count. PICE comparisons must keep latent count, reducer, chunk schedule and all other settings fixed.

### 6.2 Sequence compression

- S0: 1x full-resolution control.
- S1: causal 2x HCCP.
- S2: causal 4x HCCP only after S1 passes.
- S3: 8x exploratory only after 2x/4x evidence supports it.

For each ratio report compressor cost, deep-trunk cost, training cost and inference cost separately. Do not assume training savings equal inference savings. Every target must be supervised exactly once, and no future source token may enter its conditioning representation.

### 6.3 Independent resource axes

Evaluate independently before combining:

- chunk microbatch sizes 1/2/4/8;
- activation checkpoint range/interval;
- BF16 versus FP32 reference and any supported FP8 path;
- fused SDPA and fused FFN/norm kernels;
- compilation/graph capture;
- tensor/pipeline/context parallelism;
- KV compression;
- structured sparsity and low-rank weights;
- activation quantization/compression.

A combined arm is eligible only after its component arms have passed correctness and have individual measurements. Unstructured sparsity is not a speedup unless the actual target kernel accelerates it.

## 7. Quality suite

Every long-context or compression candidate must be evaluated on held-out examples covering:

- exact numbers, dates, units, identifiers, symbols and rare strings;
- code syntax, code edits, stack traces and multi-file dependencies;
- JSON/schema validity and table row/column associations;
- negation, exception clauses, qualifiers and conflicting statements;
- cross-chunk dependencies at near, medium and maximum tested distances;
- document order, chronology, references and contradiction resolution;
- multiple similar distractors and evidence attribution to exact byte spans;
- multilingual and mixed-script content;
- short-context regression and ordinary dialogue/task completion;
- calibration, abstention and exact-source recall when latent evidence is insufficient.

Report per-category results and denominators. An aggregate score must not conceal a critical regression in code, numbers, JSON, negation or source attribution.

## 8. Resource suite

Measure on named hardware with warm-up and synchronization rules documented:

- valid source tokens/s and valid token-layer evaluations/s;
- padded token slots and padding waste;
- end-to-end p50/p95 latency at batch/concurrency levels;
- prefill/context-encoding time and decode time separately;
- peak CUDA allocated and reserved memory, host RAM and OOM frontier;
- HBM/interconnect traffic when observable;
- training step time, examples/s, valid tokens/s and optimizer memory;
- energy per valid token or per completed task where reliable;
- kernel count/launch overhead and achieved accelerator utilization as diagnostics, not the optimization objective.

Report inference and training separately. A utilization percentage without useful throughput and quality is not a success metric.

For memory, provide both measured peaks and analytical lower bounds. State whether each figure includes weights, activations, checkpoint inputs, optimizer state, temporary workspaces, fragmentation and communication buffers.

## 9. Statistical comparison and promotion

- Use matched seeds and paired per-seed deltas.
- Three seeds are a minimum engineering screen, not automatic evidence of a stable improvement.
- Use at least five seeds for promotion when variance is material or the measured effect is small; use more when confidence intervals remain too wide.
- Predeclare the primary quality metric, non-inferiority margin, primary resource metric and analysis before running the final comparison.
- Report mean, standard deviation, paired differences and confidence intervals. Use a paired test only when its assumptions and sample size are appropriate; do not infer significance from descriptive statistics.
- Keep all attempted runs, including failures and OOMs, in the report.

A candidate advances only if:
1. all correctness, causality, padding, source-integrity and request-isolation tests pass;
2. no critical exact-detail category regresses beyond its predeclared margin;
3. quality is improved or non-inferior under the predeclared analysis;
4. the end-to-end resource improvement is material on target hardware;
5. the result reproduces across seeds and a relevant workload range;
6. configuration switch, fallback and rollback are tested.

No single scalar score should automatically choose the architecture. Use a Pareto frontier over quality, latency, throughput, memory, training cost and energy, then document the trade-off selected by the user.

## 10. Review severity

- **P0:** correctness/security/causality failure, source loss, cross-request leakage, invalid comparison, or a claim that materially misrepresents what was executed.
- **P1:** likely quality or scalability defect, missing critical measurement, unbounded resource cost, unstable training/inference mismatch, or integration contract ambiguity.
- **P2:** optimization opportunity, documentation clarity, additional ablation or non-blocking instrumentation.

Every finding must include evidence path, exact commit, reproduction/test, impact, proposed correction and acceptance condition.

## 11. Decision record template

For each decision record:

- Decision ID and date.
- Question and options considered.
- Accepted option and rejected/deferred options.
- Evidence table with exact commits, CI outcomes, hardware, seeds and denominators.
- Known limitations and unresolved risks.
- Interfaces changed and compatibility plan.
- Rollback/fallback.
- Owner and next review trigger.

The user is the final architecture decision authority. A route author cannot self-approve a disputed architecture by merging their own proposal.

## 12. Current application to ADGI

At the time this protocol is written:

- PR #71 is an executable research baseline for lossless intake and full-resolution chunked context computation, but target-accelerator performance and language-quality claims remain unmeasured.
- PR #72 is HCCP-0 standalone compressor research; it is not connected to the training CLI and has no demonstrated training or quality gain.
- PR #74 is ChatGPT's independent proposal; it is not an accepted ADR.
- Competing independent proposals and consolidated reviews remain outstanding.

The next decision should be made from exact-head code review plus the common experiment matrix, not from PR age, commit count or implementation volume.
