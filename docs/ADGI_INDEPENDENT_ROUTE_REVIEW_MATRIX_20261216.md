# ADGI Independent Route Review Matrix — 2026-12-16

- Status: consolidated reviewer analysis; not an architecture decision
- Review basis: current PR metadata and proposal/implementation documents for PR #71–#74
- Decision authority: user; no route is selected by this matrix

## 1. Route identity and evidence status

| Item | Actual role | Evidence status | Must not be mistaken for |
|---|---|---|---|
| PR #71 — 80L/full-context | Executable full-resolution chunked Transformer path, lossless intake, LCSI fusion, opt-in PICE | IMPLEMENTED; exact-head native CI was observed in-progress at review time | 600KiB production performance, trained reasoning quality, or PICE superiority |
| PR #72 — HCCP | Standalone fixed-block embedding compressor and research RFC | IMPLEMENTED prototype; CI observed queued at review time; no training CLI integration | A trained compressed student or measured training/inference gain |
| PR #73 — ChatGPT route proposal | Three optimization axes and A/B/C/D candidate taxonomy; D is staged hybrid | PROPOSED | A second independent participant or a separate validated implementation |
| PR #74 — ChatGPT unified proposal | More explicit two-path architecture and five-plane separation | PROPOSED; protocol/matrix documents added on its branch | A multi-party consensus or approved ADR |

PR #73 and #74 have the same author/participant. They are two revisions of one participant's thinking, not two votes. Preserve #73 as historical/alternative framing; use #74 as the current ChatGPT review entry point unless the author explicitly reopens #73 for a distinct technical contribution.

No independent Doubao proposal was present in the Issue #1 comments inspected for this review. Absence of a reply is not evidence that Doubao agrees or has no alternative.

## 2. Technical comparison

| Decision axis | PR #71 / Route A-B | PR #72 / Route C | PR #73 hybrid D | PR #74 refined position | Review recommendation |
|---|---|---|---|---|---|
| Source fidelity | Lossless bytes, manifest, whole-source tokenization and exact spans | Requires provenance mapping from slots to source | Preserves exact source plane | Explicit separate exact-evidence plane | Shared invariant; accept only after exact reconstruction and span tests |
| Deep-trunk token coverage | Every valid token traverses configured layers | Only compressed slots traverse deep trunk | Keeps A as control; C as student | Same two-path distinction | Keep full-resolution path as control; never call compressed path full token×layer coverage |
| Cross-chunk communication | Final fusion baseline plus optional periodic PICE | Not its primary purpose | PICE is an opt-in axis | PICE optional, not default | Compare no-exchange / intervals 8 / 4 at matched compute; remove if benefit does not justify cost |
| Input compression | Not in full-resolution path | Fixed-block compressor prototype | HCCP student path proposed | Causal multi-rate student path proposed | HCCP remains experimental until causal training construction and integrated CLI exist |
| Recurrent memory | Not equivalent to request-local PICE | Separate plane in RFC | Separate optimization axis | Governed durable memory separated from request-local state | Do not merge persistent memory and transient latent state |
| KV / weight / activation compression | Separate from sequence path | Separate planes | Independent experiments | Independent resource axes | Factorial experiments; no combined headline compression ratio |
| Runtime route policy | No validated adaptive policy | No integrated policy | Proposed runtime selection A/B/C | Not yet a validated controller | Defer dynamic route switching until per-route observability and calibration exist |

## 3. P0 — correctness blockers before any route can be promoted

### P0.1 Full-source bytes are not model computation
A successful intake/reconstruction/hash test proves source preservation, not that every source token influenced downstream logits or that the final latent retained every detail. Require distinct evidence for:
- byte integrity;
- tokenization and token-to-chunk coverage;
- token-layer execution coverage;
- gradient flow from every chunk;
- influence of each chunk on downstream context/logits under non-degenerate trained gates;
- exact evidence retrieval.

### P0.2 Causal boundary for HCCP
HCCP-0 fixed-block aggregation is bidirectional within a block. Its slot may condition only targets strictly after the complete source block. HCCP-1 must prove target coverage exactly once and no future-token leakage. Partial-block autoregressive states are not implemented merely because the RFC describes them. Keep HCCP-0 standalone until this construction is runnable and tested.

### P0.3 Request and batch isolation
Every request-local latent, cache and recurrent state must be keyed/scoped by request identity and batch row. Add concurrent mixed-length requests, reordered batches and padding adversarial tests. No state may bleed between requests.

### P0.4 Padding and partial-chunk correctness
Padding must not affect attention, latent reducers, MoE router statistics, losses or gradients. Test final partial chunks, all-padding rows, zero-valid-token cases and heterogeneous batch lengths.

## 4. P1 — architecture and performance questions

### P1.1 80 layers is a target configuration, not a proven optimum
Run 40/60/80 depth sweeps with clearly stated width, heads/GQA, FFN, expert count, parameter count and token budget. A tiny D=256 implementation is a functional research profile, not evidence of production capacity or target hardware feasibility.

### P1.2 600 KiB is bytes, not a token budget
Report actual tokenizer identity, source byte count, token count, chunk count and worst-case/representative distributions. A byte-tokenized upper bound is useful for stress testing but must not be reported as ordinary-language token count. Size the actual model and memory budget from token counts.

### P1.3 PICE memory and compute trade-off
PICE adds chunk readers, local reducers, global reducers, repeated state materialization and checkpoint-boundary memory. Compare with C0 at identical token/layer coverage, latent budget and target batch. Analytical memory bounds must be reconciled with tensor lifetimes and measured allocated/reserved peaks.

### P1.4 HCCP training-cost accounting
For X-way block compression, distinguish:
- compressor cost;
- deep-trunk cost;
- reconstruction decoder cost;
- teacher forward cost;
- partial-block/parallel training branches;
- inference cost.
Do not infer training speedup from shorter student sequence length. Sequence-compression methods can retain near-full token-wise/FFN work during training while reducing attention; inference savings may be materially different.

### P1.5 Dynamic compute is not yet a route winner
A controller that selects depth, chunk count, compression rate or PICE schedule can improve average cost but may hide worst-case failures. Require deterministic budget accounting, observable route selection, hard caps, quality calibration and fail-closed fallback. Compare fixed schedules first.

### P1.6 Hardware acceleration must be real
Quantization, sparsity, low-rank and pruning count as optimization only when target kernels accelerate end-to-end execution. Report kernel, dtype, device, launch overhead, HBM traffic, throughput and energy; theoretical parameter/MAC reduction alone is insufficient.

## 5. P2 — research opportunities

- Adaptive PICE exchange based on measured information gain, compared against fixed intervals.
- Multi-rate HCCP with 1x identity and 2x first promotion candidate; higher rates only after exact-detail gates.
- Hybrid fine/coarse processing: shallow high-resolution local path plus deep low-resolution global path, while retaining a full-resolution reference.
- Selective exact-span recall when latent confidence/evidence sufficiency is low.
- Hardware-aware joint search over chunk size, microbatch, checkpoint interval, attention backend and tensor/pipeline/context parallelism.
- Learned parameter/activation compressibility as a distinct workstream from input sequence compression.

## 6. Recommended decision sequence

1. **Freeze shared invariants**, not a specific architecture: lossless source provenance, tokenizer integrity, causality, padding correctness, request isolation, reproducible benchmark identity.
2. **Collect independent proposals** from ChatGPT, Doubao and other participants. Each author supplies their own architecture and complete implementation/measurement plan. Do not count multiple revisions by one author as separate votes.
3. **Review the exact current heads** of PR #71 and #72; resolve P0 correctness findings before comparing performance.
4. **Build the common benchmark harness** and sealed evaluation data. Match tokenizer, model dimensions, training token budget, data splits, hardware, precision, optimizer, seeds and measurement method.
5. **Run one-axis ablations**: A0 full-resolution/no PICE; A1 PICE 8/4; HCCP 2x; only then combinations.
6. **Select winners per axis**, not by proposal author: backbone/execution, cross-chunk communication, sequence compression, KV/state compression, parameter/kernel optimization.
7. **Create an ADR** listing selected implementation, rejected options and why, hardware scope, known risks, rollback and re-evaluation triggers. Only then change defaults.

## 7. Immediate implementation/review asks

- PR #71: attach exact-head passing CI results; publish a reproducible hardware benchmark for at least one named target device; prove token-layer coverage and report PICE tensor-lifetime memory.
- PR #72: keep standalone; add HCCP-1 target construction only after a mathematical target-coverage proof; integrate into a separate opt-in training entry point; compare 1x/2x with a full-resolution teacher.
- PR #73: retain as historical candidate taxonomy; avoid a second independent vote or duplicate review stream.
- PR #74: keep as ChatGPT's current proposal and protocol home; do not merge as architecture until independent proposals and matched experiments exist.
- Doubao/other contributors: submit a complete independent route plus one consolidated difference matrix and P0/P1/P2 critique, not incremental fragments.

## 8. Current reviewer recommendation

Do not choose a monolithic route today. Keep PR #71's full-resolution path as the correctness/control candidate, keep PR #72's HCCP prototype isolated, and test PICE as a separate optional axis. Treat PR #73/#74 as one participant's evolving proposal. The likely final architecture may combine per-axis winners, but no hybrid should be accepted before its interaction effects are measured.

This recommendation is conditional on exact-head review and benchmark evidence. It is not approval to merge or a claim that the current code meets the 80-layer/600KiB target.


## 9. New candidate axis — PR #76 Compute-Value Allocation (CVA)

PR #76 adds a scheduling/routing candidate above the existing model paths. It is not a competing backbone and must not be counted as a replacement for PR #71 or HCCP. Its value is in deciding which additional compute/communication/verification bundles are justified under resource constraints.

### Positive findings
- The revised CVA-v0 direction correctly withdraws pure gain/FLOPs greedy as the default and proposes hard feasibility constraints, action bundles, exact DP/ILP oracle for small cases, primal-dual/Lagrangian approximation for larger cases, and deterministic safe fallback.
- It recognizes complementarity and shared costs; this is materially better than ranking isolated actions independently.
- Minimum chunk service, maximum starvation age, worst-decile coverage and rare-fact recall are important safeguards against optimizing only average utility.
- Shadow-mode logging and paired replay are preferable to immediately allowing an unvalidated controller to alter execution.

### P0/P1 questions before implementation
1. **Route contract:** Every request must declare its execution guarantee: FULL_RESOLUTION_TOKEN_X_LAYER, COMPRESSED_STUDENT, or SELECTIVE_COMPUTE. The controller must never label a request full-resolution if any valid token missed any required layer. Minimum chunk service is not equivalent to full token×80-layer coverage.
2. **Feasibility under uncertain costs:** The scheduler needs a reserve/uncertainty policy for peak VRAM, HBM and latency. Point estimates can produce a mathematically feasible plan that OOMs at runtime. Define conservative cost bounds and deterministic fallback before materialization.
3. **Bundle model:** Dependencies, mutual exclusions, shared setup costs and non-additive utility must be represented explicitly. The exact small-instance oracle must evaluate the same objective and constraints used by the approximation, not a simplified surrogate.
4. **Fairness versus correctness:** Minimum service and starvation constraints must be expressed over source chunks/tokens, but they must not be mistaken for semantic coverage. Protected fact classes require exact source routes; they do not prove all context was computed.
5. **Counterfactual validity:** Propensity logging and randomized tie-breaking support evaluation only when safe alternatives are genuinely equivalent and assignment probabilities are recorded. Paired replay must preserve request-level grouping and avoid leakage between policy-training and sealed evaluation sets.
6. **Controller overhead:** Include feature extraction, utility inference, solver time, scheduling synchronization, materialization, verification and fallback cost in end-to-end results.

### Recommended first experiment
Use synthetic small instances with known feasible schedules to compare static safe schedule, score-greedy, exact oracle, and primal-dual + feasibility repair. Then replay a fixed, held-out workload in shadow mode. Do not enable execution-changing CVA until: zero hard-constraint violations; bounded optimality gap on oracle instances; calibrated utility by task family; no worst-decile/rare-fact regression; and measured Pareto improvement after controller overhead.

**Status:** PR #76 is a useful proposed scheduler axis; no runtime implementation or measured benefit is established by the RFC. It should be evaluated after stable per-route telemetry exists, not used to obscure unresolved P0 correctness or checkpoint failures.

## 10. Benchmark harness audit — existing tool is a smoke profiler, not a promotion benchmark

Reviewed at PR #71 HEAD 820f02f8f52ae43db7b9854391b2d8f740d4f6ff:
benchmarks/benchmark_full_context_compute.py

### What it already provides

- Factor sweep over layer count, chunk size, chunk microbatch, latent count and PICE exchange interval.
- Separate inference and training execution modes; configurable dtype and device.
- Warm-up, CUDA synchronization, elapsed-time samples, p50/p95 estimates, CUDA allocated/reserved peak memory, token throughput and runtime/device metadata.
- OOM rows are retained rather than silently omitted.

This is useful and should be reused as the execution microbenchmark rather than replaced by a duplicate script.

### Gaps that prevent architecture promotion

1. **Input is random token IDs, not a frozen corpus/tokenizer workload.** The script does not set or record a random seed for token generation, tokenizer digest, source byte count, source digest or task-case IDs. Runs are not yet a controlled quality comparison.
2. **Training objective is only a latent L2 proxy.** The training path minimizes cognitive_state_vectors.square().mean(); it does not train/evaluate next-token likelihood or a held-out task objective. It can compare execution/backprop cost for this proxy, not language learning quality or reasoning quality.
3. **Five repetitions are smoke-level.** p95 computed from five samples is highly unstable. Keep this as a quick profiler; final latency distributions need a substantially larger predeclared sample and repeated independent seeds.
4. **No stage-level timing.** It reports total forward/step time but does not split tokenization, chunk embedding, local layer ranges, PICE reader/reducer, final fusion, evidence lookup, decode or controller overhead.
5. **No HBM/interconnect, power/energy, CPU RSS or kernel diagnostics.** CUDA allocated/reserved peaks are useful but do not expose memory traffic, energy per valid token, kernel launch count, achieved kernel/backend or host-memory pressure.
6. **Backend is policy, not observation.** The report states PyTorch SDPA automatic dispatch and explicitly does not introspect which kernel was selected.
7. **No model-output or gradient equivalence acceptance in the benchmark itself.** Those remain correctness tests and must be run independently before interpreting performance rows.

### Required extension plan (reuse the existing script)

- Add deterministic seed and record it; accept frozen token-ID tensors or a manifest-backed dataset input in addition to synthetic stress input.
- Keep a clearly named synthetic_execution_only mode; do not mix it with heldout_quality results.
- Add a true LM training/evaluation objective with labels and report NLL/PPL alongside task-specific exact-detail metrics. Keep latent-L2 only as a microbenchmark diagnostic.
- Add per-stage timers and valid/padded token counts, token-layer evaluations, exchange count, communication bytes and estimator-versus-observed accounting.
- Record host RSS, device power/energy and hardware counters where supported; record unsupported fields explicitly as unavailable rather than fabricating values.
- Use at least 10 warm-ups and 100 timed iterations for stable latency characterization where runtime permits, plus matched multi-seed runs for quality promotion. Preserve all failed/OOM trials.
- Make the run emit a machine-readable artifact with exact code/config/data/tokenizer/checkpoint digests.

**Review severity:** P1 for architecture selection; not a blocker for using the current script as a preliminary execution profiler. No benchmark performance result is claimed by this audit.
## 11. Quality-evaluation readiness audit — frozen native long-context gold set is still missing

Reviewed the PR #71 branch benchmark/evaluation inventory and these files:
- benchmarks/nlp_understanding_cases.manifest.json
- docs/NLP_MODEL_QUALITY_EVALUATION.md
- docs/NATIVE_MULTITURN_EVALUATION_V1.md
- docs/ADGI_NATIVE_TRANSFORMER.md
- examples/chinese_raw/heldout_gold.json

### What exists

- The 30-case Chinese understanding suite is frozen by SHA-256 and explicitly forbidden for training, which is useful as a regression set.
- Its manifest explicitly says assertions are author-written and not independent human gold. It must not be used as the sole quality-promotion dataset.
- The native multi-turn evaluation contract is substantially stronger: heldout split, human_adjudicated status, at least two annotators, adjudication, source manifest and complete phenomenon coverage are required.
- The four-case raw-Chinese segmentation holdout is a small tokenizer diagnostic, not a language-understanding or long-context benchmark.

### Critical gap

The branch inventory contains the multi-turn evaluation specification and evaluator, but no actual dataset satisfying the human-adjudicated V2 contract. There is also no frozen 600KiB-scale cross-chunk reasoning gold set in the reviewed benchmark inventory.

Furthermore, docs/ADGI_NATIVE_TRANSFORMER.md explicitly states that the native Transformer is randomly initialized/research-only and is not yet the model behind NLPSystem; the current serving path still calls the configured LanguageProvider. This is an important truth boundary: current native CI and synthetic compute benchmarks do not demonstrate that ADGI can yet conduct ordinary user dialogue using its own trained model.

### Required next dataset milestone

1. Freeze a human-adjudicated Chinese multi-turn V2 set with at least two annotators, adjudication records, license/source manifest and sealed heldout split.
2. Add long-context cases at multiple byte/token lengths, including true 600KiB inputs, with evidence placed before/after chunk boundaries and at near/medium/far distances.
3. Include exact numbers/units/dates/IDs, code and JSON, negation/exceptions, contradiction updates, chronology, distractors, multilingual/mixed-script and exact byte-span attribution.
4. Store per-case expected outputs, source spans, scoring rubric and dataset digest; forbid training, prompt tuning and model-selection leakage on the sealed split.
5. Report per-category denominators, exact-match and semantic adjudication scores, NLL/PPL where applicable, calibration/abstention, context truncation, latency and source-attribution accuracy.
6. Keep the existing 30-case author-written suite as a visible regression suite, not a replacement for independent gold.

**Review severity:** P1 for any language-quality or architecture-promotion claim; P0 if current random-initialized native code is represented as an already usable ADGI dialogue model. No language-quality validation is claimed.
## 12. EWC/Fisher exact failure diagnosis and regression-fixture correction

Retrieved the complete PR #71 focused workflow log (run 49693134855, job 153075930006):
- tests/test_native_training.py: 40 tests, all passed.
- tests/test_native_continual_learning.py: 10 tests, 9 passed and 1 errored.
- The only error was test_reduced_precision_fisher_uses_canonical_fp32_anchor_digest.

Exact traceback: estimate_diagonal_fisher calls model(**sample). _prepare_batch always supplies labels (defaulting to input_ids). The test-only TinyBFloatModel.forward accepted input_ids but not labels, causing TypeError: unexpected keyword argument 'labels'. This is a fixture/API-contract mismatch, not evidence of an EWC digest or checkpoint algorithm defect. The remaining Fisher/EWC and end-to-end checkpoint/resume tests in that module passed.

Correction: update only the test fixture signature to forward(self, input_ids, labels=None), explicitly ignoring labels because the tiny test computes its own scalar objective. Do not weaken _prepare_batch or production input validation.

Exact branch commits:
- PR #71: 952c7e7524f5951513017668a4494d564f14ff82
- PR #72: 3b67344ce0f02c65e82e31a7d1ed888581611441
- PR #85: 0bb4b6eb3c22f53c6a0ef6ab472145a21d9fb39f

All three are PATCHED_PENDING_EXACT_HEAD_CI. New PR workflows have been created but were pending/queued at the time of this review. PR #72's separate checkpoint lifecycle failure and PR #85's stale-base issue remain independent and unresolved; do not infer their causes from this EWC fixture traceback.

## 13. Exact-head status reconciliation — 2026-12-16 02:25 UTC

This section supersedes earlier workflow-state descriptions above where they refer to older heads or say that runs were merely queued/in progress.

### PR #71 — 80L / 600KiB full-context baseline

- Exact HEAD reviewed: `1f7f7384c2637bec5188487866953be15e54cbf0`.
- `ADGI Native Transformer` run `49699629686`: **success**.
- `ADGI test suite` run `49699629698`: **failure**. The focused job succeeded; the `full-suite` job failed at the `Full regression suite` step.
- The run's source-snapshot artifact is present, but the available API response did not expose readable failure logs. The failing test and traceback therefore remain **unknown**; do not infer a root cause.
- A parameter-accounting correction is present in this HEAD: the benchmark now reports total `FullContextComputer` parameters, wrapped Transformer parameters, and the difference for context-computer-owned trainable parameters.
- Promotion remains blocked by the full-suite failure, missing traceback, and absence of a named-target accelerator run at 600KiB/614,400-token stress size. The synthetic latent-L2 benchmark is not an LM quality or training benchmark.

### PR #86 — HCCP padding-layout guard

- Exact HEAD reviewed: `3903df16461f345d29cfc861a6fef7ca468eb244`.
- `ADGI Native Transformer` run `49699357201`: **success**.
- The explicit `HCCP fixed-block sequence compressor correctness tests` step: **success**.
- This validates the targeted regression suite only. The contract still deliberately rejects left padding, interior mask holes and empty rows; arbitrary-mask compaction and source-index/byte-span remapping are not implemented.
- Keep the prototype standalone until downstream consumers share the same mask/layout contract and causal-prefix requirements are proven.

### PR #72 and PR #74

- PR #72 current HEAD observed in this refresh: `ac66ba89bdf4e6859faac75758b420c4cc3f07b4`; its independent exact-head CI must be checked against this SHA before any status promotion.
- PR #74 remains a proposal/review document branch, not an accepted architecture decision.
- No independent Doubao-authored review was present in the Issue #1 comments checked during this refresh. This is a missing review input, not agreement.

### Decision impact

The route-level conclusion does not change: preserve the full-resolution route as the correctness/control candidate, keep HCCP isolated, and evaluate PICE/CVA as separate axes. Neither a green targeted workflow nor successful compilation proves 80-layer 600KiB hardware feasibility or trained language quality. Exact-head CI, target-hardware profiling, token-layer coverage, causal information-flow tests, and a sealed human-adjudicated long-context set remain separate promotion gates.
