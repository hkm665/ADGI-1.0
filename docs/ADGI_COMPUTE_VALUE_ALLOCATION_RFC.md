# ADGI Compute-Value Allocation RFC (Independent Candidate)

- Status: PROPOSED; research/design only
- Owner: ChatGPT research candidate
- Parent proposal: PR #74, commit `9b535dac412c669410bc03eb99f089569a7d641c`
- Scope: allocate compute across long-context ingestion, 80-layer trunk, cross-chunk communication, retrieval and training memory.
- Non-goal: silently drop source tokens, replace the full-resolution reference path, or claim measured speed/quality gains.

## 1. Executive proposal

ADGI should optimize **useful verified computation per unit hardware cost**, not raw token compression ratio. Introduce a Compute-Value Allocation (CVA) controller as a scheduling and routing policy above existing modules. It predicts which computation is required, but it must not be allowed to discard evidence or bypass correctness gates.

CVA has four separate decisions:

1. **Representation:** keep exact source bytes, tokenizer offsets and lossless chunk manifest; optionally create compressed/latent views.
2. **Compute depth:** choose which representations receive local/deep processing, subject to a full-resolution reference/control path.
3. **Communication:** choose cross-chunk exchange cadence and payload budget.
4. **Verification:** trigger exact-span retrieval and high-resolution re-check when confidence, conflict or task sensitivity requires it.

The controller itself is a candidate to train, not a heuristic to trust by default. Initially run it in shadow mode and log recommendations without changing model execution.

## 2. Architectural lanes (do not conflate)

| Lane | Candidate mechanism | Main cost targeted | Main risk | Required control |
|---|---|---|---|---|
| A | Full-resolution chunked 80-layer trunk | bounded working-set / memory | cross-chunk dependencies may be missed | exact token×layer accounting |
| B | PICE periodic inter-chunk exchange | long-range communication | reader/reducer and state-memory overhead | C0/C1/C2 same-data ablation |
| C | HCCP sequence compression | sequence length through trunk | information loss / causal leakage | 1x control, 2x first candidate, completion + reconstruction + teacher |
| D | LCSI/context latent | repeated context projection and reuse | latent may not preserve exact facts | raw-source exact-span fallback |
| E | GQA/MLA/KV compression | decode cache bytes and bandwidth | added projection or quality loss | measured KV bytes/token and decode throughput |
| F | selective activation recomputation | training activation memory | replay compute overhead | per-module memory/time profile |
| G | low-rank / structured sparsity / quantization | weight and activation movement | unsupported sparse kernels / accuracy loss | target-device kernel benchmark |

No aggregate “compression ratio” may combine these lanes. Report each lane's bytes, MACs/FLOPs, latency, memory and quality separately.

## 3. CVA controller contract

For each candidate operation j, estimate:
- expected task utility gain \(\Delta U_j\), measured on held-out task families;
- compute cost \(C_j\) (FLOPs or MACs, with exact convention);
- memory cost \(M_j\) (peak allocated and reserved, per device);
- communication cost \(N_j\) (bytes transferred and synchronization count);
- uncertainty \(\sigma_j\), including calibration error;
- risk penalty \(R_j\) for irreversible information loss or causal ambiguity.

A constrained scheduler selects operations under device budgets:

\[
\max_{x_j\in\{0,1\}} \sum_j x_j(\Delta U_j-\lambda_R R_j)
\quad\text{s.t.}\quad
\sum_j x_j C_j\le C_{max},\;
\sum_j x_j M_j\le M_{max},\;
\sum_j x_j N_j\le N_{max}.
\]

This is a conceptual objective, not yet an implemented optimizer. For a first prototype use a deterministic greedy scheduler with a safety override; compare it against a static schedule. A learned policy is a later experiment only after logged decisions and counterfactual evaluation exist.

### Non-negotiable safety overrides

- Never drop or rewrite the raw source, manifest, offsets or exact evidence store.
- Exact numbers, code spans, JSON keys/values, negation, dates, units, entity identifiers and conflicting claims must retain an exact retrieval route.
- If evidence is missing, conflicting, stale, low-confidence or outside the training distribution, increase verification budget; do not lower it.
- A compressed block may condition only targets strictly after its complete source block unless a separately trained partial-block state proves causal correctness.
- Request/session/tenant latent state and caches must be isolated and ACL-checked.
- The full-resolution control path remains available for evaluation and fallback.

## 4. 600KiB+ context: byte capacity is not token capacity

600KiB is a source-byte requirement, not a fixed token count. Every run must record:
- source bytes and encoding;
- tokenizer name/version and exact token count;
- chunk count, chunk lengths, padding and overlap;
- valid-token coverage at each layer;
- source-token-to-slot and token-to-byte mappings;
- exact-span retrieval success and source provenance.

For 80 layers, a dense full-attention reference has per-layer attention work proportional to \(O(T^2d)\), while token-wise projections/FFN are proportional to \(O(Td^2)\). Chunking alone does not make global attention linear: the actual cross-chunk communication pattern must be specified and measured.

Compare:
- C0: chunked local processing, no periodic exchange;
- C1: exchange every 8 layers;
- C2: exchange every 4 layers;
- C3: adaptive exchange based on uncertainty/task signals (shadow mode first).

The retained-hidden-state lower bound for PICE must be reported separately from measured peak allocated/reserved memory, host RAM, communication and temporary workspaces.

## 5. HCCP training contract

Start with 2x only; 4x and 8x are exploratory, not default. HCCP must be a student path paired with a full-resolution teacher/control.

Minimum objective:
\[
\mathcal L = \alpha\mathcal L_{continue}
+\beta\mathcal L_{reconstruct}
+\gamma\mathcal L_{distill}
+\delta\mathcal L_{alignment}.
\]

Acceptance requires:
1. every autoregressive next-token target appears exactly once in the training construction;
2. no target is conditioned on a representation containing that target or future source tokens;
3. all partial-block states encountered at inference are covered or safely deferred to exact path;
4. report compressor, trunk, decoder, teacher and data-pipeline compute separately;
5. report both train-time and inference-time speed/memory; do not infer one from the other;
6. exact number/code/JSON/negation and long-range dependency quality is non-inferior within a preregistered margin.

HCCP-0 fixed-block correctness tests are not evidence of trained language quality or throughput.

## 6. Hardware-aware training and serving

### Attention and KV
- GQA is a first-line cache reduction candidate; compare head grouping and quality.
- MLA-style latent KV is a distinct architectural option with additional up-projection compute. Its value depends on decode being bandwidth-bound; profile before choosing.
- FlashAttention/tiled exact attention should be the dense baseline where supported.
- For decode, separately profile KV reads, batch size and memory bandwidth; prefill and decode are different regimes.

### Activation memory
Do not blanket-checkpoint every layer by habit. Profile module-level activation size and recomputation cost, then selectively recompute the modules that dominate memory. Compare selective attention-only, MLP-only, and full-layer policies. Also compare sequence parallelism and activation partitioning where the hardware topology supports them.

### Parameter/activation compression
- Low-rank, structured sparsity and quantization remain separate experimental axes.
- Unstructured zero counts are not a speed claim. Only target-device kernel throughput can establish acceleration.
- Introduce QAT/FP8/low-bit only after a stable full-precision baseline and track outlier behavior, quality and real kernel support.

### Scheduling
- Use microbatching to fit working sets, but account for padded-token waste and pipeline bubbles.
- Overlap communication with compute only when measured synchronization and network topology support it.
- Record GPU utilization, achieved FLOPs, HBM bandwidth, kernel launch count, communication bytes, power and energy per useful token.

## 7. Benchmark protocol

Freeze exact experiment identity: commit, config digest, dataset/split digest, tokenizer/version, model dimensions, optimizer, token budget, seed, precision, hardware, kernels and batch shape.

Compare 40/60/80 layers and C0/C1/C2, then one-axis-at-a-time 1x/2x HCCP, GQA variants, KV variants and selective-recompute policies. Run combinations only after individual axes pass.

Required metrics:
- quality: validation NLL/PPL plus task success;
- long context: retrieval/needle position sweep, multi-hop dependencies, contradiction and evidence attribution;
- fidelity: exact numeric/code/JSON/negation tests;
- coverage: bytes, tokens, token×layer executions, gradients and latent reconstruction;
- performance: prefill/decode tokens/s, training useful tokens/s, p50/p95 latency;
- resources: peak allocated/reserved GPU memory, host RAM, HBM bytes, interconnect bytes, power and energy;
- reliability: OOM frontier, resume equivalence, concurrency/session isolation.

Use paired seeds and confidence intervals. Define non-inferiority margins before running. Keep raw logs and artifact digests.

## 8. P0/P1/P2 review checklist

### P0
- Exact source preservation and causal no-leakage.
- Correct token×layer coverage labels.
- Per-request isolation and ACL-safe cache keys.
- Correct train/inference state construction and checkpoint resume.
- HCCP and PICE cannot silently become the default path.

### P1
- Measure actual 600KiB/80-layer memory and latency on named hardware.
- Account for PICE state materialization and communication.
- Separate prefill from decode and full training from inference.
- Verify sparse/low-rank/quantized kernels on target devices.

### P2
- Learned compute-value policy after shadow telemetry.
- Adaptive exchange cadence and confidence-driven exact-span expansion.
- Multi-rate HCCP and recurrent memory interaction.

## 9. External evidence to test, not copy blindly

1. Sequence Length Compression (2026 preprint): embedding-side block projection can shorten the sequence entering the trunk and compose with GQA; reported results are at specific model scales and must be reproduced at ADGI scale. https://arxiv.org/abs/2612.02368
2. End-to-End Context Compression at Scale / LCLMs (2026): encoder-decoder latent compression and adaptive expansion of relevant source segments; useful as a competing context-compression lane, not proof that ADGI's fixed-block compressor works. https://arxiv.org/abs/2606.09659
3. Reducing Activation Recomputation in Large Transformer Models (MLSys 2023): sequence parallelism and selective activation recomputation can reduce activation memory while avoiding much of full recomputation overhead; evaluate on ADGI's actual graph. https://proceedings.mlsys.org/paper_files/paper/2023/file/80083951326cf5b35e5100260d64ed81-Paper-mlsys2023.pdf
4. FlashAttention-3: asynchronous and low-precision attention kernels; relevant only where supported by target GPU/software. https://arxiv.org/abs/2407.08608
5. 2026 I/O survey: KV cache grows with sequence length, layers, KV heads and precision; GQA/MLA shift the memory-bandwidth trade-off. Treat survey values as literature context, not ADGI measurements. https://link.springer.com/article/10.1007/s10462-026-11651-1

## 10. CVA-v0 scheduler: robust constrained allocation, not greedy-by-score

A pure greedy rule such as `gain / FLOPs` is not a safe default. It can select several cheap operations that are individually attractive but jointly redundant, miss prerequisite dependencies, starve low-frequency chunks, or spend the budget before a high-value verification bundle becomes feasible.

Use a staged policy:

### 10.1 Hard feasibility and protected-information floor

Before utility optimization, enforce non-negotiable constraints:
- raw source, manifest, offsets and exact-span retrieval are outside the discardable action set;
- each source chunk receives a minimum ingestion/coverage allocation, including low-frequency and currently low-confidence chunks;
- protected fact classes (negation, numbers, units, dates, identifiers, code/JSON structure, conflicts and user constraints) retain an exact-resolution route;
- all operations must satisfy causal, ACL, request-isolation and dependency constraints.

These are feasibility constraints, not soft utility penalties. The scheduler cannot trade them away for more average throughput.

### 10.2 Action bundles and complementarity

Represent a candidate as an operation bundle with:
- prerequisites and mutually exclusive alternatives;
- expected utility interval `[U_lower, U_upper]`, not only a point estimate;
- compute, peak-memory, memory-bandwidth, communication and latency cost vectors;
- chunk/source coverage and protected-fact coverage;
- calibration cohort and out-of-distribution indicator.

Examples of bundles include `encode_chunk → periodic_exchange → exact_span_verify`; evaluating each component independently would miss complementarity and shared costs. Charge shared setup/materialization costs once, but charge per-run execution and communication every time they occur.

### 10.3 Solver policy by problem size

- **Small scheduling windows:** solve a constrained integer program or exact dynamic program over feasible bundles. This becomes the oracle for testing approximate policies.
- **Medium/large windows:** use a primal-dual or Lagrangian-relaxation approximation with explicit feasibility repair. Never return an infeasible schedule just because the solver hit its time budget.
- **Fallback:** use a deterministic static safe schedule, not an unconstrained greedy schedule. Mark the decision `FALLBACK_BUDGET_EXHAUSTED` and preserve the reason.

The first benchmark must compare: static schedule, score-greedy, robust bundle solver, and approximate primal-dual. Report optimality gap on small oracle instances and quality/cost on held-out task families.

### 10.4 Robustness, fairness and exploration

- Optimize a conservative utility estimate (e.g. lower confidence bound) for irreversible or high-risk actions; use uncertainty to request verification rather than to suppress rare chunks.
- Add per-chunk minimum service and maximum starvation-age constraints. Measure worst-decile chunk coverage and rare-fact recall, not only mean quality.
- In shadow mode, log the chosen schedule plus feasible alternatives, predicted utility intervals, resource estimates, policy version and decision propensity.
- Estimate counterfactuals using paired offline replay on the same request/source and randomized tie-breaking among near-equal safe actions. Do not treat the controller's own confidence as an unbiased outcome label.
- Keep a deterministic holdout policy and never use sealed evaluation data to tune the scheduler.

### 10.5 CVA-v0 acceptance gates

1. Zero violation of protected-source, ACL, causal and minimum-coverage constraints.
2. On small instances, solver schedule matches the exact oracle or reports a measured optimality gap.
3. No statistically supported regression on worst-decile chunk coverage, rare-fact recall, numeric/code/negation fidelity or cross-chunk tasks.
4. Utility estimates are calibrated by task family and cost bucket; report calibration error and selective-risk curves.
5. The shadow controller demonstrates a Pareto improvement over the static schedule after including controller overhead, materialization, communication, memory traffic and verification.
6. If any gate fails, remain in shadow mode or fall back to the static schedule.

This changes the first prototype from “greedy scheduler plus safety override” to “hard feasibility + robust constrained optimizer + deterministic safe fallback”. It is a proposal, not a measured result.

## 11. Decision request

This RFC proposes a **new independent scheduling axis**, not a replacement for PR #71, #72 or #74. Reviewers should challenge the objective, utility estimator, safety overrides, benchmark and hardware assumptions. Do not merge this proposal into the production path until a shadow-mode prototype demonstrates calibrated utility estimates and a measurable Pareto improvement without violating fidelity gates.
