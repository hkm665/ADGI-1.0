# Dynamic-capacity vs fixed-capacity learning experiment protocol

**Status:** pre-registered research design only; no training result is claimed.

## 1. Question and falsifiable hypothesis

At the same maximum shared FFN representation width and the same average active capacity per valid token, does learned position-dependent capacity allocation improve held-out language-model quality or learning efficiency over one fixed capacity used at every token?

Null hypothesis: after matching average active capacity, data, optimization exposure, and total compute accounting, dynamic allocation has no reproducible quality gain large enough to justify router and execution overhead.

A positive result must replicate across paired seeds and beat both a fixed-capacity learned-basis baseline and a shuffled-allocation control. Beating only a full-width dense model is insufficient.

## 2. Scope: isolate FFN first

Keep embeddings, attention, residual width, positional encoding, and output head unchanged across all arms. Apply the experiment only to the FFN branch. This avoids confounding the result with changes to attention head dimensions, RoPE, KV cache, residual width, and output projection.

Use one shared learned projection basis with maximum latent FFN representation width R. The normalized hidden state is projected into this shared basis, selected active coordinates are transformed, and the result is projected back into the unchanged residual width. All arms share the same maximum basis parameterization.

This tests position-dependent active capacity inside a shared FFN representation. It does not claim that the complete Transformer has variable d_model.

## 3. Experimental arms

| Arm | Capacity policy | Purpose |
|---|---|---|
| A0 | Full R active at every valid token | Full-capacity quality reference |
| A1 | Fixed k active at every valid token; learned shared basis | Primary fixed-capacity baseline |
| A2 | Variable k_i per token; learned router; same mean k as A1 | Dynamic treatment |
| A3 | Same k_i histogram as A2, assignments shuffled among valid positions within each batch | Tests whether capacity is assigned to useful positions |
| A4 | Same capacity histogram but random/detached allocation, fixed before training | Separates learned allocation from sparsity alone |

A1 must use the same learned maximum basis as A2, not an arbitrary first-k slice. For this first experiment, active coordinates are a nested prefix in that learned basis. This isolates **how much** capacity each position receives, not arbitrary block identity selection.

A3 preserves each batch's exact capacity histogram and total active-coordinate budget while permuting which valid token positions receive each capacity. Padding positions do not enter the budget.

A4's precise random/detached routing implementation must be frozen before training. Do not change the gradient estimator after inspecting validation results.

## 4. Capacity and compute budget

Choose R divisible by the implementation block size. Candidate levels: R/4, R/2, 3R/4, R. These are experimental levels, not architectural constants.

For the primary comparison, predeclare one average budget (e.g. k=R/2). A2's batch-level mean active capacity must match A1's k. Record intended and realized budgets; do not silently accept budget drift.

Count router MACs, routing metadata, padding, gather/scatter, and auxiliary losses. Equal active-coordinate counts do not guarantee equal executed compute.

## 5. Fairness controls

Report three separate fairness dimensions:

1. **Parameters:** A1 and A2 share the same maximum projection/FFN parameterization. A2 adds router parameters; report them separately and include them in total trainable parameters. Add a parameter-matched control if router overhead is material.
2. **Executed compute:** match realized average active capacity and report measured/estimated forward and backward MACs plus wall-clock. Include router and data movement. Do not call mask sparsity compute savings.
3. **Optimization exposure:** identical training tokens, optimizer updates, data order per seed, batch size, sequence length, accumulation, schedule, precision, clipping, and evaluation cadence. Report tokens/sec and total accelerator time.

Use identical initialization for shared parameters within each paired seed. Router initialization is separately documented. If per-step compute differs, report both step-matched (same updates/tokens) and compute-matched results, including the resulting token exposure. Never extend one arm's training silently.

## 6. Data and evaluation

Use a documented, version-pinned open corpus and tokenizer revision. Record license, revision/hash, filtering, deduplication, and train/validation/test split hashes. Split by document before chunking to prevent overlapping chunks crossing splits. Keep test sealed until checkpoints and hyperparameters are frozen.

Primary metric: held-out next-token NLL (nats/token), with perplexity where meaningful. Report per-language and length strata when supported. Secondary metrics: loss curves, convergence, gradient norms, capacity/gradient statistics, repetition and invalid-output rates, and a fixed qualitative prompt set. Qualitative samples do not replace NLL.

Use identical evaluation batches and masks. Report every seed, mean, standard deviation, and paired differences; never select the best seed.

## 7. Router and representation diagnostics

Log per layer and evaluation interval:
- capacity histogram, mean/variance of k_i, and fraction at min/max;
- capacity by token position, frequency, language, and context class;
- router entropy, level occupancy, and transition rate;
- held-out correlation between capacity and per-token loss/gradient norm (analysis only);
- router collapse, active-coordinate gradient/update magnitudes, basis utilization/effective rank;
- router overhead and actual sparse-kernel execution fraction.

Correlation is not proof of usefulness. A2 must beat A3 to support context-sensitive learned allocation rather than mere redistribution.

## 8. Pre-training implementation gates

Before language-model training, verify finite logits/loss, reference-equivalent active/inactive semantics, gradients to shared basis/FFN/router, exact preservation of inactive residual coordinates, unchanged attention/output shapes, and checkpoint/optimizer/router restore. Resumed training must reproduce uninterrupted training within documented tolerance.

Freeze the discrete routing gradient estimator, temperature schedule, and hard/soft forward semantics before the confirmatory run.

## 9. Pilot and confirmatory sequence

1. Mechanics pilot: one seed, tiny data slice, short run; implementation debugging only, no efficacy claim.
2. Budget pilot: verify A1/A2/A3 capacity and compute accounting. Fix accounting before quality training.
3. Confirmatory run: at least five paired seeds, fixed token budget and schedule, no mid-run architecture/hyperparameter changes.
4. Independent test: run once after protocol and checkpoint selection rule are frozen.

Predeclare a practical significance threshold. A2 is not a win if its paired NLL improvement is below threshold, unstable across seeds, or erased by router/runtime overhead.

## 10. Decision rules

- A2 beats A1 and A3 reproducibly at matched average compute: evidence that learned position-dependent capacity may help.
- A2 approximately equals A1: no demonstrated quality advantage; prefer fixed capacity unless separate growth benefits are shown.
- A2 beats A1 but not A3: redistribution may matter, but learned context-sensitive allocation is not established.
- A2 improves NLL but uses materially more compute: report a quality/compute trade-off, not efficiency.
- A2 collapses to one capacity level: dynamic allocation has not been demonstrated.
- A2 loses or is unstable: reject this router formulation, not the entire idea of expandable representations.

## 11. Non-goals

This experiment does not test growing maximum width during training, arbitrary learned coordinate subsets, permanent token-ID-specific capacity, changes to attention/RoPE/KV cache, LCSI, causal reasoning, MoE expert routing, or GPU speedups unless separately measured on real target hardware.

Dynamic activation and dynamic growth remain separate hypotheses. Only after dynamic activation demonstrates a reproducible benefit should a distinct experiment test adding representation blocks while preserving old capabilities, optimizer state, and checkpoint compatibility.

## Current status

**Protocol only. No model training has been run.** The existing CPU microbenchmark is kernel evidence, not learning evidence. No language-model quality claim is supported.


## Mechanics pilot implementation status (2026-12-31)

The isolated router mechanics candidate is implemented in `adgi/experimental_capacity_router.py`. Its cloud test run `52947642416` passed compilation, all 19 pre-existing sparse FFN/RMSNorm tests, and all 7 new router tests (26/26 total). The CPU FFN microbenchmark step also completed. This is a mechanics pass only: no language-model training, checkpoint/resume test, quality comparison, GPU run, or sparse-speed claim has been performed. Proceed next to integration-boundary tests for shared-basis/FFN gradients, inactive residual identity, finite logits/loss, and router checkpoint/optimizer restoration before any language-model training.
