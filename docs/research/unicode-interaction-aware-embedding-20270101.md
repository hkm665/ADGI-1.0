# Interaction-aware composition for Unicode fallback codes

Status: isolated correctness prototype with parameter-matched ablation modes; not integrated into the default model and not trained on a language corpus.

## Research question

The current Unicode input representation is
`e(high, middle, low) = E_h[high] + E_m[middle] + E_l[low]`.

An additive lookup has no explicit field-interaction term. The output objective already factorizes Unicode prediction conditionally. This asymmetry motivates a controlled representation study; it does not prove that additive input embeddings are inadequate.

## Candidate and controls

`adgi/experimental_unicode_composition.py` retains the exact additive residual and allocates one fixed parameter inventory for all modes:

- `full`: three low-rank pairwise products plus one low-rank joint triple product;
- `pairwise_only`: pairwise products active, triple branch disabled;
- `additive_control`: only the additive path active; all interaction parameters remain allocated;
- `shuffled_control`: high, middle, and low interaction factors are independently permuted across token positions before composition, breaking within-codepoint association while preserving each field's marginal samples.

The controls share the same module structure and parameter count. They do not automatically equalize executed FLOPs, gradient exposure, or optimizer-state utilization; those must be measured and reported. The shuffled control is a diagnostic ablation, not a production inference mode.

## Experimental controls required before any quality claim

1. Compare all four modes on identical code sequences, model trunk, optimizer, initialization seed, data order, and training-token budget.
2. Report total/trainable parameters, active parameters per mode, optimizer steps, wall time, peak memory, and executed operations. Parameter-count equality alone is not compute equality.
3. Use document-disjoint train/validation/test partitions. Fit the dictionary/codebook on training data only; do not admit held-out text to the codebook.
4. Use multiple paired seeds and report per-seed deltas, mean, standard deviation, confidence intervals, and effective sample counts.
5. Report held-out next-code NLL and bits per original UTF-8 byte, separately for dictionary codes and Unicode fallback. Report codepoint exact accuracy and strict scalar validity separately.
6. Do not integrate into the default Transformer unless gains are stable across seeds and language subsets without unacceptable compute or memory cost.

## Current evidence

Focused tests check shape preservation, nonzero residual contribution, gradient reachability through pairwise and triple paths, parameter-count equality across ablation modes, control behavior, invalid scalar rejection, and rank-bounded parameter growth. These are correctness checks only. No training, compression gain, or language-quality gain is claimed.


## Native training-path integration (opt-in)

The native `FixedWidthCodeEmbedding` now accepts an optional interaction mode.
`ADGINativeCodeLanguageModel` and `train_native_code_lm.py` expose this as
`unicode_interaction_mode` / `--unicode-interaction-mode`, with
`unicode_interaction_rank` / `--unicode-interaction-rank`.

The default remains `additive`: no interaction module is instantiated, and
legacy additive model parameter keys remain unchanged. The four research modes
reuse the exact high/middle/low tables already owned by the native embedding;
the conditional output objective can continue sharing those same high/middle
tables. Checkpoints record non-default mode and rank in model_config so strict
checkpoint reconstruction remains explicit.

The `shuffled_control` path groups raw Unicode positions by each batch row
(document sequence) before shuffling; it does not mix examples or documents.
This is now connected to the actual native Transformer input path, but remains
opt-in and is not the production default. Integration tests verify mode
execution, finite embeddings, strict state-dict roundtrip, and shared-table
identity. They do not establish a training-quality improvement.
