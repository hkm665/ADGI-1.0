# Interaction-aware composition for Unicode fallback codes

Status: isolated correctness prototype; not integrated into the default model and not trained on a language corpus.

## Research question

The current Unicode input representation is

`e(high, middle, low) = E_h[high] + E_m[middle] + E_l[low]`.

An additive lookup has no explicit field-interaction term. The output objective already factorizes Unicode prediction conditionally. This asymmetry motivates a controlled representation study; it does not prove that additive input embeddings are inadequate.

## Candidate

`adgi/experimental_unicode_composition.py` retains the exact additive residual and adds:

- three low-rank pairwise products: (high,middle), (high,low), and (middle,low);
- one low-rank joint triple product: high × middle × low;
- separate learned residual scales for pairwise and triple contributions.

All interaction paths share the field projections. Rank bounds interaction capacity; no dense Unicode table or Cartesian pair/triple table is allocated.

The triple term is not assumed to be better. It is included to make the missing three-field interaction an explicit, testable hypothesis rather than silently assuming pairwise terms are sufficient.

## Experimental controls required before any quality claim

1. Compare additive, pairwise-only, and pairwise-plus-triple compositions on identical code sequences, model trunk, optimizer, initialization seed, data order, and training-token budget.
2. Include parameter-matched controls in which interaction outputs are disabled or their inputs are independently shuffled. Report total/trainable parameters, optimizer steps, wall time, peak memory, and actual executed operations.
3. Use document-disjoint train/validation/test partitions and multiple paired seeds.
4. Report held-out next-code NLL and bits per original UTF-8 byte, separately for dictionary codes and Unicode fallback. Report codepoint exact accuracy and strict scalar validity separately.
5. Keep codebook construction strictly within training/calibration data. Never use held-out text to admit dictionary entries.
6. Do not integrate into the default Transformer unless gains are stable across seeds and language subsets without unacceptable compute or memory cost.

## Current evidence

Focused tests check shape preservation, nonzero residual contribution, gradient reachability through pairwise and triple paths, invalid scalar rejection, and rank-bounded parameter growth. These are correctness checks only. No training, compression gain, or language-quality gain is claimed.
