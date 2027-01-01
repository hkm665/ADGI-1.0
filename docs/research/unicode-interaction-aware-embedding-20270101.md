# Interaction-aware composition for Unicode fallback codes

Status: isolated correctness prototype; not integrated into the default model and not trained on a language corpus.

## Research question

The current Unicode input representation is

`e(high, middle, low) = E_h[high] + E_m[middle] + E_l[low]`.

This is parameter-efficient, but the lookup stage itself has no explicit field-interaction term. The output objective, by contrast, factorizes Unicode prediction conditionally. The asymmetry motivates a controlled representation study; it does not prove that additive input embeddings are inadequate.

## Candidate

`adgi/experimental_unicode_composition.py` retains the exact additive residual and adds three low-rank pairwise products:

- (P_h(E_h) \odot P_m(E_m))
- (P_h(E_h) \odot P_l(E_l))
- (P_m(E_m) \odot P_l(E_l))

The concatenated interaction features pass through one projection and a learned scalar residual scale. The rank bounds the interaction branch; no dense 1.1-million-row Unicode table or 17-by-256 pair table is allocated.

## Experimental controls required before any quality claim

1. Compare the existing additive embedding with this candidate on identical code sequences, model trunk, optimizer, initialization seed, data order, and training-token budget.
2. Report total and trainable parameters, optimizer steps, wall time, peak memory, and actual executed operations. Do not call equal-width codepoints equal storage bytes.
3. Include an interaction-disabled control with the same parameter inventory, and a shuffled-field interaction control to detect gains caused merely by extra capacity.
4. Use document-disjoint train/validation/test partitions and multiple paired seeds.
5. Report held-out next-code NLL and bits per original UTF-8 byte, separately for dictionary codes and Unicode fallback. Report codepoint exact accuracy and strict scalar validity separately.
6. Do not integrate into the default Transformer unless gains are stable across seeds and language subsets without unacceptable compute or memory cost.

## Current evidence

The focused tests check shape preservation, nonzero interaction contribution, gradient reachability, invalid scalar rejection, and rank-bounded parameter growth. They are correctness checks only. No training, compression gain, or language-quality gain is claimed.
