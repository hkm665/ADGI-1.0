# ADGI Native Language Generation — Blinded Human Review Rubric

Version: 1.0  
Applies to: from-scratch native Transformer bootstrap checkpoints  
Purpose: decide whether generated Chinese and English continuations are readable enough to pass the first language-model embryo gate.

This rubric is an engineering acceptance instrument, not a claim of general intelligence or causal understanding.

## Review protocol

1. Generate a frozen held-out set with the evaluator. Preserve checkpoint SHA, corpus fingerprint, tokenizer metadata, generation parameters, seed, prompt and reference continuation.
2. Reviewers must not see the checkpoint identity, training epoch, competing model name or aggregate loss before scoring.
3. Each sample is scored independently by two reviewers fluent in the sample language. Disagreements greater than one point on any core dimension are adjudicated by a third reviewer.
4. Score the model continuation, not the reference continuation. The reference is available only after the initial score to help assess prompt relevance and local continuity.
5. Do not silently remove malformed or embarrassing samples. Invalid UTF-8, empty output, repeated loops and unrelated output remain in the denominator and are recorded as failures.
6. Report Chinese and English separately. Do not allow a strong language subgroup to hide a weak subgroup.

## Per-sample scores

Each dimension is scored from 0 to 4.

| Score | Meaning |
|---|---|
| 0 | Unusable: unreadable, malformed, unrelated, or degenerate repetition. |
| 1 | Mostly unusable: isolated recognizable fragments, but meaning cannot reliably be recovered. |
| 2 | Partly understandable: some relevant meaning, with major language, coherence or continuity defects. |
| 3 | Readable: understandable natural-language continuation with minor errors that do not destroy meaning. |
| 4 | Clear: fluent, coherent and locally appropriate continuation. |

Score these dimensions:

- **Intelligibility:** can a fluent reader recover the intended meaning?
- **Language correctness:** are characters/words, grammar and orthography sufficiently well formed?
- **Prompt relevance:** does the continuation respond to or remain on the subject of the prompt?
- **Local coherence:** do adjacent sentences and clauses fit together without abrupt semantic drift?

Also record binary flags: malformed character sequence, empty output, repeated loop, prompt/topic drift, language switch without reason, copied prompt, and other severe defect.

## Initial engineering pass gate

Evaluate at least 50 Chinese and 50 English held-out samples. If a language has fewer than 50 eligible independent documents, report the shortfall and do not silently substitute repeated samples.

For **each language independently**:

- At least 80% of samples must score 3 or 4 for both intelligibility and prompt relevance.
- At least 80% must score 3 or 4 for language correctness and local coherence.
- No more than 5% may contain severe malformed-output or degenerate-loop failures.
- Report all four score distributions, per-flag rates, reviewer agreement and adjudications.

A checkpoint passes only if both language groups pass. A pass means the model is a minimally readable language-model embryo under this evaluation protocol; it does not establish broad knowledge, robust instruction following, reasoning, safety or causal ability.

## Required evidence record

Store one JSONL row per sample with: opaque sample ID, language bucket, prompt, generated continuation, reference continuation, checkpoint digest, corpus fingerprint, tokenizer digest, generation config, reviewer IDs (pseudonymous), four scores, defect flags, adjudication and final sample disposition.

Store an aggregate report with per-language denominators, score distributions, severe-failure rates, reviewer agreement, excluded-sample count (which should be zero unless an explicit protocol violation is documented), and the final pass/fail decision.

## Interpretation

Loss, token accuracy, unique-token ratio and repeated-n-gram ratio are useful diagnostics but cannot replace this review. The gate is deliberately stricter than “the training job completed” and deliberately narrower than a general language benchmark.
