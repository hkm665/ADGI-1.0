# ADGI joint code objective v0.1

## Why this experiment exists

The existing standalone fixed-width output prototype computes separate mean cross-entropies for the code-family selector and each active family head, then adds those means. That objective is trainable, but it is not the mean negative log-likelihood of the emitted ADGI code sequence: a rare family can receive the same family-average weight as a frequent family, regardless of token frequency.

This experiment implements the exact per-code joint negative log-likelihood. It consumes stable ADGI code values directly and does not use or convert conventional tokenizer IDs.

## Probability model

For hidden state h and code c:

```text
P(c|h) = P(kind|h) * P(c | kind,h)
```

Special codes condition over BOS/EOS (PAD is ignored in training and excluded from generation). Dictionary codes condition over the registered dictionary. Unicode fallback is factored into high, middle, and low components:

```text
P(u|h) = P(high|h) * P(middle|high,h) * P(low|middle,high,h)
```

When high is zero, middle values D8..DF are masked, excluding UTF-16 surrogate scalars. For other high values all 256 middle values are available. Each conditional distribution is normalized, so the complete probability mass across all valid special, dictionary and Unicode codes sums to one.

## Objective

For each non-padding target code, the implementation gathers the log-probability of its family and its exact conditional path. The returned loss is the arithmetic mean across active target positions, not a sum of independently averaged family losses. Consequently, adding PAD-only positions does not change the loss, and family weighting follows actual token frequencies.

## Local verification

Command:

```bash
PYTHONPATH=<repo-root>/experiments/adgi_model_output python -m unittest -v test_adgi_joint_code_objective
```

The standalone test was executed against the repository codec's fixed code-range constants. Results:

- Exact per-token joint NLL and manual reduction: PASS
- Total probability mass across all code families: PASS (float64 tolerance 1e-12)
- PAD-extension invariance: PASS
- Gradients finite and present for all six output branches: PASS
- Invalid surrogate and unregistered dictionary target rejection: PASS

The run used a small synthetic example (two registered dictionary codes, Chinese, English, emoji, BOS/EOS and PAD). It does not establish language quality or end-to-end speed.

## Integration boundary

This is an experimental objective, not yet a replacement for `FixedWidthCodeOutputHead.loss`. Before integration, compare its per-token NLL and gradients with a dense reference distribution, then run end-to-end training with identical corpus, model, optimizer and token budget. The model still needs exact generation/decoding and checkpoint codebook-version binding in the full training path.
