# ADGI cognitive-context factorial experiment v5

> **Scope:** controlled context-conditioning experiment. Its loss/seed findings are mechanism diagnostics, not evidence that the Native Transformer has acquired general Chinese/English language capability.

## Why v2 was not accepted
The five-seed v2 experiment showed strong average loss reduction, but one seed
failed to learn the task reliably. It also compared losses with different target
counts: adding a prefix caused the context model to score one extra next-token
target (the initial BOS). That made the loss comparison unfair. The v4 experiment
masks that extra target so baseline and context models are scored on the same
two user-sequence targets. Training batches are exactly balanced. It disables
MKLDNN in the experiment process to reduce CPU-backend variation and records
the backend setting in each artifact. Failed acceptance gates exit non-zero so
CI cannot report a green step for a scientifically rejected run.

## Factorial design
Five paired random seeds; identical model size, optimizer, batch size and 1,200
updates per condition:
1. baseline: no context;
2. content_only: context token distinguishes task A/B; channel is fixed;
3. channel_only: context token is identical; task A/B is represented only by
   the context type embedding (task vs evidence channel);
4. combined: both token content and channel type carry task information;
5. robust_combined: combined condition with independent 10% content and 10%
   channel corruption during training.

## Causal interventions
Each context model is evaluated with clean context, swapped content, swapped
channel, both swapped, neutralized content, and neutralized channel. This
distinguishes whether the model relies on token content, channel embeddings,
or both. The channel-only condition is especially important: unlike earlier
experiments, it tests whether channel-type embeddings themselves carry a
learnable signal when context token content is held constant.

## Acceptance
Predeclared gates check that the baseline remains ambiguous, content-only
learning is reversed by content swapping, channel-only learning is reversed
by channel swapping, combined learning is reversed when both factors are
swapped, noisy training retains useful clean-context performance, and context
reduces loss. Failed gates remain visible; thresholds are not relaxed to make
CI green.

## Limits
This is a synthetic mechanism test, not a Chinese NLP benchmark. It cannot
establish semantic understanding, factuality, retrieval quality, long-term
memory, complex reasoning, or production readiness.


## Failure diagnostics (v5)
The factorial artifact now includes, for every seed, intervention, and condition:
- a 2-class confusion matrix (gold rows, predicted columns);
- per-class support, accuracy, and predicted count;
- invalid prediction count, so out-of-task vocabulary predictions are not hidden by aggregate accuracy.

The compositional artifact v3 additionally records the combined model's initial
and final parameter SHA-256 fingerprints, whether parameters changed, first
and final training-step loss/gradient norms, and 4-class confusion matrices for
clean and counterfactual evaluations. These are diagnostic fields, not new
acceptance gates. They make a failing seed inspectable without tuning against
the acceptance set.
