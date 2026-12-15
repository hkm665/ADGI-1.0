# ADGI cognitive-context factorial experiment v4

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
Five paired random seeds; identical model size, optimizer, batch size and 600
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

## Seed interaction diagnosis and component transplant controls

The orthogonal initialization/data-order diagnostic separates the model
initialization seed from the minibatch-order seed. The previously failing
cell is the specific pair `init_seed=65537`, `data_seed=65537`: the same
initialization succeeds under data seeds 1729 and 42424, while the other tested
initializations succeed under data seed 65537. The evidence therefore indicates
an initialization-by-data-order interaction in this synthetic task, not a
general failure attributable to either seed independently.

The component-wise transplant diagnostic must reproduce that exact failing
cell before interpreting any rescue. Its fixed data-order seed is therefore
65537 (the training generator uses seed 65538), its bad initialization is 65537,
and its reference donor initialization is 1729. An earlier diagnostic version
used data-order seed 1729; its baseline already learned successfully, so those
transplant results were not a controlled explanation of the failing cell and
must not be used as evidence of a causal rescue. The corrected diagnostic
records this comparison contract explicitly and has a unit test guarding it.

No single-component transplant is assumed to identify a universal cause.
Results remain synthetic, seed-specific evidence until reproduced across
additional initialization/data-order pairs and the full five-seed gates.

The native Transformer workflow now downloads the default and AVX2 matrix
artifacts and compares their shared training checkpoints on the same commit.
The report records the first exact parameter-hash divergence separately from
the first visible loss divergence, plus gradient and parameter-norm spreads.
This is a runtime reproducibility diagnostic, not a causal attribution; it does
not compare separate push and pull-request runner invocations automatically.

## Limits
This is a synthetic mechanism test, not a Chinese NLP benchmark. It cannot
establish semantic understanding, factuality, retrieval quality, long-term
memory, complex reasoning, or production readiness.
