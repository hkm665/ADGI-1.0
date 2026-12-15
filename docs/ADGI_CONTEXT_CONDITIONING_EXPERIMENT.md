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

## Seed interaction diagnosis and component transplant controls

The orthogonal initialization/data-order diagnostic separates model
initialization from minibatch order. The CI artifact for this revision shows
that initialization seed `65537` remains at 50% accuracy for all three tested
data-order seeds (`1729`, `42424`, `65537`). Each of the other four tested
initializations reaches 100% for all three data-order seeds. Thus, this run
does **not** support the earlier claim that changing data order rescues the
failing initialization. The evidence instead identifies an
initialization-specific optimization stall across the tested data orders.

The follow-up canonical-batch-order sweep tested ten deterministic row orders
(grouped, interleaved, reverse/interleaved and several block sizes). None
rescued initialization `65537`; all remained at 50%. This weakens the
hypothesis that the failure is caused merely by the order of examples within
each balanced batch. It does not rule out other numerical or optimization
interactions.

The component-wise transplant diagnostic reproduces the failed cell
(`init_seed=65537`, `data_seed=65537`, generator seed `65538`). Copying
content-token rows, the context-type row, attention, feed-forward, or the
non-embedding stack from reference initialization `1729` each rescues this
particular synthetic task. Copying target-token rows alone or normalization
parameters alone does not. Multiple distinct interventions are sufficient;
these results do not isolate one unique defective component or establish a
general architectural cause.

The workflow still fails its predeclared content-only and all-seed gates.
Those gates have not been relaxed. The main native Transformer CPU test itself
passes; the workflow failure is the scientifically rejected content-only
training condition, not a syntax/import failure. The default and AVX2
forced-dispatch runs reproduce the same failed seed. Cross-dispatch traces
show exact parameter hashes diverging at step 1, while initial loss values
remain equal until step 2 and observed loss/gradient spreads are initially
small. This is evidence of floating-point/runtime sensitivity, but does not
prove that CPU dispatch alone causes the seed-specific stall.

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
