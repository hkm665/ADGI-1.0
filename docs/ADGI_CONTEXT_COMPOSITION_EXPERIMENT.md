# ADGI context composition experiment v3

> **Scope:** controlled synthetic-factor experiment. Results here test whether a model uses independent content and channel signals; they do not establish natural-language understanding or generation quality.

This experiment addresses a limitation exposed by the factorial v3 study:
when token content and channel type carried perfectly correlated copies of the
same binary task, a combined model could rely on one shortcut and ignore the
other. A channel-only control proved the channel embedding can carry signal,
but the combined condition did not prove the model composes both signals.

## Orthogonal two-factor task
Each example contains two independent binary factors:
- content bit: context token 40 or 41;
- channel bit: context type task (0) or evidence (3).

The target token is 20 + 2*content_bit + channel_bit, yielding four equally
frequent outcomes. No single factor can identify the target; both are required.

## Controls and interventions
Five paired seeds train four conditions for 1,200 updates each: no context, content-only, channel-only,
and combined. The single-factor controls should be limited to about 50% accuracy;
the no-context baseline should be limited to about 25%. The combined model must
solve the four-way task and preserve correctness after content-only, channel-only,
and joint counterfactual changes, with the expected target recomputed from the
modified context.

## Fairness and limits
All conditions score the same two next-token positions; the prefix condition
masks the initial BOS target. Batches are exactly balanced across four factor
combinations. MKLDNN is disabled in the experiment process to reduce CPU-backend
variation, and the backend setting is recorded in the artifact. Failed
acceptance gates exit non-zero so CI cannot silently accept a rejected run. This is a synthetic compositional mechanism test, not a Chinese
language understanding or production-quality benchmark.


## Per-seed control diagnostics (v3)

The artifact reports content-only and channel-only clean accuracy separately for
each of the five seeds, including per-class support/accuracy and the seeds
outside the descriptive 0.35–0.65 control band. It also reports the number of
seeds for which each control, and both controls together, fall inside that band.
These are diagnostics, not new acceptance gates in v3: the existing aggregate
single-factor gate and all-seed combined/counterfactual gates remain unchanged.
This separation makes it possible to investigate seed-specific optimization
instability without silently changing the scientific acceptance criterion.
