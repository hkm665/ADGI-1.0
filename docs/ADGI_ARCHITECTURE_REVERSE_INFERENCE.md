# ADGI architecture reverse inference and discovery

## Two separate capabilities

1. **Reverse inference**: infer a bounded structural hypothesis from configuration,
   parameter names, tensor shapes, and (in future) execution traces.
2. **Architecture discovery**: propose candidate architectures under explicit
   compute/parameter budgets, train them, evaluate them on held-out tasks, and
   retain only candidates that beat fair baselines.

These are not equivalent. Recognizing a Transformer checkpoint is not the same
as inventing a better architecture.

## Implemented in this stage

- `adgi.architecture_reasoning.infer_transformer_architecture` extracts only
  properties supported by config fields and parameter tensor shapes.
- It detects layer indices, embedding dimensions, projection dimensions,
  possible query/KV grouping, rotary markers, and gated-MLP parameter triplets.
- Every output carries evidence, unknowns, confidence, and explicit limitations.
- `propose_architecture_candidates` enumerates structurally valid decoder
  candidates under a rough parameter budget. It does not rank quality.

## What cannot be inferred reliably from weights alone

- exact attention semantics, causal-mask behavior, activation implementation,
  normalization placement, residual topology, or positional encoding if the
  checkpoint omits corresponding metadata;
- training data, data quality, tokenizer training corpus, objective, optimizer,
  curriculum, alignment process, or intended behavior;
- whether a model's observed behavior is caused by a specific internal circuit.

A state dictionary is not a complete execution graph. For stronger inference,
ADGI needs model config, source graph, operator trace, and controlled input/output
experiments. Even then, functionally equivalent networks can have different
internal representations.

## Discovery protocol

For each candidate:
1. freeze the task suite, data splits, tokenization, training budget, and seed set;
2. train candidate and matched baselines under the same compute budget;
3. measure validation and held-out task quality, calibration, robustness, latency,
   memory, and parameter count;
4. run ablations and counterfactual interventions;
5. report per-seed results, uncertainty intervals, and all failed runs;
6. promote a candidate only after independent replication.

## Current evidence boundary

This module is a research scaffold. It has not reverse-engineered a third-party
Transformer checkpoint, discovered a superior architecture, or demonstrated
competitive language-model quality. Those claims require real checkpoints,
traces, training runs, and held-out benchmark results.
