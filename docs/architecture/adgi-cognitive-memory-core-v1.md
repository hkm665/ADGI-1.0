# ADGI Cognitive Memory Core Integration v1

**Status:** MAINLINE ARCHITECTURE CONTRACT / EXPERIMENTAL PLACEMENT POLICY  
**Scope:** Native Transformer core, LCSI read path, checkpoint identity, training and evaluation  
**Relationship:** Extends `docs/architecture/cmr-native-transformer-memory-bridge-v1.md`; does not replace the CMR authorization or provenance contract.

## 1. Architectural decision

Cognitive memory is a first-class internal computation path of the ADGI Transformer, not merely text appended to the prompt and not an external plugin bolted onto generation.

The model receives two distinct streams:

1. **Causal sequence stream:** user/task/dialogue tokens processed by the ordinary Transformer path.
2. **Cognitive-state stream:** bounded, typed, masked memory/evidence records encoded by the shared LCSI record encoder and made available to selected Transformer blocks through gated memory-reading operations.

The host/runtime remains responsible for identity, retrieval, ACL, temporal validity, provenance and evidence authorization. The model is responsible for learning how the supplied cognitive state should affect its hidden representations and predictions. Model attention is not authorization and is not proof that a record is true.

The core architectural question is deliberately left open:

> Does useful cognitive-memory integration require a reader at every Transformer block, or can a sparse set of read points preserve or improve memory use at lower measured cost?

Therefore, **layer placement is a model architecture parameter, not a serving-time convenience flag**. It must be explicit in new training configurations, checkpoint identity, evaluation manifests and version packages.

## 2. Core data path

```text
Trusted runtime
  ├─ authenticate principal / resolve scope
  ├─ retrieve and authorize versioned memory records
  ├─ preserve provenance, epistemic status and conflicts
  └─ apply record/token/compute budgets
             │
             ▼
Shared LCSI record encoder
  ├─ typed channel + token representation
  ├─ record-level vectors and masks
  └─ provenance sidecar (host-authoritative)
             │
             ▼
Native Transformer blocks
  ├─ causal self-attention + FFN
  ├─ selected blocks: gated cognitive-memory read
  └─ later blocks continue processing the integrated hidden state
             │
             ▼
Output + evidence-use / uncertainty validation
```

The memory stream is not inserted into ordinary causal-prefix positions or accidentally mixed into the text KV cache. Generation must preserve the same authorized cognitive-state tensors/masks across decoding steps. Empty or fully masked memory must be a valid no-memory condition and must not fabricate records.

## 3. Layer-placement contract

The native model configuration exposes an immutable physical-layer selector:

- `enable_lcsi=False`: no LCSI reader modules.
- `enable_lcsi=True` and an explicit `lcsi_layer_indices`: instantiate readers only at those zero-based physical Transformer layer indices.
- `lcsi_layer_indices` is strictly increasing, unique and bounded by `[0, n_layers)`.
- For backward compatibility only, an omitted selector may decode legacy checkpoints using their historical all-layer topology.
- **Every new experiment/training manifest must write an explicit selector.** It must never rely on an implicit default to define the architecture being tested.

The record encoder is shared by the model. Reader projections/gates belong only to selected blocks. A selected block reads the cognitive-state vectors through its gated residual path after the block's ordinary causal self-attention and feed-forward updates; unselected blocks do not instantiate reader parameters and do not execute memory-reading operations.

The selector is part of architecture identity and must be included in:
- model config and canonical architecture fingerprint;
- parameter schema and strict checkpoint load contract;
- training manifest, run summary and evaluation report;
- sparse-variant provenance (source checkpoint digest, selected physical indices, removed tensor/parameter counts).

Changing the selector changes parameter topology. It is not a weight-only toggle. Any optimizer state must be reset or transformed under a separately specified, validated migration; the current dense-to-sparse derivation resets optimizer state and records that fact.

## 4. Training and inference invariants

1. The same layer selector applies to ordinary forward, staged layer-range execution, activation-checkpoint recomputation and KV-cache generation.
2. The model receives only already-authorized/materialized memory records. LCSI never performs retrieval or ACL checks.
3. The record mask must prevent empty, padded or rejected records from contributing. Batch items and documents must not leak memory state into one another.
4. Memory writes/updates follow the declared causal policy. A chunk may read only memory state available before its prediction target; write-after-read ordering must be explicit and tested.
5. Memory-on and memory-off evaluations use the same model weights, held-out tokens, target positions, chunk boundaries and position IDs. Report pure next-token LM loss separately from auxiliary memory objectives.
6. A successful write, nonempty memory state, nonzero attention or lower auxiliary loss is not evidence of useful memory. Capability must be established by held-out evidence-use tasks and raw generation review.
7. The runtime reports memory records/tokens, reader invocations, reader parameter count, measured latency, throughput and peak memory. Parameter reduction alone is not an inference-speed claim.

## 5. Required architecture experiment

The first study has two complementary phases. Neither substitutes for the other.

### Phase P — same-checkpoint placement ablation

Train one rights-approved dense-LCSI source model per seed from random initialization. Derive all sparse variants from that exact checkpoint, preserving the Transformer trunk and retained reader tensors exactly.

For the initial 48-layer pilot, compare:

| Variant | Zero-based physical reader layers | Question |
|---|---|---|
| Dense | 0–47 | Reference: every block reads |
| Early-4 | 0, 1, 2, 3 | Is early integration sufficient? |
| Mid-4 | 22, 23, 24, 25 | Is middle-stage integration sufficient? |
| Late-4 | 44, 45, 46, 47 | Is late integration sufficient? |
| Distributed-4 | 5, 17, 29, 41 | Does depth coverage matter? |

Run:
- **P0 prune-only:** evaluate immediately after derivation, without optimizer updates. This measures direct pruning tolerance.
- **P1 equal-budget adaptation:** continue each derived variant with a fresh optimizer and identical additional supervised target-token exposure, data order, seed and stopping rule. Report separately from P0.

### Phase F — sparse-topology training comparison

Train dense and sparse topologies from the same randomly initialized base Transformer trunk, using the same corpus fingerprint, tokenizer, split, token order, optimizer policy, target-token exposure and seed schedule. Reader modules are initialized only at each arm's selected layers. This determines whether a sparse topology can learn the task rather than merely inherit a dense model's learned representations.

Begin with equal reader count across sparse placements. After placement is understood, sweep reader counts (for example K=1, 2, 4, 8) to estimate the capability/compute curve. Include a no-memory baseline to quantify the contribution of LCSI itself.

Do not claim a general layer-placement result from one seed. A single seed is a pipeline pilot; placement claims require at least three independently initialized source seeds and consistent paired per-document effects.

## 6. Capability and cost evaluation

Every arm is evaluated with matched memory-on and memory-off conditions and an independent held-out split isolated by source/document lineage.

### Cognitive-memory capability
- Evidence retrieval and use: answer accuracy, evidence hit rate, evidence support/faithfulness.
- Multi-document integration: cross-document answer accuracy, evidence coverage, distractor robustness.
- Conflicts and counterfactuals: contradiction detection, counterevidence recall, response to controlled evidence swaps, unsupported-claim rate.
- Missing memory: performance with empty, missing, stale or deliberately withheld evidence; abstention and uncertainty calibration.
- Error sensitivity: susceptibility to irrelevant, conflicting or low-reliability records.

### Actual compute cost
- Reader parameter count and total model parameter count.
- Reader calls per generated/predicted token and actual memory record/token counts.
- Measured p50/p95 latency, throughput and peak accelerator memory.
- FLOPs only when measured or derived from a documented operation count.
- Separate prefill and decode costs; report end-to-end retrieval/adapter/model latency where the full path is evaluated.

Report absolute values and paired deltas against dense LCSI. Predeclare non-inferiority margins for capability and minimum cost improvement before examining final test results. A sparse configuration is promising only if it preserves evidence-use, conflict handling and missing-memory reliability within those margins while reducing measured inference cost.

## 7. Adaptive memory-read control is a later research stage

The fixed-placement study does not claim that the model has learned when to read. Only after fixed sparse placements show reproducible capability/cost tradeoffs should ADGI investigate a learned controller that decides:

- whether this task needs memory;
- which layer or layers should read;
- how many records/vectors to read;
- whether to defer or repeat a read;
- when to ignore unreliable, irrelevant or conflicting memory.

The controller must be trained/evaluated against fixed dense, fixed sparse and no-memory baselines. It must be penalized for unnecessary reads and for missing necessary evidence. It must not override host authorization, provenance or evidence gates.

## 8. Current implementation/evidence boundary

The current experimental branch contains:
- explicit `lcsi_layer_indices` model configuration and validation;
- reader-module instantiation only at selected physical layers;
- fingerprint/checkpoint identity handling for layer topology;
- dense-to-sparse checkpoint derivation with retained-weight equality checks and optimizer reset;
- CMR preflight and rights-bound test coverage.

The cloud sparse-derivation tests have passed. This establishes structural correctness of derivation, not cognitive-memory capability or measured latency improvement. No genuine trained dense 48-layer LCSI checkpoint has yet been produced under an approved corpus/rights manifest. Therefore Phase P and Phase F remain unrun.

This document is the mainline architecture contract. Implementation promotion requires the corresponding code, exact-head cloud tests, rights-approved training, frozen held-out evaluation, measured efficiency and review of raw outputs. No PR merge, release or deployment is implied by this architecture decision.
