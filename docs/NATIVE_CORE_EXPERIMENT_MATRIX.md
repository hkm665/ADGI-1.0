# ADGI Native Core Experiment Matrix

This document defines the reproducible A0-A9 comparison contract. It does not claim that any arm has completed training or improved capability.

## Canonical arms

| ID | Components enabled |
|---|---|
| A0 | Dense baseline |
| A1 | LCSI |
| A2 | Sparse MoE |
| A3 | LoRA |
| A4 | EWC |
| A5 | Approved replay |
| A6 | LoRA + EWC + approved replay |
| A7 | LCSI + MoE |
| A8 | LCSI + MoE + LoRA + EWC + approved replay |
| A9 | Five A8 leave-one-component-out ablations |

Dense SwiGLU remains the default FFN. Every component remains opt-in.

## Run identity

Each individual run must pin:

- immutable base checkpoint SHA-256;
- tokenizer fingerprint and model configuration;
- exact 40-character Git code revision;
- train, validation and sealed-test split fingerprints;
- optimizer configuration, max optimizer steps, batch size and token budget;
- metrics/evaluator version and fixed seed;
- explicit component flags and, for A9, the removed component.

Use at least three fixed seeds per arm. Every arm must share the same base checkpoint, tokenizer, split fingerprints, optimizer budget/configuration, base model dimensions and evaluator version. Only the declared component flags and their corresponding model configuration may differ.

## Sealed-test boundary

The training corpus must exclude the sealed-test split. Sealed labels must not be loaded during training, prompt construction, checkpoint selection or hyperparameter tuning. Replay arms must declare that replay data passed the explicit authorization gate. A manifest is a declaration and audit artifact; the actual data loader must separately enforce the split and authorization boundary.

## Validation API

- `seal_run_manifest(payload)` validates one run and adds a deterministic canonical SHA-256 digest.
- `validate_run_manifest(manifest)` checks the schema, component contract, hashes, split separation and sealed-label boundary.
- `validate_experiment_matrix(manifests)` requires A0-A8 plus all five A9 ablations, with identical seed sets of at least three seeds and matched shared settings.

The validator intentionally rejects partial matrices and mismatched settings rather than silently filling missing arms.

## Required reporting

For each arm and seed, report task quality, LCSI state ablation delta, MoE routing/load, LoRA trainable parameter count, EWC retention/forgetting, replay provenance/contamination, retrieval/evidence metrics, latency, throughput, memory, checkpoint size and rollback equivalence. Include denominators, evaluator version, split digest, code revision and checkpoint digest.

A code smoke test or successful optimizer step is not a capability gain. A capability claim requires a real trained checkpoint, a human-reviewed sealed natural-language evaluation set, multi-seed improvement over A0 and the strongest relevant single-module baseline, and no violation of retention, evidence, privacy or safety guardrails.

## Current evidence boundary

The repository's existing synthetic and algorithmically generated datasets are useful for wiring, leakage and controlled mechanism tests. They are not sufficient to claim open-domain Chinese understanding. Human-annotated sealed data and full A0-A9 training runs remain outstanding.
