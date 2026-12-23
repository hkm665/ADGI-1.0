# ADGI Native Core Integration Contract (2026-12-15)

Status: integration contract / acceptance gate. This document does not claim that the listed research branches are merged or that model capability has been validated.

## 1. Goal and non-goals

The goal is one ADGI-owned Native Transformer training and inference path in which cognitive state, sparse expert computation, and governed continual learning can be independently enabled, measured, checkpointed, and rolled back.

Preserve the existing ADGI architecture and dense Transformer baseline. Do not replace the runtime, capability registry, task model, or verifier. Do not make experimental modules default-on. Do not conflate system-level workflow experts with neural MoE experts.

## 2. Canonical composition

```
token/context input
  -> shared tokenizer + embedding
  -> Transformer blocks
       shared causal self-attention + residual/norm
       FFN slot: Dense SwiGLU (default) OR opt-in TopK MoE
       LCSI reader: opt-in, read-only cognitive-state conditioning
  -> logits / generation
  -> evidence-use and task-level evaluation

training lifecycle (outside forward):
  approved data -> train/adapter updates -> validation -> sealed holdout
                -> checkpoint + provenance -> promotion or rollback
```

The forward path must remain deterministic with respect to the same model state, inputs, masks, and RNG settings. Training governance must not be hidden inside model forward.

## 3. Stable module contracts

### 3.1 Transformer baseline

- Dense SwiGLU remains the default FFN and compatibility baseline.
- Existing attention masks, RoPE, residual order, KV-cache behavior, and tokenizer contract must not change as a side effect of enabling an experimental module.
- Every experiment records config, seed, dtype, device, software versions, tokenizer digest, checkpoint digest, and exact commit SHA.

### 3.2 LCSI

- LCSI is explicit opt-in; disabled configuration has no LCSI parameters and rejects LCSI inputs.
- Canonical state input: typed records plus validity mask at the public boundary. Encoding is owned by the model's state encoder; callers must not silently mix token records and pre-encoded vectors.
- Canonical ownership is explicit even if the encoder is parameter-free: (a) typed-record encoder may reuse shared token/type embeddings and then has no private `lcsi.encoder.*` weights; (b) if a future learned encoder is introduced, its weights must live under `lcsi.encoder.*`; (c) reader/gates must be enumerable as the complete LCSI reader parameter set (prefer `lcsi.reader.*`, or expose a canonical named-parameter adapter if block-local names are retained). The trainability report must distinguish reader weights, optional private encoder weights, and shared embeddings.
- Adapter-only training must unfreeze exactly the configured LCSI reader weights plus optional private encoder weights; shared token/type embeddings remain frozen unless an explicit opt-in enables them. Dense backbone parameters remain byte-identical.
- Missing/all-invalid state must equal baseline behavior within declared numerical tolerance. State conditioning is read-only and cannot mutate runtime memory, task state, permissions, or world state.
- Checkpoint config and tensor keys must agree. Legacy checkpoint compatibility may allow only the explicitly documented all-or-none migration; partial LCSI tensor payloads fail closed.

### 3.3 Neural MoE

- MoE is an opt-in replacement for the FFN slot, not a second router around the whole ADGI runtime.
- Router output is computed per valid token. Padding never contributes to assignments, load statistics, or auxiliary loss.
- Report both unique routed token count and expert assignment count. For top-k routing, assignment count is the sum of selected expert slots, not the number of unique tokens.
- Top-1 and top-2 routing must have finite, non-zero router gradients under task loss where mathematically expected. Balance loss is separately observable and configurable.
- All-padding and empty-valid-token batches return finite outputs/losses and zero assignments; no NaN or fabricated expert load.
- Unsupported dtype/device combinations fail with a clear validation error. Do not silently cast or move tensors.
- The training loop must not pretend to optimize auxiliary loss until its coefficient is part of config, logs, checkpoint metadata, and tests.

### 3.4 Continual learning

- LoRA, EWC, and replay are independent opt-in mechanisms until ablations prove a useful combination.
- Replay accepts only provenance-bound, approved examples. Candidate/error-review records are not training data until independently approved.
- EWC Fisher/reference state and replay cursor/state must survive checkpoint save/resume exactly; missing or incompatible state fails closed or follows an explicit migration.
- Every continual-learning run includes old-task retention, new-task acquisition, transfer, and contamination tests.
- Rollback must restore the exact model and optimizer/continual-state snapshot required by the declared rollback level.

### 3.5 Knowledge formation, verification, semantic transfer

- Knowledge retrieval and semantic transfer are evaluated separately from model memorization.
- Evaluation labels remain sealed from ranking/training code. Report BM25, dense, hybrid, and no-retrieval baselines where applicable.
- Evidence-use evaluation must distinguish supported answer, unsupported answer, abstention, and citation mismatch.
- Internal self-check is not accepted as independent verification unless the verifier has a separately specified oracle/signal and cannot simply echo the generator's output.

## 4. Canonical experiment matrix

All rows use the same train/validation/sealed-test split, token budget, optimizer budget, seed set, and evaluation harness. Run at least 3 fixed seeds for research comparisons; publish per-seed values and aggregate mean/std.

| ID | Architecture | Question |
|---|---|---|
| A0 | Dense Transformer | Frozen baseline |
| A1 | Dense + LCSI | Incremental value of cognitive state |
| A2 | Sparse MoE | Incremental value of expert FFN |
| A3 | Dense + LoRA | Parameter-efficient adaptation baseline |
| A4 | Dense + EWC | Retention without replay |
| A5 | Dense + approved Replay | Retention/acquisition from replay |
| A6 | Dense + LoRA + EWC + Replay | Continual-learning combination |
| A7 | LCSI + MoE | Interaction between cognition and sparse experts |
| A8 | LCSI + MoE + continual learning | Full experimental composition |
| A9 | A8 without each component (ablation) | Attribute gains and regressions |

No composite is promoted merely because it beats one weak baseline. It must beat the dense baseline and its strongest relevant single-module baseline on the preregistered primary metric without violating safety/retention guardrails.

## 5. Required metrics

- Language/task: exact task-candidate accuracy, field-level accuracy, clarification precision/recall, unsupported completion rate, constraint retention, negation/correction scope accuracy.
- MoE: tokens/sec, peak memory, router entropy, per-expert assignment distribution, overflow/drop rate (if capacity-limited), balance loss, task quality.
- LCSI: with/without-state delta, all-invalid-state equivalence, state ablation, per-layer parameter/update attribution.
- Continual learning: new-task score, old-task retention, backward/forward transfer, forgetting measure, replay contamination rate, rollback equivalence.
- Retrieval/evidence: Recall@k, Precision@k, MRR/nDCG, unsupported-answer rate, evidence attribution accuracy.
- Systems: latency p50/p95, throughput, peak memory, checkpoint size, training time, inference cost where provider pricing is known.
- Every metric includes denominator, evaluator version, split digest, commit SHA, model/checkpoint digest, and seed.

## 6. Promotion gates

A component can be marked:

- `IMPLEMENTED_AND_TESTED`: code exists and focused + regression + end-to-end tests passed on the exact candidate SHA.
- `IMPLEMENTED_NOT_LIVE`: code and deterministic tests pass, but real-model/provider or sealed benchmark has not run.
- `PARTIAL`: a subset of the declared contract is implemented.
- `NOT_IMPLEMENTED`: no implementation evidence.

Promotion to the default model requires:
1. exact-HEAD focused and full CI success;
2. sealed evaluation improvement over the frozen dense baseline;
3. no regression in causal masking, KV cache, checkpoint compatibility, or safety boundaries;
4. reproducible multi-seed results;
5. rollback and checkpoint reload verification;
6. independent review of data provenance and training-set leakage.

Until then, default config remains dense, LCSI-off, MoE-off, continual-learning-off.

## 7. Required end-to-end tests

1. Dense baseline forward/backward/generation/KV-cache unchanged.
2. LCSI typed records -> encoder -> reader -> backward -> exact trainability attribution -> save/reload -> cached decode.
3. LCSI absent/invalid/masked state equals baseline and cannot mutate external state.
4. MoE top-1/top-2 routing, padding exclusion, assignment accounting, collapsed/ uniform routing, single token, all padding, finite non-zero router gradients.
5. MoE + causal mask + KV cache generation parity within tolerance.
6. LoRA identity at initialization and exact adapter-only update boundary.
7. EWC and replay checkpoint-resume continuity; approved-only replay admission; revoked record exclusion.
8. Continual-learning old/new task evaluation and rollback equivalence.
9. Retrieval leakage tests and sealed-label enforcement.
10. Evidence-use supported/unsupported/abstain/citation-mismatch cases.
11. Composite A7/A8 end-to-end training and inference with each component's metrics recorded.
12. Cross-config checkpoint rejection and documented legacy migration tests.

## 8. Integration order

1. Stabilize the dense baseline and experiment metadata.
2. Converge LCSI parameter namespace, typed-record batch contract, training policy, and checkpoint schema.
3. Finish standalone MoE edge/gradient/telemetry tests; keep it outside default FFN.
4. Finish LoRA/EWC/replay checkpoint lifecycle and approval boundary.
5. Run isolated A1-A6 ablations.
6. Run A7-A9 only after isolated components pass.
7. Promote only after sealed benchmark + exact-HEAD CI + independent review.

## 9. Current evidence boundary

This contract is an integration target, not a test report. Open pull requests and queued Actions are not merged or validated capabilities. Every implementation report must cite exact PR/head SHA, workflow run/job conclusions, test command and counts, and artifact paths. If no real pretrained checkpoint or human-labeled sealed set exists, report that limitation explicitly; synthetic smoke data is not a language-capability benchmark.
