# ADGI CMR capacity curve and four-arm ablation protocol

Status: research protocol plus additional held-out telemetry. No result is claimed until exact runs complete.

## Scope separation

The retired 614,400-byte threshold is not a product ingress limit or a model-context target. Raw UTF-8 ingress uses a configurable 4 MiB safety guard; whole-request model context is token-budgeted (128K first stable milestone / 256K formal design target). This experiment is a separate question: how much useful cross-chunk information a bounded recurrent state carries during causal training/evaluation. It does not turn either byte guard or context-window target into a pretraining-document requirement.

The existing multi-document runner remains opt-in and separate from the default native-pretraining CLI. Its current backend is the latent-reducer path. The current report's memory-on/off comparison uses the same trained Transformer weights; memory-off disables recurrent memory only during matched evaluation. This is a useful inference ablation, but it is not the four-arm training ablation and must not be described as one.

## Fixed-state capacity calculation

For the canonical 48-layer profile with d_model=256, a latent state of 32 slots in FP32 contains:

- 32 × 256 × 4 = 32,768 bytes = 32 KiB.

This is the recurrent latent tensor only. It excludes model parameters, activations, temporary attention tensors, evidence/source storage, Python objects and allocator overhead. The benchmark must report the actual state tensor shape, dtype, element count and storage bytes from the run; the formula is not a substitute for measurement.

Use memory_slots=32 for the 32 KiB state arm. Keep chunk size, model, tokenizer, optimizer budget and evaluation corpus fixed across context-length arms. Do not silently enlarge the state at longer lengths.

## Capacity curve

Run 1K, 4K, 16K and 64K token documents. These are token counts after the frozen tokenizer, not UTF-8 byte lengths. The runner must record actual token counts and target counts. Use at least three independent seeds and paired memory-on/memory-off evaluations on the same held-out document and exact same trained weights.

Report per held-out document and aggregate:
- all-target held-out nats/token and perplexity;
- last-quarter held-out nats/token and exact target count (late loss avoids early easy tokens diluting the long-range signal);
- memory-on minus memory-off deltas for both measures;
- memory writes consumed, number of chunks, recurrent state shape/dtype/bytes;
- document split-family IDs and source hashes, optimizer steps, training token budget, run identity;
- per-module gradients and parameter deltas, wall time, peak RSS/VRAM, device and software versions.

Interpretation:
- A growing memory-on advantage with increasing length is evidence that recurrent state remains useful over the tested range.
- A repeatable plateau alone is not proof of capacity saturation. It may mean the task does not require earlier context, the model has learned the answer pattern, or the memory encoder cannot preserve the relevant fact.
- Capacity saturation requires the state to be at its fixed bound plus a repeatable fall/plateau in evidence retrieval or late-context quality as distance grows, compared with a larger-state control.
- Add a larger-state control (for example 64 slots / 64 KiB) only after the fixed 32 KiB sweep; do not compare different budgets without labeling them.
- Synthetic key/value retrieval tests establish controlled retrieval behavior only. They do not establish natural-language generalization. A separate provenance-qualified natural-text held-out evaluation is required.

## Automated paired sweep runner

The orchestration script is `scripts/run_cmr_capacity_sweep.py`. Prepare four independent, provenance-qualified JSONL corpora under `DATA_ROOT/1024/corpus.jsonl`, `DATA_ROOT/4096/corpus.jsonl`, `DATA_ROOT/16384/corpus.jsonl`, and `DATA_ROOT/65536/corpus.jsonl`. Each document must be within the configured token-length band after the frozen tokenizer, contain acquisition/license evidence, and have a document-specific split-family ID. Use at least four documents per length corpus; use more in real runs so the held-out estimate is not dominated by one document.

Example command:

```bash
python -m scripts.run_cmr_capacity_sweep \
  --data-root /path/to/capacity-corpora \
  --tokenizer-artifact /path/to/frozen-tokenizer.json \
  --output-dir /path/to/capacity-results \
  --lengths 1024,4096,16384,65536 \
  --seeds 17,29,43 \
  --profile adgi_48l \
  --chunk-size 256 \
  --memory-slots 32 \
  --epochs 1 \
  --device cuda
```

The runner validates actual token lengths, train/held-out family and normalized-content separation, requires equal total training target-token budgets across all length arms, and packs documents into exact 65,536-target-token optimizer steps by default. Thus each length arm has equal optimizer-step count, equal total target tokens, and equal tokens per step; any non-divisible or unequal corpus budget fails closed. It writes each checkpoint/report under a unique length/seed directory, hashes checkpoints incrementally, and atomically updates the aggregate report after every completed run. An interrupted sweep remains marked RUNNING with completed run records preserved. Smoke-profile results validate orchestration only and are not canonical 48-layer measurements.

## Four-arm training ablation

Run on a separate research branch, not as a prerequisite for candidate software CI:

1. base-only: ordinary causal Transformer, no context prefix and no recurrent memory;
2. context-prefix-only: the existing context-prefix dataset/conditioning path;
3. CMR-only: recurrent cross-chunk memory with per-document reset;
4. joint: context-prefix plus recurrent CMR.

All arms share model initialization, tokenizer artifact, document-family split, effective training tokens, target tokens per optimizer step, optimizer-step count, chunk size, optimizer and random seeds. Also report parameter count and effective training tokens per trainable parameter as a descriptive secondary statistic; it is not a substitute for matching token and optimizer budgets. Where an arm has no memory parameters, report that explicitly rather than inventing zero gradients. Keep the existing default pretraining path unchanged until this ablation shows a repeatable benefit.

The four arms must report the same held-out metrics as the capacity curve, plus objective decomposition, per-module gradient and parameter-relative update norms, checkpoint identity, and per-document reset audit events (reset count, pre-reset and post-reset state digests, and confirmation that no read crossed a document boundary). For training fairness, compare exact total target tokens, exact tokens per optimizer step and optimizer-step count; epochs or document count alone are not a budget.

## Leakage and fairness controls

- Split by normalized exact content and split_family_id before tokenization; all family members stay in one partition.
- Keep generated fact values and document IDs disjoint across train and held-out families.
- Fit or select the tokenizer on training data only; freeze and fingerprint it before any arm is run.
- Memory-off must start from empty state and never call a write/retrieve path. It must use identical token positions, target positions and trained model weights for the inference-only paired comparison.
- Every document starts with a fresh request-local memory state. The reset is an explicit event with before/after digest; do not reuse state across documents.
- Count actual optimizer updates and target tokens, not merely epochs or documents. Match the optimizer-step/token budget across arms.
- Report documents with zero memory writes as base-only exposure; exclude them from the memory-loss denominator and show their count.
- Use at least three seeds. Report per-seed values and paired confidence intervals; do not hide negative seeds in a mean.
- A smoke test or successful CI run proves code-path correctness only, not a measured capacity curve or quality improvement.

## Current implementation delta

The opt-in multi-document runner emits paired late-quarter held-out loss for memory-on and memory-off, actual recurrent-state tensor byte count, explicit per-document reset events with pre/post digests, and optimizer target-token accounting. It supports strict fixed-token optimizer steps; the capacity sweep requires equal total train target tokens and exact per-step token budgets across length arms. `lm_loss` returned by `backward_document` is already a token-weighted mean over TBPTT windows; multiplying it by that document's target count correctly recovers the numerator for corpus-level nats/token aggregation. This is not a double-weighting defect.

Still not implemented by this protocol: the base/context-prefix/CMR/joint training arms, controlled larger-state arm, and production natural-language evaluation. The capacity runner's token-budgeted sweep is now implemented but still requires actual provenance-qualified corpora and completed measured runs; no capacity or quality conclusion is claimed.

## Promotion rule

Do not wire CMR into default native pretraining, change the canonical model profile, or claim a memory capability based on CI green alone. Promotion requires:
- exact-head CI green;
- multi-seed capacity curve with held-out late-context gains;
- four-arm ablation showing CMR or joint improvement against matched baselines;
- no document leakage and auditable state resets;
- measured compute/memory costs on named target hardware;
- separately, token-budgeted 128K first-stable / 256K formal whole-request runtime tests with a trained 48-layer model and production tokenizer; raw-byte ingress safety is tested independently against the configured 4 MiB guard.
