# ADGI repetitive-generation root-cause investigation — 2026-12-29

## Executive finding

The current repetitive/degenerate generation is primarily a **training-signal and training-stage failure**, not evidence that decoding temperature alone is wrong.

The inspected OASST1 pilot checkpoint was initialized randomly and trained directly with dialogue SFT on a small selected subset. It was not initialized from a language-pretrained ADGI base checkpoint. The run used 2,048 selected original bilingual dialogue examples (1,024 zh and 1,024 en), which expanded to 3,133 target windows, and trained for only one epoch / 1,567 optimizer updates. It supervised 413,307 assistant target tokens.

That is not a valid substitute for the planned from-scratch language pretraining stage. A 39,599,616-parameter model cannot be expected to acquire robust general language modeling and dialogue behavior from this small SFT-only pilot. The run is useful as an end-to-end engineering diagnostic, but not as evidence that the 12-layer architecture itself cannot learn.

## Exact checkpoint evidence

Source workflow:
- Run: `51895018992`
- Commit: `58b8d1845772b43ecd2c969ed3ceab21da90d0ac`
- Artifact: `17892575500`
- Checkpoint SHA-256: `dd628abd8e859bf661b3a50ed53f7035c3c9aff59234feb0771539b57b14bcaf`
- Training report SHA-256: `e2ae1e903414d8cba8f9caeb9c83870447b91d5af4de790bded23f1f7cc0eb7f`

Model:
- 12 layers, d_model 512, 8 attention heads, 4 KV heads
- 8,192-token byte-BPE vocabulary
- 39,599,616 parameters
- Random initialization; no base pretraining checkpoint was supplied
- One epoch, 1,567 optimizer updates
- 3,133 expanded train windows from 2,048 selected original examples
- 696 expanded validation windows from 464 selected original examples
- 413,307 supervised train target tokens; 89,566 validation target tokens
- Train LM loss 7.8802; validation LM loss 7.5765

The run's provisional generation gate is **NOT_PASSED**:
- Held-out next-token Top-1 accuracy: 1.0321%
- Held-out token perplexity: 2,074.95
- First response token accuracy: 0%
- Greedy generation: 12/12 samples mechanically flagged
- Sampling generation: 0/12 mechanically flagged, but manual inspection of the saved examples shows malformed, incoherent or extremely short outputs. Passing a simple repetition detector is not a quality pass.

## Direct evidence of output-distribution collapse

The teacher-forced token diagnostic contains 23,351 target positions. The most common model predictions were:

| Token ID | Decoded piece | Prediction count | Share |
|---:|---|---:|---:|
| 286 | `, ` | 13,488 | 57.76% |
| 282 | ` the ` | 3,450 | 14.77% |
| 36 | space | 2,910 | 12.46% |
| 274 | `的` | 1,812 | 7.76% |
| 2 | EOS | 886 | 3.79% |
| 271 | `，` | 750 | 3.21% |

The model's top predicted token alone accounts for about 57.8% of all teacher-forced positions, while that token appears only 102 times among the most common target-token counts in the same diagnostic. This is strong evidence that the output distribution has collapsed toward a few high-prior tokens rather than tracking the conditional target distribution.

Examples from the saved greedy outputs include a Chinese response consisting of repeated `的` and multiple empty responses. Seeded sampling avoids the detector's long-repeat rule but produces fragments such as mixed punctuation/letters, very short phrases, or a single quote. Therefore, changing decoding parameters cannot repair the underlying model state.


## 12-layer attention ablation result (completed 2026-12-29)

The actual checkpoint was successfully downloaded and evaluated by workflow run `52417006272` (commit `52c71d3261978ec90182d12b2ef186476f938226`). The workflow completed successfully and uploaded artifact `18099224648`. Both reports confirm the checkpoint has 12 layers.

The expanded bilingual development set contains 48 curated contrast cases (24 zh, 24 en; four cases per relation family):
- Baseline positive-preference rate: **47.92%** overall (58.33% zh; 37.50% en).
- Baseline mean preference margin: **0.0233**, effectively near zero for this small set.
- Zeroing layer 1 attention changed mean margin by +0.0558; its matched random-direction control changed it by +0.0712.
- Zeroing layer 2 changed mean margin by -0.0098; the remaining layer changes were close to zero.
- The matched random-direction controls show comparable effects, so the observed layer-1 sensitivity is not evidence of a learned, layer-specific semantic function.

The smoke set (24 cases) showed a 70.83% baseline preference rate, but the expanded set fell to 47.92%; this illustrates why the smoke set cannot be used as a competence claim.

**Interpretation:** these results do not establish that the 12-layer attention stack is broken. The checkpoint already fails basic generation and next-token diagnostics, and its contrast preference is near chance on the expanded set. Attention ablation on an unqualified model cannot reliably identify learned layer roles. Do not add architectural complexity or make layer-specific causal claims from this run.


## Root-cause ranking

### Confirmed primary cause: dialogue SFT was used as the only learning stage

The run explicitly records `initialization=random_from_scratch`. The SFT task masks context and supervises assistant-response tokens only. There is no preceding broad next-token pretraining stage. The selected 413k supervised tokens are far too small to establish general language competence for this randomly initialized 39.6M-parameter model.

The existing SFT script already supports `--base-checkpoint` and exact tokenizer restoration. The pilot workflow did not use that path. Future dialogue SFT must consume a separately trained, validated ADGI base checkpoint.

### Confirmed contributing limitation: extremely narrow pilot sample and one epoch

The bilingual pilot selects only 1,024 original examples per language and trains one epoch. It is a smoke/engineering pilot, not a sufficient dialogue-learning curriculum. It cannot establish generalization or stable token prediction.

### Observed symptom: highly concentrated token predictions

The model assigns most teacher-forced predictions to a handful of punctuation, whitespace and common-word tokens. This directly explains the repeated-character / repeated-token generation mode.

### Not established as primary causes

The available evidence does not yet prove that:
- the Transformer attention implementation is defective;
- FP32 precision caused the collapse;
- the 8,192 BPE vocabulary itself is the root cause;
- EOS handling or temperature/top-k/top-p is the primary cause.

These require isolated controlled tests. Do not change multiple factors together or attribute causality from correlation.

## Important measurement gaps to close

1. Preserve per-step or per-fixed-token-interval training loss, validation loss, gradient norm, learning rate and update count. The current report has only one epoch aggregate, so it cannot show when collapse begins or whether the objective plateaus.
2. Add validation diagnostics by language and target position: first response token, early/middle/late target tokens, token NLL, Top-1/Top-5, entropy, and predicted-token concentration.
3. Record target-token frequency and tokenization statistics for the exact selected train/validation subsets, not just corpus-level counts.
4. Verify every training batch has nonzero assistant-only shifted targets and that EOS supervision is present at intended response boundaries.
5. Inspect generated samples with both deterministic decoding and fixed-seed sampling; never treat a mechanical repetition detector as semantic acceptance.
6. Run a tiny controlled overfit test on a handful of examples. The model should memorize these examples and reproduce them under teacher-forced and free-generation checks. Failure would point toward objective, masking, shift, tokenizer, or generation-path defects rather than corpus scale alone.

## Correct next experiment sequence

1. **Do not continue treating this SFT-only checkpoint as a candidate conversational model.** Retain it as a diagnostic baseline.
2. Complete the separate tokenizer study on an approved, frozen corpus. Do not pick 8K/32K or sample budget by intuition.
3. After source/license/privacy approval, run real from-scratch next-token pretraining on a sufficiently large communication-oriented natural-language corpus. Use the 12-layer baseline and record the full learning curve. No third-party pretrained weights.
4. Validate the base model on held-out natural-language text and free generation before SFT. Require non-collapsed predictions, stable EOS behavior, and intelligible outputs.
5. Fine-tune the validated base checkpoint using the existing `--base-checkpoint` path and a larger, properly stratified multi-turn dialogue set.
6. Re-run the same frozen dialogue evaluation and compare against this checkpoint. Change one major factor at a time.

## Decision

The current checkpoint **fails conversational generation acceptance**. It does not falsify the 12-layer architecture. The next priority is to build and validate the missing from-scratch base-pretraining stage, not to tune sampling settings or expand attention ablations as though the model were already language-competent.

Corpus legal/rights approval remains a separate gate. The pilot's internal-research status is not production training authorization.


## Training-objective and gradient-path source audit

A source-level audit of `adgi/native_dialogue_sft_data.py`, `adgi/native_transformer.py`, and `adgi/native_training.py` was completed after the checkpoint investigation.

### Checks that currently appear correct

- Dialogue SFT labels mask the prompt/context with `-100`; only assistant response tokens are supervised.
- Long assistant responses are split into windows while retaining the user context and prior assistant-response suffix as history.
- The SFT dataset asserts that every supervised window has user context and that the supervised target-token count equals the intended target-token count exactly once.
- The Transformer loss uses the standard causal next-token alignment: `logits[:, :-1]` are compared against `labels[:, 1:]`, with `-100` ignored.
- Training target-count accounting also counts `labels[:, 1:]`, so gradient-accumulation weighting is aligned with the actual shifted objective.
- Gradient accumulation weights each microbatch loss by its valid next-token target count; this avoids giving short and long microbatches equal weight when their target-token counts differ.
- Gradient clipping is applied before each AdamW update.

No confirmed off-by-one, prompt-loss leakage, or target-count weighting defect was found in these inspected paths. This is a code inspection finding, not proof that every possible batch shape or data path is correct.

### Confirmed observability gap

The training loop records an epoch-level aggregate loss and validation result, but does not preserve per-update loss, pre-clipping gradient norm, learning rate, or prediction-distribution diagnostics. If training is interrupted by `max_steps` before the epoch completes, the loop exits before appending the epoch record/checkpoint. This makes it difficult to determine whether the model's output collapse was present from initialization, emerged during optimization, or followed an unstable interval.

### Next engineering action

Add bounded, opt-in per-update diagnostics to the native training loop:
- global step and epoch;
- target-token-weighted LM loss for the optimizer update;
- pre-clipping gradient norm;
- learning rate;
- valid supervised target-token count;
- finite-value checks;
- periodic/final diagnostic records that survive an intentional max-step stop without falsely marking the epoch complete.

Keep these records bounded (configurable interval and capped history) and checkpoint-compatible. Add deterministic unit tests for metric weighting, clipping-norm capture, max-step partial-run reporting, and resume continuity before using the diagnostics in a new training run.

### Interpretation

The source audit did not uncover a demonstrated causal bug in label shifting or gradient accumulation. The confirmed failure remains that a randomly initialized model was trained only on a very small dialogue-SFT subset, with no preceding base-language pretraining. The missing per-update observability is an additional engineering defect because it prevents a trustworthy diagnosis of the learning trajectory.

## Follow-up: bounded update diagnostics implemented and cloud-verified (2026-12-30)

The observability gap above has now been addressed in the native training path and exposed through the pretraining CLI.

### Captured per-update fields

- Epoch and global optimizer step.
- Target-token-weighted language-model loss for the complete gradient-accumulation group.
- Total gradient norm returned by `clip_grad_norm_` before clipping.
- Learning rate for each optimizer parameter group.
- Number of valid shifted target tokens in the update.

The diagnostic interval and maximum retained record count are configurable through `--diagnostic-interval-steps` (default 100) and `--max-diagnostic-records` (default 1000). The CLI report emits these records under `step_diagnostics`. Records are finite-value checked and bounded. The final optimizer update of an epoch is retained even if it does not land on the configured interval.

A completed epoch writes the bounded diagnostics into checkpoint training state; resume restores and continues the retained history. A `max_steps` interruption returns diagnostics for the partial run but deliberately does not save a checkpoint that would falsely advance the epoch/data cursor. Thus partial-run diagnostics are available to the caller, while the previous completed checkpoint remains the recoverable state.

### Cloud verification

- Latest workflow: `52418151942`
- Verified commit: `22e0107ba5b0adc84768f4d598a2d7a1bf1d522f`
- Conclusion: `success`
- Tokenizer sampling + pretrain CLI regression: 19 tests passed.
- Native training regression: 54 tests passed, including diagnostics, final-step retention, bounded history, partial-stop behavior and resume continuity.
- Attention diagnostic case validation: 5 tests passed.
- Diagnostic script compilation passed.
- Actual 12-layer pilot checkpoint download, layer ablations, expanded bilingual development-set run and artifact upload all passed.

The cloud run's expanded 48-case set still reports baseline positive preference of 47.92% and mean margin 0.02327. Layer-1 attention ablation changes the margin by +0.05583, while its matched random-direction control changes it by +0.0712; this remains insufficient evidence for a learned layer-specific semantic role. These measurements are diagnostics on the already-unqualified SFT-only checkpoint, not a language-competence result.

### Prediction-distribution evaluation: implemented and exact-HEAD cloud-verified (2026-12-30)

The prediction-distribution metrics listed as a remaining gap in the earlier report have since been implemented in `evaluate_native_transformer()` and covered by a deterministic regression test.

The validation report now includes:

- Token-weighted Top-1 and Top-5 next-token accuracy.
- Mean next-token predictive entropy in nats.
- The five most frequently selected argmax token IDs, counts and shares; the leading token share is an immediate concentration signal.
- First supervised target-token accuracy per sequence.
- Early, middle and late response-position Top-1 accuracy, with token denominators for each segment.
- Total valid shifted target-token count.

The implementation processes valid positions in bounded chunks and accumulates counts rather than retaining full-vocabulary logits or per-token traces. It checks finite logits and verifies that diagnostic target accounting matches the training loss target count. The deterministic test checks top-k accuracy, token concentration, entropy, first-token accuracy, position-segment accuracy and restoration of the model's original train/eval mode.

The pretraining CLI already places the returned validation dictionary inside each completed epoch's `history[].validation` record. These metrics are evaluation-time measurements, not per-update training metrics; the latter remain separately available under `step_diagnostics`.

### Exact-HEAD cloud verification

- Branch HEAD: `ca14e7c5fe6072a42455b10542d46a75e0131a2c`
- Workflow run: `52713240989`
- Workflow conclusion: `success`
- The run's diagnostic-tests job completed successfully, including tokenizer/CLI regression, native training regression, attention diagnostic tests, script compilation, and the actual 12-layer checkpoint ablation and expanded bilingual development-set analysis.

### Interpretation and remaining limitations

These metrics can expose a collapsed argmax distribution or a position-specific failure, but they do not establish readable dialogue. Top-1/Top-5 are teacher-forced next-token metrics; entropy and top-token concentration are distribution diagnostics, not standalone quality scores. They do not replace independent generation evaluation, human blind review, or a sufficiently broad held-out dialogue benchmark. The current metrics also aggregate positions across sequences for early/middle/late segments; they do not yet provide per-example confidence intervals or language/source-stratified summaries. Those should be added only when the approved corpus and evaluation split are available, so strata and thresholds are defined before seeing results.
