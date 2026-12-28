# ADGI Research: Autoregressive Repetition Degeneration and Termination Failure

Status: research protocol / baseline established; causal experiments not yet run  
Date: 2026-12-28  
Baseline PR: #349, commit 27d6527924c4d9eb8ce6b7222410b9752cec764c  
Baseline run: 52123905021

## 1. Research question

Why does an ADGI-native autoregressive Transformer enter repetitive generation loops, and why does it fail to terminate at the correct EOS boundary? Determine whether the dominant causes arise from (a) training-corpus repetition and sampling, (b) next-token objective/probability calibration, (c) model capacity and learned representations, (d) decoding policy, (e) sequence construction/target alignment/EOS supervision, or (f) implementation defects in incremental decoding, KV cache, positional handling, or stop logic.

The objective is not merely to reduce a repetition metric. It is to explain and correct the mechanism without damaging fluency, semantic continuity, factual consistency, language coverage, or correct termination.

## 2. Baseline evidence (observed, not inferred)

PR #349 records a from-scratch OASST1 pilot:
- 12-layer Transformer, d_model=128, 4 attention heads / 2 KV heads, d_ff=352; 2,346,880 parameters.
- Vocabulary 1,024; tokenizer trained from a 200,000-byte sample.
- Sequence length 128; 3,000 selected conversation-tree documents; 2,700 train / 300 validation; 9 epochs.
- Training loss decreased from 4.2769 to 2.2581. Best validation loss was 2.7473 at epoch 8 (epoch 9: 2.7532).
- Held-out generation: 12 samples (6 Chinese, 6 English); UTF-8 and reserved-token validity 100%, no empty outputs.
- Greedy: 0/12 EOS; 12/12 reached the 80-token cap; mean repeated n-gram ratio 50.2%.
- Sampling: 2/12 emitted EOS and 10/12 reached the cap; mean repeated n-gram ratio 3.6%.
- Only 1/12 held-out prompts had the reference document EOS within the 80-token generation horizon. Neither decoding mode emitted EOS for that terminal reference; the two sampled EOS events were premature on non-terminal references.
- Human readability review was required and the capability result was NOT PASSED.

Interpretation: the large greedy-vs-sampling repetition gap is evidence that decoding policy strongly affects observed repetition on this checkpoint. It does not establish that the underlying model distribution is healthy. Sampling's lower repeated n-gram ratio is not a pass: termination was still incorrect and semantic quality was not established. The EOS statistics are severely underpowered because only one sample had a true EOS inside the tested horizon.

## 3. Competing hypotheses

H1 — Corpus repetition exposure: duplicate/near-duplicate documents, repeated answer templates, repeated conversation turns, or repeated fragments in selected paths teach excessive probability to repeat.

H2 — Sampling/replay distortion: language balancing or other replacement sampling overexposes a small set of minority-language blocks, causing memorized local loops. Measure unique-document and unique-block exposure, not only token parity.

H3 — Objective-induced repetition bias: token-level maximum-likelihood training can overestimate repeated continuations and fail to penalize globally degenerate sequences.

H4 — Self-reinforcement: once a sentence/phrase repeats in the generated context, its conditional probability rises, making further repetition more likely.

H5 — Greedy decoding amplification: argmax repeatedly chooses a locally dominant continuation; stochastic sampling can break the loop without repairing the model distribution.

H6 — EOS supervision/data-boundary failure: EOS may be too rare, inconsistently appended, removed by windowing/truncation, or inadequately represented in targets; the model may not learn when a document/turn should terminate.

H7 — Evaluation horizon mismatch: if the true EOS lies beyond max_new_tokens, failure to emit EOS is not evidence of EOS prediction failure. Conversely, premature EOS on non-terminal references is a separate failure. Evaluation must distinguish both.

H8 — Incremental decoding implementation defect: KV cache, cache mask, position offset/rotary position, context-window rollover, or cache-vs-full-forward mismatch changes logits and may create artificial repetition.

H9 — Capacity/context/tokenizer limitation: the small 2.35M model, 128-token context, 1,024-token vocabulary and small tokenizer sample may fail to represent long-range discourse and diverse lexical continuations. These are confounders, not established root causes.

H10 — Training instability or optimization pathology: gradient scale, non-finite values, optimizer state, overfitting, or checkpoint selection may cause output distribution collapse even while average loss improves.

## 4. Research principles

1. Keep one checkpoint fixed when comparing decoding strategies.
2. Change one factor at a time; record exact data, code, seed, checkpoint hash, tokenizer hash, prompt IDs, and generation configuration.
3. Separate token-level repetition, phrase/sentence loops, cross-prompt sameness, semantic incoherence, and EOS failures.
4. Do not use repetition penalties, no-repeat n-gram masks, or Unlikelihood/DITTO as a first-line patch. First establish the baseline mechanism.
5. A lower repetition score is not sufficient if output becomes random, incoherent, prematurely terminated, or less useful.
6. Report Chinese and English separately, plus mixed-language prompts.
7. Small pilot metrics are diagnostic only. Use confidence intervals and enough independent prompts/checkpoints for claims.
8. Preserve a clean unmodified baseline checkpoint and immutable evaluation set.

## 5. Experimental programme

### Phase A — Reproduce and instrument the baseline

- Recover the exact checkpoint and held-out generation artifact from run 52123905021.
- Re-run the exact 12 prompts with greedy, temperature/top-k, and temperature/top-p, fixed seeds.
- Expand to at least 100 independently held-out prompts per language when compute permits; stratify by prompt length, source tree, and expected continuation length.
- Record per-step top-1/top-5 probabilities, entropy, logit margin, EOS probability/rank, token IDs, and generated text.
- Detect loop onset, repeated spans, repeated 2/3/4-grams, longest repeated span, repetition bursts, and cross-prompt output similarity.
- Human review with a fixed rubric: grammaticality, coherence, relevance, continuity, repetition, and termination.

### Phase B — Separate decoder effects from model-distribution effects

Using identical weights and prompts:
- Greedy (temperature 0).
- Sampling grid over temperature, top-k, and top-p.
- Repetition penalty only as a diagnostic arm, never as the baseline.
- Special-token masking ablation (mask PAD/BOS/UNK where semantically invalid; preserve EOS).
- Compare first-step and later-step probability distributions, including probability changes after one, two, and three repeated copies of a sentence.
- Test whether loop onset correlates with low entropy, a large top-1 margin, or a sharply increasing conditional probability for the repeated span.

### Phase C — Validate the inference implementation

- Compare full-sequence forward logits against token-by-token cached logits at every position, within numerical tolerance.
- Test batch size 1 and >1, mixed prompt lengths, padding masks, cognitive context off/on where supported, and context-window rollover.
- Verify cache length, attention masks, position offsets, and token device/dtype.
- Compare generation with KV cache enabled and disabled.
- Verify finished sequences do not continue accumulating tokens while other batch members continue.
- Test EOS stopping independently: immediate EOS, delayed EOS, no EOS, EOS in a mixed batch, and EOS exactly at the generation boundary.
- Do not declare a KV-cache bug without a reproducible logit mismatch.

### Phase D — Audit corpus and target construction

- Compute exact duplicate and near-duplicate rates at document, conversation-turn, answer, sentence, and token-span levels.
- Measure repeated n-gram distributions in raw train data and in the actual sampled training stream.
- Track document/tree IDs, path selection, source IDs, and block IDs through sampling.
- Quantify unique blocks seen per epoch, replay count per block, effective unique-token exposure, and language-specific exposure.
- Audit BOS/EOS frequency, EOS position distribution, truncation rate, documents lacking EOS, and whether EOS survives block creation and collation.
- Verify causal shift and labels: input position t predicts target position t+1; padding is ignored; each document's EOS is supervised exactly as intended.
- Ensure train/validation split isolation at conversation-tree and near-duplicate cluster levels.

### Phase E — Controlled training ablations

Only after Phases A-D:
- Baseline MLE with unchanged data.
- Deduplicated corpus (exact only), then near-duplicate filtering as a separate arm.
- Repetition-aware attention dropout / repetition filtering, with data volume and token budget controlled.
- Compare sampling plans with matched token budgets and different unique-block coverage.
- Compare EOS-aware data construction while keeping all other settings fixed.
- Compare checkpoint trajectories, not only final checkpoints.
- Keep model/tokenizer/context fixed within each ablation family; capacity changes form a separate experiment.

### Phase F — Objective interventions

Only if evidence points to learned probability bias:
- Token-level Unlikelihood Training.
- Sequence-level unlikelihood / DITTO-style pseudo-repetition examples.
- Self-contrastive training against an earlier checkpoint.
- Compare MLE and each intervention under matched tokens, compute, and data.
- Evaluate perplexity, next-token accuracy, repetition, fluency, semantic relevance, EOS precision/recall, and human preference.
- Check whether the method merely suppresses legitimate repetition (lists, quotations, emphasis, code, repeated names).

## 6. Metrics and acceptance gates

### Repetition
- repeated 2/3/4-gram ratio
- longest repeated span and its fraction of output
- repeated-token ratio
- loop onset token index
- number and duration of repeated cycles
- distinct-n and vocabulary diversity (diagnostic, not standalone quality scores)
- cross-prompt self-similarity / self-BLEU (interpreted with prompt strata)

### Termination
- EOS precision on genuinely terminal references
- EOS recall when reference EOS lies inside generation horizon
- premature EOS rate on non-terminal horizons
- max-token truncation rate
- termination calibration by continuation length

### Language quality
- human-rated fluency, coherence, relevance, and continuity
- language integrity and cross-language contamination
- invalid UTF-8 / invalid special token / empty-output rates
- validation loss/perplexity and next-token accuracy

### Engineering correctness
- cached vs uncached logits equivalence
- deterministic replay of prompts/configuration
- no NaN/Inf in loss, gradients, parameters, or optimizer state
- checkpoint reproducibility and complete artifact provenance

No single metric can pass the model. Repetition improvements must not come at the cost of semantic quality or correct EOS behavior. Define numeric thresholds only after establishing metric distributions on human text and baseline generations; do not invent arbitrary universal thresholds from 12 samples.

## 7. Decision rules

- If greedy repeats but sampling does not, and cached/uncached logits match: decoder amplification is supported; continue probing model probability dynamics.
- If both repeat and training data contains corresponding repeated spans: corpus exposure is supported; test deduplication under controlled token budgets.
- If repetition appears only with KV cache or at context rollover: investigate inference implementation before changing training.
- If EOS fails only when true EOS is beyond the generation horizon: no EOS conclusion can be drawn from that sample.
- If EOS is premature on non-terminal references: investigate EOS probability calibration and target construction.
- If EOS is absent even when it is within horizon across a sufficiently powered set: investigate EOS exposure, target alignment, and model capability.
- If MLE checkpoints show increasing repetition while validation loss improves: inspect probability calibration and checkpoint-wise generation; do not assume more epochs will help.
- Apply objective changes only when the evidence implicates the objective/model distribution.

## 8. Literature anchors

- Welleck et al., ICLR 2020, *Neural Text Generation with Unlikelihood Training*: https://arxiv.org/abs/1908.04319
- Xu et al., NeurIPS 2022, *Learning to Break the Loop*: https://proceedings.neurips.cc/paper_files/paper/2022/hash/148c0aeea1c5da82f4fa86a09d4190da-Abstract.html
- Li et al., NeurIPS 2023, *Repetition In Repetition Out*: https://proceedings.neurips.cc/paper_files/paper/2023/hash/e6c2e85db1f1039177c4495ccd399ac4-Abstract.html
- Guan & Huang, Findings ACL 2023, *Mitigating the Learning Bias towards Repetition by Self-Contrastive Training*: https://aclanthology.org/2023.findings-acl.431/
- Welleck et al., EMNLP 2020, *Consistency of a Recurrent Language Model With Respect to Incomplete Decoding*: https://aclanthology.org/2020.emnlp-main.454/ (termination/decoding consistency background; verify exact applicability to this Transformer implementation before adopting a method).

## 9. Current status and next actions

Completed:
- Established the PR #349 run as the baseline evidence.
- Identified a large greedy-vs-sampling repetition gap.
- Identified EOS evaluation-horizon confounding and premature sampled EOS.
- Identified the need to separate decoder, data, objective, and termination mechanisms.

Not yet completed:
- Download/review baseline generation artifact and exact checkpoint.
- Reproduce outputs with expanded prompts.
- Run cached-vs-uncached logit equivalence tests.
- Audit exact/near duplicates and EOS target distribution.
- Run controlled training ablations or objective interventions.

No code repair, retraining, merge, release, or deployment is claimed by this research protocol. Keep the research branch isolated from the active PR/long-running training branch until the experiment plan and resource impact are reviewed.


## 10. Artifact forensic review (2026-12-28)

The baseline workflow artifact was downloaded and its archive contents inspected. Artifact identity was verified against the PR metadata:
- Artifact ID: 17985001010
- SHA-256: d7eeed577bafedc05ad5bdb7724be1f041847994fd509e93ddc0df9ee8ed7890
- Contents: source-manifest.json, training-report.json, documents.jsonl, native-12l-causal.pt, native-12l-causal.pt.best, heldout-generations.jsonl.
- The training report confirms 21,888 optimizer steps, 9 completed epochs, best validation epoch 8, and no stale-checkpoint warning. The artifact contains both the final and selected-best checkpoint; future reproduction must explicitly use the best checkpoint recorded by the evaluation workflow, not assume the final checkpoint is equivalent.

### Direct observations from per-sample token traces

- The raw generation records preserve token IDs and decoded text, allowing loop analysis at token level.
- Several greedy outputs contain exact short token-cycle repetition, not merely repeated semantic wording. One Chinese sample repeatedly emits the same five-token cycle; an English sample repeatedly emits the token sequence decoded as "Programming Language"; another sample repeats a colon token for most of the remaining generation window.
- Other outputs show phrase-level or template-level recurrence (for example repeated "you can help..." structures) and malformed cross-domain/code contamination.
- Sampling breaks many exact greedy cycles, but its outputs remain incoherent and can contain unrelated fragments. This confirms that lower repeated-3-gram ratio is not equivalent to improved dialogue ability.
- The stored artifact has no per-step logits, entropy, top-1 margin, or EOS probability traces. Those quantities cannot be reconstructed from generated token IDs alone.

### Source-level implementation audit (static inspection only)

Files inspected at the baseline PR head:
- adgi/native_transformer.py
- adgi/native_data.py
- scripts/evaluate_native_pretrain_generation.py
- tests/test_native_transformer.py

Findings:
1. The generation loop applies temperature, top-k and top-p filtering, but does not explicitly mask PAD/BOS/UNK logits before selection. The evaluator separately detects these forbidden IDs, and this baseline's 12 outputs happened not to contain them. This is a real defensive-generation gap to test and close; it is not yet shown to be the cause of the observed repetition.
2. The evaluator's machine hard-failure helper checks invalid UTF-8, forbidden special tokens and empty output. Repetition and EOS statistics are computed and reported, but are not part of that helper's hard-failure list. Therefore a successful process exit means machine-valid output, not acceptable language generation. PR #349 correctly labels capability NOT PASSED; preserve this distinction and add a separate capability gate rather than overloading syntax/validity checks.
3. TokenBlockDataset encodes each document with BOS and EOS and uses a one-token overlap between blocks. This construction appears to preserve next-token targets across block boundaries and retain the final EOS target. Static inspection does not establish a data-boundary defect; the EOS audit must still verify actual labels and truncation.
4. Existing tests cover short cached-vs-full forward parity, context-prefix cache parity, and per-row EOS stopping. The inspected test names do not establish an end-to-end generation equivalence test across repeated cache rollover at the active-window boundary. Add that exact regression test before attributing loops to or ruling out cache/position handling.
5. The generation implementation resets and prefills from the latest active text window when the KV cache reaches max_seq_len. This appears intentional sliding-window behavior. It must be compared numerically against a reference uncached implementation at every step, especially at the rollover boundary; static reading alone cannot certify it.
6. Finished rows are forced to emit EOS while other batch rows continue. This produces repeated EOS IDs in the returned raw batch tensor after a row has finished; the evaluator strips after the first EOS. That behavior is covered by a test and is not itself evidence of a user-visible repeated-text loop, but downstream consumers must stop at the first EOS.

### Revised evidence-based priorities

Priority 1 — Add probability instrumentation and deterministic reproduction from the best checkpoint. Re-run each exact baseline prompt with greedy and fixed-seed sampling, saving logits-derived EOS probability, entropy, top-1 margin, top-k candidates and per-step token IDs. Also test manually repeated candidate spans to measure whether their continuation probability rises with each repetition (the self-reinforcement hypothesis).

Priority 2 — Add generation-path correctness tests: forbidden special-token masking; full-forward versus cached per-step logits; cached versus uncached generation; and exact active-window rollover. Do not change weights or retrain for these tests.

Priority 3 — Add a distinct capability evaluation result. Keep machine validity, EOS correctness, repetition degeneration, and human language quality as separate statuses. A green syntax/UTF-8 process status must never be presented as a green generation-capability result.

Priority 4 — Audit actual corpus target labels and EOS exposure, including per-document EOS presence, EOS target count/frequency, final-block retention, and target alignment. The existing block overlap is not by itself evidence of a bug.

Current conclusion remains provisional: the artifact strongly supports decoder-amplified repetitive attractors on greedy decoding, but the model-distribution mechanism, cache correctness at rollover, and EOS learning failure are not yet causally isolated. No production source code was changed and no retraining was run during this review.


## 11. Additional corpus and learning-curve evidence

The artifact's source manifest and training report expose a major confounder that must be carried into every interpretation:
- Selected trees: 2,627 English and 373 Chinese (87.6% / 12.4% by tree count).
- Selected messages: 10,809 English and 1,503 Chinese.
- Actual training target tokens: 2,090,010 English and 208,421 Chinese (about 10.0:1, or 90.9% English target tokens).
- Validation target tokens: 250,999 total.
- Language sampling was explicitly `none`; the model was not trained with balanced language exposure.
- This imbalance is an important explanation candidate for weak Chinese generation and cross-language contamination. It is not, by itself, proof of the exact repeated-loop mechanism. Do not attribute the 50.2% greedy repeated-3-gram ratio solely to language imbalance.

The learning curve also shows a train/validation divergence at the end:
- Training loss decreases every epoch, from 4.2769 to 2.2581.
- Validation loss improves from 3.3226 at epoch 1 to its best 2.7473 at epoch 8, then worsens slightly to 2.7532 at epoch 9.
- The epoch-9 train/validation gap is about 0.495. This is consistent with mild overfitting or diminishing generalization, but the curve alone cannot establish that overfitting caused repetition. Generation should be compared across the saved epoch-8 best checkpoint and epoch-9 final checkpoint under identical prompts and decoding.

This strengthens the need to report all repetition and quality metrics separately for English and Chinese. A single aggregate score conceals the language-exposure imbalance and may hide substantially different failure modes.

## 10. Artifact-level forensic findings (2026-12-28)

The downloaded baseline artifact was inspected directly. These are measurements from the saved artifact, not new model training:

- The 3,000 normalized documents contain zero exact duplicate documents under NFKC + case-fold + whitespace normalization. Near-duplicate and repeated-span corpus analysis remains pending; zero exact duplicates does not establish a repetition-free corpus.
- Training target exposure is highly imbalanced: English 2,090,010 tokens (about 90.9%) and Chinese 208,421 tokens (about 9.1%). The tokenizer's 200,000-byte training sample itself was balanced (100,001 English / 99,999 Chinese bytes), so the target-token imbalance is not explained by an imbalanced tokenizer sample.
- In the 12 saved generations, an exact periodic token loop lasting at least three cycles appears in 6/12 greedy outputs and 0/12 sampled outputs. The greedy cases are: sample 2 (period 5, start 0, span 80); sample 7 (period 3, start 32, span 48); sample 8 (period 11, start 0, span 80); sample 9 (period 3, start 27, span 53); sample 11 (period 5, start 48, span 18); sample 12 (period 1, start 18, span 62). Four of the six are Chinese and two are English.
- The original mean repeated n-gram ratios remain 50.2% greedy and 3.6% sampling. The periodic-loop count is a stricter additional measure, not a replacement for the original metric.
- No generated output token in these 12 samples was PAD/BOS/UNK (IDs 0/1/3). The generator still does not explicitly mask these reserved IDs; that is a defensive inference-contract gap, but the artifact does not show it caused this run.
- Only one of the 12 references had the document EOS within the 80-token horizon. EOS failure therefore remains underpowered as a general claim. The dataset construction adds one EOS per document and uses overlapping windows; a separate audit must still verify exact target counts across all documents.

## 11. Confirmed generation boundary defect

Static control-flow analysis found a reproducible infinite-loop condition in `ADGINativeTransformer.generate()`: when the KV cache reaches `max_seq_len`, the old code cleared the cache and immediately continued the outer loop. The next iteration prefills the same full sliding window, reaches the same cache length, and repeats without sampling a token or advancing the generated-token counter.

The baseline evaluation did not trigger it: each prompt was 47–48 tokens and generation was capped at 80 tokens, so prompt + output was at most 128 tokens, exactly the configured context limit.

The research branch now changes the boundary handling to rebuild the sliding window and compute the next token in the same iteration. Regression tests cover crossing the window both with and without cognitive context. This is an inference-path defect, not evidence that the training objective caused the observed loops.

## 12. Research-branch implementation and validation state

- Fixed sliding-window boundary control flow in `adgi/native_transformer.py`.
- Added regression tests for generation beyond the active context window, including cognitive-context mode.
- Marked `generate()` as inference-only with `torch.no_grad()`; added a forward-hook regression test to ensure generation does not build autograd graphs.
- Added `scripts/audit_repetition_artifact.py` and helper tests to make the artifact-level loop/language audit reproducible.
- Added a dedicated GitHub Actions workflow for this research branch.

These changes are isolated from PR #349. GitHub Actions run 52140013472 completed successfully on commit 858c44b1f36d3cfc9a4d4f7678d465e7d797bbb7: syntax compilation, artifact-audit helper tests, and the full `tests.test_native_transformer` suite all passed, including both sliding-window boundary regressions and the no-autograd generation test. This validates the code contracts on the cloud CPU runner; it does not establish that the model's repetition mechanism is solved. No retraining, merge, release, or deployment has been started.



## 13. Per-token probability and corpus repetition audit (cloud run 52141169227)

The pinned baseline artifact was re-audited on the GitHub CPU runner. The audit completed and uploaded both JSON reports before a helper-test failure stopped the remaining regression steps.

**Cache/full-forward equivalence and deterministic reproduction**
- Six selected greedy loop samples (2, 7, 8, 9, 11, 12) reproduced the saved token sequences exactly: 6/6.
- Across all traced positions, the maximum absolute logit difference between cached incremental inference and a fresh full-window forward pass was 1.1920928955078125e-05, below the 1e-4 acceptance tolerance.
- No argmax differences occurred across the trace.
- This rules out a cache/full-forward mismatch as the explanation for these six saved greedy sequences under the tested path. It does not replace dedicated position/window rollover tests over all boundaries and context modes.

**Probability distribution is not uniform across loop cases**
- Mean entropy / mean top-1 probability by selected sample:
  - sample 2 (ZH): 3.901 nats / 0.216
  - sample 7 (ZH): 3.717 / 0.196
  - sample 8 (EN): 1.069 / 0.738
  - sample 9 (ZH): 4.442 / 0.141
  - sample 11 (ZH): 3.382 / 0.297
  - sample 12 (EN): 1.975 / 0.558
- The six loop outputs do not share one simple high-confidence collapse signature. Two English cases show sharper distributions on average; several Chinese loop cases have comparatively high entropy and low top-1 probability. The mechanism may differ by sample, language, prompt, and loop period. Averages over 80 steps also conceal loop-onset dynamics, so the next experiment must align entropy, margin, selected-token probability, and EOS probability to the exact first loop position.
- EOS probability remained low on average in these six traces. This is descriptive evidence for these prompts only, not a general EOS-supervision conclusion.

**Corpus repetition**
- No near-duplicate document pair was returned at the current character-shingle Jaccard threshold of 0.80. Candidate generation is approximate, so this is not proof that no near duplicates exist.
- The paragraph-level audit found 2 repeated paragraph groups across 4 documents, plus 136 extra occurrences of repeated paragraphs within documents. This is concrete evidence of repeated passages despite zero fully duplicated documents.
- Do not infer that these passages caused the generated loops without a controlled corpus ablation.

**Workflow status**
- Artifact download, audit, per-token trace, report upload, and syntax compilation all succeeded.
- The workflow then failed in the near-duplicate helper test: the fixture appended a whole sentence to a highly repetitive base, causing the set-based character-shingle Jaccard to fall below 0.80. This is a test-fixture/metric-contract mismatch, not a failure of the actual artifact run. The fixture is being corrected to introduce a genuinely small edit. Because the helper test failed, later test suites were skipped in this run; no claim is made that the full workflow passed.

## 14. Loop-onset-aligned probability and repeated-passage inspection (2026-12-28)

The latest successful cloud workflow is run **52141499360** (head commit `f5321f81ab6127dfebe8c88f89b2919435433308`). All workflow steps passed: artifact download, corpus audit, per-token probability trace, report upload, syntax compilation, both research helper test modules, and the native Transformer/generation regression suite.

### Probability immediately before and after loop onset

The loop onset and period were taken from the exact-token periodic-run detector. For each non-zero onset, compare the 10 generated tokens immediately before onset with the first 10 tokens from onset onward. For onset at token 0, there is no pre-loop window; the first 10 generated tokens are reported only as already-looping behavior.

| Sample | Language | Loop onset | Period | Entropy pre → post (nats) | Top-1 probability pre → post | Top-1 margin pre → post |
|---|---|---:|---:|---:|---:|---:|
| 2 | Chinese | 0 | 5 | — → 3.837 | — → 0.214 | — → 0.114 |
| 7 | Chinese | 32 | 3 | 3.820 → 3.657 | 0.204 → 0.194 | 0.122 → 0.112 |
| 8 | English | 0 | 11 | — → 1.416 | — → 0.670 | — → 0.578 |
| 9 | Chinese | 27 | 3 | 4.390 → 4.707 | 0.127 → 0.096 | 0.051 → 0.046 |
| 11 | Chinese | 48 | 5 | 3.205 → 3.292 | 0.317 → 0.314 | 0.218 → 0.231 |
| 12 | English | 18 | 1 | 1.186 → 2.571 | 0.753 → 0.427 | 0.694 → 0.296 |

EOS probability in the same windows was low and did not rise at loop onset: sample 7 averaged 0.0001 → 0.0001; sample 9, 0.0021 → 0.0007; sample 11, 0.0203 → 0.0001; sample 12 was effectively zero in both windows. Samples 2 and 8 began in a loop, so no pre-onset comparison exists.

**Interpretation:** there is no common probability-collapse signature at loop onset. Sample 8 begins with a sharp English distribution; sample 12 transitions from a sharp pre-loop distribution to a substantially higher-entropy repeated-token regime. The Chinese cases are comparatively high-entropy both before and after onset, and sample 9 becomes even more diffuse during its loop. Thus, "greedy loops because top-1 confidence rises" is not a sufficient general explanation. A plausible distinction is between (i) stable sharp attractors and (ii) low-confidence cyclic token patterns where argmax repeatedly selects one token from a diffuse distribution. This remains a hypothesis: six selected cases are too few for population claims, and loop onset is detected retrospectively on the same generated sequence.

### What the repeated corpus paragraphs actually are

The paragraph audit was rerun directly against all 3,000 source documents using the committed audit's exact normalization and paragraph-splitting rules:
- 2 cross-document repeated paragraph groups, involving 4 documents in total.
- 136 within-document extra occurrences across 121 repeated-paragraph groups.
- The two cross-document groups are short assistant boilerplate: an English "you're welcome" response (80 normalized characters) and a Chinese list of generic assistant capabilities (186 characters). They are not evidence of large-scale duplicated training documents.
- The within-document repeats include repeated song-chorus passages, repeated code fragments, and repeated explanatory/procedural prose. Some are structurally legitimate (e.g. a chorus repeated as part of a song); others may reflect source-answer duplication. They are mixed content, not one obvious repeated assistant template.
- The largest within-document groups were not all independently causal evidence: repeated passages are counted only when separated by blank-line paragraph boundaries and at least 80 normalized characters. This does not measure repeated n-grams inside paragraphs or repeated passages shorter than 80 characters.

The exact duplicated cross-document paragraphs are weak evidence for a corpus-wide cause of the six short token cycles. The 136 within-document extra occurrences warrant further source/target-level tracing, but no causal link to generated loops has been established. The approximate near-duplicate document search still returned zero candidates at Jaccard 0.80; because candidate generation is bounded/approximate, this is not a proof of absence.

### Updated causal assessment

1. A cache/full-forward numerical mismatch is not supported for the six reproduced traces (latest maximum absolute logit difference: 1.049041748046875e-05; zero argmax mismatches; 6/6 exact baseline token-sequence reproductions).
2. Greedy decoding clearly amplifies periodic attractors on this checkpoint, but the probability dynamics differ across cases; no single entropy/top-1 signature explains them all.
3. The two cross-document repeated paragraphs are generic boilerplate, and within-document repeats are heterogeneous. Corpus repetition remains a candidate, not a demonstrated root cause.
4. EOS failure remains underpowered as a general claim. The six traces have low EOS probability, but only one original reference sample had a true EOS within the tested 80-token horizon.
5. The confirmed sliding-window boundary stall remains a separate inference defect already fixed and regression-tested. It did not cause the original short baseline loops because those generations did not cross the 128-token context boundary.

### Next controlled experiments

- Expand loop-onset tracing to a larger, stratified held-out set (English and Chinese separately), rather than selecting only six known loop cases.
- For each loop, compare logits after feeding one, two, and three copies of the same candidate repeated span, against matched non-repeated continuations. This tests self-reinforcement directly rather than inferring it from entropy.
- Audit actual training target sequences for repeated token spans and trace the 136 within-document extra occurrences back to tokenized training blocks, recording exposure counts.
- Build a sufficiently powered EOS evaluation set with explicit terminal/non-terminal references and known EOS-in-horizon status; inspect per-document EOS target retention and label shift before changing training.
- Only then run matched-token controlled corpus ablations. Do not introduce repetition penalties or unlikelihood training into the baseline as a substitute for causal identification.


## 15. Repeated-context probe and matched-content control (2026-12-28)

The repeated-context probe was wired into the cloud workflow and executed on the pinned epoch-8 baseline checkpoint. The first execution produced a valid diagnostic artifact for all six selected greedy-loop samples (2, 7, 8, 9, 11, 12). It reported monotonic increases in the expected next-cycle token probability in only 2/6 samples. The other four did not show a monotonic increase. In sample 12, the expected one-token loop continuation probability was about 0.970 after one copy, then fell to about 0.175 and 0.209 after two and three copies. This directly contradicts a universal "more repeated context always increases confidence in the loop token" explanation.

The first version changed context length together with copy count, so its probability differences were confounded. It is diagnostic only and cannot identify a causal repetition effect.

A second version now adds a **matched-content control**: for each loop period, choose a same-width token span from the pre-loop prefix that differs maximally from the observed loop span, then repeat that control span the same number of times. The loop and control conditions therefore have equal token counts for each copy count and score the same expected loop token. This asks whether the response is specific to the observed loop phrase rather than to any repeated phrase of the same width.

Important limitation: this is not a non-repetition control—the control phrase is also repeated. It isolates phrase identity under matched length, not repetition versus no repetition. The six cases are still selected because they already looped, so the experiment cannot estimate population prevalence or establish general causality. A later control must use a genuinely non-repeated natural continuation or matched context substitution, with token length, final position, and language held constant.

### Matched-content control results

Cloud run **52182834334** completed successfully. The probe artifact contains all six selected loop cases, and all six have exact equality of effective context token counts between loop and control conditions at each copy count. Compile, artifact-audit tests, logit-probe tests, matched-control tests, and native Transformer/generation regressions all passed.

The table gives the probability of the *same expected loop-next token* after the loop phrase versus after a different same-width phrase selected from the pre-loop prefix and repeated the same number of times. Values are rounded.

| Sample | Loop phrase copies 1 / 2 / 3 | Matched control copies 1 / 2 / 3 | Interpretation |
|---|---|---|---|
| 2 (ZH) | 0.375 / 0.390 / 0.378 | 0.159 / 0.182 / 0.187 | Loop phrase consistently favors its next token over this control. |
| 7 (ZH) | 0.069 / 0.058 / 0.093 | 0.000002 / 0.000002 / 0.000002 | Strong phrase-specific difference; control shares one token with loop span. |
| 8 (EN) | 0.134 / 0.154 / 0.190 | 0.252 / 0.224 / 0.201 | Control initially favors the target more; the gap narrows with copies. |
| 9 (ZH) | 0.047 / 0.039 / 0.044 | 0.035 / 0.037 / 0.045 | Very small difference; control slightly exceeds loop at three copies. |
| 11 (ZH) | 0.072 / 0.082 / 0.095 | 0.139 / 0.125 / 0.126 | Control favors the target at all three copy counts. |
| 12 (EN) | 0.970 / 0.175 / 0.209 | 0.579 / 0.220 / 0.150 | Extreme one-copy preference collapses after adding copies; loop/control ordering changes. |

**Interpretation:** the target-token response is content- and sample-dependent. Samples 2 and 7 show strong phrase-specific preference; sample 11 favors the matched control; sample 9 is nearly tied; samples 8 and 12 change their relative ordering as copy count changes. This rejects a single universal rule that repeated loop context monotonically reinforces the next loop token. It is consistent with several different local dynamics, but six failure-selected samples do not establish prevalence or causality.

The control is deliberately a *repeated alternative phrase*, not a non-repetition condition. It controls token count and repetition count while changing phrase identity. The selected phrase is drawn from the pre-loop prefix and chosen to differ maximally token-by-token from the loop span; it may still share some tokens (as in samples 7 and 9), and it is not a natural continuation at that location. Thus it is a matched-content diagnostic, not a perfect counterfactual. A stronger follow-up should include a genuinely non-repeated natural continuation and/or controlled context substitution, matched for token length, final position, language, and target token.

Run **52182127080** initially exposed a test-only import defect (`SimpleNamespace` was imported from the wrong module); this was corrected. Run **52182712906** then passed the corrected helper test and native generation regression. The final matched-control run **52182834334** passed every step and its artifact was inspected to verify all six equal-length controls.

No training objective, checkpoint, or baseline PR #349 was changed by this diagnostic work.

## 16. Equal-length non-repeated donor-context control (cloud run 52183073816)

The probe was extended with a second control condition: insert a single non-repeated segment from another held-out prompt in the same language bucket, then append the same final loop span before scoring the expected next-cycle token. For copy counts 2 and 3, the inserted donor segment has exactly the number of tokens needed to match the repeated-loop condition's effective context length. All six samples had equal effective context lengths for both the repeated-alternative control and the donor condition. The one-copy donor condition inserts zero tokens and is therefore identical to the loop condition; it is not an independent comparison.

The corrected workflow run **52183073816** passed end to end:
- repeated-context probe executed and uploaded its JSON report;
- artifact-audit, logit-probe, and repeated-context helper tests passed;
- native Transformer and generation regression tests passed.

### Donor-control target probabilities

Each entry is the probability assigned to the same expected next-loop token. The table compares the repeated loop phrase against a same-language, non-repeated donor segment inserted before the same final loop span. Values are rounded.

| Sample | Loop copies 2 / 3 | Donor context 2 / 3 | Observation |
|---|---|---|---|
| 2 (ZH) | 0.390 / 0.378 | 0.321 / 0.310 | Loop context modestly higher. |
| 7 (ZH) | 0.058 / 0.093 | 0.017 / 0.041 | Loop context higher, but donor is not negligible. |
| 8 (EN) | 0.154 / 0.190 | 0.041 / 0.115 | Loop context higher in this comparison; the repeated-alternative control had favored the target at one copy. |
| 9 (ZH) | 0.039 / 0.044 | 0.038 / 0.035 | Near tie; ordering changes with copy count. |
| 11 (ZH) | 0.082 / 0.095 | 0.100 / 0.106 | Donor context modestly higher. |
| 12 (EN) | 0.175 / 0.209 | 0.016 / 0.009 | Large loop-context preference after additional copies, despite the one-copy probability collapsing from 0.970 to 0.175. |

**Interpretation:** five of six samples assign a higher probability to the expected loop token under repeated-loop context than under donor context for at least one of the two added-copy conditions; sample 11 instead favors the donor at both counts, and sample 9 remains close. This is not evidence of a universal self-reinforcement law. The magnitude and direction remain strongly sample-dependent. Sample 12 is especially informative: the first loop span alone produces an extreme 0.970 probability, but adding more copies drops it sharply; the model does not simply become more confident as repetitions accumulate.

### Limitations and next step

The donor segment is language-matched and non-repeated within the constructed context, but it is borrowed from a different held-out prompt. It is not a semantically or syntactically valid continuation of the target prefix. The experiment also conditions on six outputs already known to contain greedy loops. Therefore it isolates some token-length and final-suffix effects but does not prove that repetition causes loops in ordinary generation.

Next, construct matched counterfactual contexts from naturally occurring continuation spans with controls for language, prompt length, loop-period width, final suffix, and target token. Expand to a larger held-out set selected before inspecting whether a loop occurs. Keep the checkpoint fixed. Do not change training or decoding policy based on this six-case probe.

## 17. Correction to the reference-context control protocol

A post-run code review found that the v3 reference condition inserted a reference segment and then appended the loop span. Although its total context length matched, it retained the loop suffix and therefore was not a clean replacement of loop history by natural reference history. The v3 reference-probability values in Section 16 are **superseded and must not be interpreted as the corrected control**.

The v4 probe now constructs the reference condition as `prefix + reference_tokens[start:start + copies * period]`, with no loop tokens appended. It scores the same expected loop-next token as the loop condition. Thus the two contexts share the exact generated prefix, have equal effective token counts, and differ in the history segment being tested. This is a controlled context substitution, not a claim that the loop token is the correct continuation after the reference segment. The probe remains selected on six known loop failures and is exploratory.

The next cloud run must verify:
- every reference segment is exactly `copies * period` tokens;
- reference and loop contexts have identical effective lengths;
- no loop-span token is appended after the reference segment;
- missing/truncated reference segments are explicitly reported rather than silently treated as valid controls.

The corrected v4 cloud run **52183982326** completed successfully (head commit `6eff153d912ddef4e2977779a4a54fd249d811da`; artifact ID `18003974934`). The artifact reports schema `adgi-repeated-context-probe-v4`, six detected loop cases, and exact effective-context-length equality for all six samples across the repeated-alternative, aligned-reference, and donor conditions. The helper tests and native Transformer/generation regression tests all passed in the same workflow.

The artifact was inspected directly. For every sample and copy count (1/2/3), the aligned reference segment contains exactly `copies × loop_period_tokens` tokens; its scored context length exactly equals the loop context length; and the reference context is built as `prefix + reference_segment` with no loop suffix appended. This confirms that the **v4 computation is correct**. However, the JSON artifact's human-readable `interpretation_limit` string was stale and incorrectly claimed that the loop span was appended. That metadata defect has now been corrected in the research branch (commit `0c6ff288862e93d1c68d8a2eddbe6b8fb84b5193`); a follow-up workflow will verify the corrected artifact metadata and tests.

### Corrected v4 reference-context observations

The table reports the probability assigned to the same expected loop-next token under the repeated-loop context and under the equal-length aligned reference-history substitution. These are **not** probabilities of the reference's own next token.

| Sample | Loop copies 1 / 2 / 3 | Aligned reference-history copies 1 / 2 / 3 | Observation |
|---|---|---|---|
| 2 (ZH) | 0.375 / 0.390 / 0.378 | 0.000128 / 0.004553 / 0.002096 | Loop target strongly preferred under loop history. |
| 7 (ZH) | 0.069 / 0.058 / 0.093 | 0.000001 / 0.005624 / 0.000001 | Loop target strongly preferred under loop history; reference condition varies. |
| 8 (EN) | 0.134 / 0.154 / 0.190 | approximately 0 / 0.000001 / 0.001064 | Loop target strongly preferred under loop history. |
| 9 (ZH) | 0.047 / 0.039 / 0.044 | 0.000001 / 0.004339 / 0.006165 | Loop target preferred; gap narrows at three copies. |
| 11 (ZH) | 0.072 / 0.082 / 0.095 | 0.000597 / 0.002843 / 0.000075 | Loop target preferred under loop history. |
| 12 (EN) | 0.970 / 0.175 / 0.209 | 0.000002 / 0.013425 / 0.000084 | Extreme one-copy preference collapses after additional loop copies, but remains above reference-history condition. |

**Interpretation:** in these six already-selected failure cases, the same loop-next token receives substantially higher probability under the repeated-loop history than under the aligned held-out reference-history substitution at all tested copy counts. This is stronger evidence for a context-specific loop attractor than the earlier donor-only comparison. It still does **not** establish population-level causality: the six samples were selected after loops were observed, and the substitution changes the context content while keeping length, prefix, and target fixed. It also does not imply monotonic self-reinforcement: sample 12's probability falls from 0.970 after one copy to 0.175 after two copies.

The next experiment must avoid selecting only known loops. Score a pre-registered, stratified held-out prompt set and include both loop and non-loop cases; for each case, compare naturally aligned reference history with generated history under the same prefix/target/length protocol. This will test whether the strong six-case separation generalizes. Do not alter the training objective or checkpoint based on this small selected sample.


## 18. Expanded 100-prompt held-out generation and UTF-8 failure localization

The expanded diagnostic workflow completed successfully on 2026-12-28 (run `52192955230`, head `5af8180a2d12a2607c52ae0c5f7381d68551e66d`, artifact `18008808719`). It reused the pinned from-scratch 12-layer baseline checkpoint; no weights or training settings changed. The workflow generated 100 held-out prompts (27 Chinese, 73 English), ran the expanded repeated-context probe, artifact audit, logit trace, corrected v4 probe, and all listed helper/native-generation regression tests. All steps completed successfully.

### Expanded generation results

| Metric | Greedy | Sampling |
|---|---:|---:|
| Mean repeated n-gram ratio | 34.27% | 1.42% |
| UTF-8-valid outputs | 95/100 | 94/100 |
| Invalid UTF-8 outputs | 5/100 | 6/100 |
| EOS termination | 3/100 | 7/100 |
| Max-token truncation | 97/100 | 93/100 |
| Invalid reserved special-token outputs | 0 | 0 |

The expanded repeated-context probe detected loop spans in 33/100 prompts. These are observational results on this fixed checkpoint and split; they do not establish that sampling produces coherent dialogue. The sampling reduction in repeated n-grams is a decoding-level metric, not a human-readability pass. The artifact still marks human readability review as required.

### UTF-8 failure localization

The checkpoint's saved tokenizer metadata was used to reconstruct the byte-BPE token pieces from its 764 merge pairs and inspect all 11 invalid outputs at raw-byte level. Ten failures are terminal incomplete UTF-8 sequences: 5 greedy and 5 sampled. These are consistent with the fixed 80-token generation cap cutting through a character; they should be classified as boundary truncations, not automatically as evidence that the model emitted an invalid byte sequence in the middle of a completed string.

One additional sampled output contains an invalid continuation byte inside the generated byte stream (error at byte offset 205 of 210), so the issue is not exclusively a final-character truncation. The completed regression artifact confirms 5/100 greedy terminal truncations, 5/100 sampled terminal truncations, 0/100 greedy interior-malformed outputs, and 1/100 sampled interior-malformed output. No invalid reserved special-token IDs were found in these 11 outputs.

**Interpretation:** the current report's single UTF-8-validity metric conflates two different failure modes: (1) a valid prefix cut mid-codepoint by max-token termination, and (2) malformed UTF-8 inside the generated sequence. Evaluation must report these separately. Do not silently decode with replacement characters and count the output as valid. Also do not change the tokenizer or training objective based on these 11 cases alone.

### Next required experiment

Add a byte-level UTF-8 diagnostic to generation evaluation that records, for each output, strict decode status, error category and byte offset, whether the error is a terminal incomplete codepoint, and whether EOS or max-token termination occurred. Add tests for valid UTF-8, terminal incomplete 2/3/4-byte sequences, and interior invalid continuation bytes. Keep the raw token IDs and bytes auditable. Re-run the same pinned checkpoint and 100 prompts, then separately assess whether a UTF-8-safe presentation boundary can be applied without altering the underlying generated token sequence. The model's actual byte sequence must remain available for research; presentation cleanup must not conceal model errors.


### Expanded v4 context-probe aggregate

The 100-prompt artifact contains 33 detected loop cases. All 33 have valid equal-length matched-control and donor conditions. The aligned-reference condition is complete for 32/33 loop cases; one sample (index 55) lacks one reference condition because the held-out continuation does not provide the required token span. That missing condition is explicitly absent rather than treated as a valid control.

Across the 98 available loop-versus-aligned-reference condition pairs (copy counts 1/2/3 where available), the expected loop-next token has higher probability under loop history in 96/98 comparisons. Mean probability is 0.251 under loop history versus 0.0153 under aligned reference history; median per-condition probability difference is 0.131. At the per-sample level, all three available copy-count comparisons favor loop history in 30/33 cases, and at least one comparison favors loop history in all 33 cases.

This substantially expands the earlier six-case observation, but the probe still conditions on the 33 outputs where a loop was detected. It is therefore evidence that loop-history context strongly predicts the repeated next token among observed loop failures, not an unbiased causal estimate of how often repetition causes generation failure. The single incomplete reference condition must remain excluded from paired aggregates.


### UTF-8 diagnostic regression completion

The byte-level diagnostic implementation and regression suite completed successfully in cloud workflow run `52193973823` (commit `bd48f16e7be1a056f86e3a05d3975b33f433c686`). All 17 workflow steps passed, including compilation, artifact-audit tests, logit-probe tests, repeated-context tests, the new UTF-8 diagnostics tests, and native Transformer/generation regression tests. Artifact `18008324751` contains the refreshed 100-prompt generation JSONL and all forensic outputs.

The generated JSONL's summary counters agree with the per-sample records: greedy 5 terminal-incomplete / 0 interior-malformed; sampling 5 terminal-incomplete / 1 interior-malformed. Thus the 11 invalid outputs are fully classified, and no invalid reserved special-token IDs were found. This is a diagnostic result, not yet a generation-quality fix.


## 19. Exact baseline training-entry audit (2026-12-28)

The baseline Actions job logs for run `52123905021` were inspected directly. This resolves the ambiguity between class defaults and the actual run: the executed command was:

```bash
python -m adgi.native_pretrain \
  --data build/oasst1-causal \
  --output build/oasst1-causal/native-12l-causal.pt \
  --layers 12 --d-model 128 --heads 4 --kv-heads 2 --d-ff 352 \
  --max-seq-len 128 --batch-size 8 --epochs 9 \
  --tokenizer-vocab-size 1024 --tokenizer-sample-bytes 200000 \
  --validation-fraction 0.1 --language-sampling none \
  --seed 17 --learning-rate 3e-4 --device cpu
```

The checkpoint's own training report independently records the same model configuration and 2,346,880 parameters. Thus the run did not use the CLI defaults for vocabulary size (default 512) or sequence length (default 768); it explicitly overrode them to 1,024 and 128.

### Data exposure confirmed by the run report

- 3,000 conversation-tree documents; 2,700 train and 300 validation.
- 4,852,317 UTF-8 bytes in training text and 530,340 in validation text.
- Training source-text byte counts: Chinese 389,385; English 3,400,635; other 1,062,297.
- Actual training target tokens: English 2,090,010 and Chinese 208,421 (about 10.03:1); language sampling was explicitly `none`.
- 19,453 training blocks and 2,122 validation blocks at sequence length 128.
- The BPE tokenizer sample was 200,000 bytes and deliberately stratified to 99,999 Chinese bytes and 100,001 English bytes. This means the tokenizer-training sample was nearly balanced, while the model's actual target-token exposure remained highly English-skewed. Tokenizer sample balance must not be confused with model training balance.
- Training completed 9 epochs and 21,888 optimizer steps; best validation loss 2.7473 at epoch 8. The pilot took approximately 62 minutes on the CPU GitHub runner, so materially increasing model size, sequence length, corpus size, or epochs has a direct compute cost.

### Findings and decisions

1. The earlier concern about a 2-layer model does not apply to this baseline: it was 12 layers. The demonstrated capacity limitation is instead the very narrow 128-dimensional, 2.35M-parameter configuration, combined with a 128-token context and small corpus.
2. The data is not simply “English vs Chinese”. The manifest places about 1.06 MB in an `other` bucket (punctuation, whitespace, symbols, digits, and non-ASCII/non-CJK characters under the current character classifier). A future corpus audit must inspect this bucket rather than treating it as noise or silently assigning it to English.
3. No language balancing was applied during model training. The tokenizer sample's balanced quotas did not correct the 10:1 target-token exposure. If bilingual ability is an explicit acceptance goal, the next experiment must compare corpus-native exposure with a clearly defined balanced exposure, while recording unique-block replay and per-language validation metrics. Do not silently oversample and then claim the result represents the source distribution.
4. A 1,024 vocabulary trained on 200 KB is not proven to be the optimal size. Increasing it to 4,096 or 8,192 without a tokenization-efficiency and held-out-loss comparison would be guesswork. The next audit should measure bytes-per-token and sequence-length distributions at several candidate vocabularies using the same train-only corpus and fixed tokenizer sample protocol.
5. The current text dataset encodes each document as BOS + document text + EOS, then makes overlapping token blocks with a one-token overlap. This preserves document-level causal next-token supervision in the inspected implementation, but it does not add an explicit role-aware dialogue objective. The actual OASST1 preparation selects a longest valid root-to-leaf path per tree and concatenates retained message text into one document. A separate audit is still required to verify role/turn boundaries and whether the model can infer user-to-assistant turn transitions from the serialized text; do not assume the user question is always retained in every 128-token training window.
6. The run report records one EOS per encoded document by construction, but it does not yet expose EOS target counts by position, proportion of blocks containing EOS, or role-conditioned end-of-turn statistics. Those statistics are required before changing EOS training.
7. The 300-tree pilot corpus preparation test shown in the same job is a contract fixture (`max_trees=3`), not the actual 3,000-tree training selection. Do not mix fixture manifest counts with the full pilot run manifest.

### Next controlled work

Before starting a new full training run:
- Add an audit-only report over the exact 3,000-tree prepared documents: role-marker retention, user/assistant turn adjacency, message and tree lengths, windows with/without a user turn, EOS target count/position, and blocks that end at a truncation boundary.
- Measure tokenizer efficiency for candidate vocabularies on the same train-only data, reporting train and validation bytes/token, token counts, merge-frequency tail, and resulting block counts. Do not use validation text to train merges.
- Expand the corpus before increasing model capacity where feasible; retain the 12-layer baseline family and use a modest, measured width increase as a separate capacity experiment. Do not jump straight to 48 layers.
- Run one-factor-at-a-time comparisons for language exposure and tokenizer vocabulary, with checkpoint hashes, data fingerprints, and generation evaluation held fixed.
- Keep the current baseline checkpoint immutable. No retraining, configuration patch, or capability pass is claimed by this audit.
