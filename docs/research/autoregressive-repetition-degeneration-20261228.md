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
