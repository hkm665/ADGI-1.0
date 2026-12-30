# Turn-Anchored Question Visibility Audit (2026-12-30)

## Purpose

Quantify whether the current `TurnAnchoredDialogueDataset` windowing policy preserves the full current user question at assistant-target positions. This is a data-conditioning audit, not a model-quality evaluation.

## Reproducibility

- Repository: `hkm665/ADGI-1.0`
- Branch: `research/dialogue-turn-eos-20261229`
- Cloud workflow run: `52722302232` (main comparison)
- Configured-budget follow-up: run `52723170414`, artifact `18229009677`, question budget 160 with 16 answer-history tokens; run `52724071174`, artifact `18228794984`, validates the actual 160/32 training configuration.
- Audited code HEAD: `74d0b99affc7350d7c5af90f12f376a969932dc2`
- Artifact: `18227779362` (`adgi-oasst1-turn-anchored-question-visibility-74d0b99affc7350d7c5af90f12f376a969932dc2`)
- Source training artifact: run `52418373500`, pinned OASST1 revision and BPE tokenizer checkpoint.
- Exact training split: 2,700 documents; 300 validation documents excluded. Train document ID fingerprint: `d23f0c6f13e93283b774dea432f62c7c1e5c71b5738bde2602d6ad3ab78ae056`.
- Audited 5,074 assistant turns and 1,927,824 assistant response target tokens, including one EOS target per turn.
- `answer_history_tokens=16` for every configuration.
- The audit uses the exact turn-anchored dataset builder and a heap-based BPE encoder verified against the reference encoder. Cloud regression tests passed.

## Overall results

| Max sequence length | Question context budget | Complete question visible | Matching User marker visible | Mean question content visible | Windows |
|---:|---:|---:|---:|---:|---:|
| 512 | 64 | 68.85% | 68.08% | 87.62% | 7,333 |
| 512 | 128 | 90.28% | 90.09% | 96.15% | 7,714 |
| 512 | 160 | 93.48% | 93.33% | 97.22% | 7,980* |
| 512 | 256 | 96.69% | 96.62% | 98.54% | 8,722 |
| 512 | 384 | 97.97% | 97.97% | 99.15% | 11,517 |
| 1024 | 128 | 90.28% | 90.09% | 96.15% | 5,496 |
| 1024 | 256 | 96.69% | 96.62% | 98.54% | 5,606 |
| 1024 | 512 | 98.62% | 98.56% | 99.43% | 5,948 |
| 1024 | 768 | 99.12% | 99.12% | 99.69% | 6,679 |

* The 512/160 result above uses the actual training configuration of 32 answer-history tokens. A separate 16-token-history comparison produced the same visibility rates and 7,898 windows. The 32-token-history audit produced 7,980 windows. The 512/256 and 1024/256 configurations have the same question-visibility rates. Increasing maximum sequence length without increasing the question-context budget does not improve current-question visibility under this suffix policy. It changes answer chunk capacity and window count, not the question suffix itself.

## Exact assistant-target and EOS audit

The real-corpus CLI audit in workflow run `52724461220` (artifact `18230121158`) independently exercised the target-label audit on the same 2,700-document training split, using a 512-token maximum, 256-token question budget and 32-token answer-history budget.

- Assistant turns: 5,074.
- Assistant target tokens including EOS: 1,927,824.
- Assistant response tokens excluding EOS: 1,922,750.
- EOS targets: 5,074; EOS target fraction: 0.2632%.
- Training blocks: 8,882.
- Target sequence exact match: `true`.
- Dataset target-count match: `true`.
- Train document ID fingerprint matches the original split: `d23f0c6f13e93283b774dea432f62c7c1e5c71b5738bde2602d6ad3ab78ae056`.

This CLI run used question budget 256 to validate the full target audit path. The separate visibility run `52724071174` measured the actual 160/32 window configuration. The target sequence and EOS counts are invariant to the question budget; block count and context repetition are not.

## Long-question failure mode

There are 117 turns whose current user question is at least 256 tokenizer tokens, representing 65,173 answer target tokens. For this subset:

| Max sequence length | Question context budget | Mean question content visible | Full question visible | User marker visible |
|---:|---:|---:|---:|---:|
| 512 | 128 | 28.38% | 0.00% | 0.00% |
| 512 | 160 | 35.51% | 0.00% | 0.00% |
| 512 | 256 | 56.92% | 2.04% | 0.00% |
| 512 | 384 | 74.73% | 39.91% | 39.91% |
| 1024 | 512 | 83.26% | 59.09% | 57.36% |
| 1024 | 768 | 90.88% | 74.08% | 74.08% |

The current implementation takes the last `question_context_tokens` from the entire conversation prefix. It does not reserve a separate region for the beginning of the current user message. Consequently, long questions lose their opening portion and often lose the `User:` marker entirely. This is a confirmed limitation of the present suffix-truncation policy, not merely a theoretical concern.

## Comparison with ordinary sliding windows

The separate causal-window audit measured only 55.75% matching-user-marker visibility and 56.98% mean user-content visibility at a 512-token sliding window. The turn-anchored policy with a 256-token question budget raises these to 96.62% and 98.54%, respectively, on the same training split.

This is strong evidence that turn-anchored chunking improves availability of the current question for most answer targets. It does not prove that the model understands the question or generates a correct answer.

## Engineering interpretation

1. The question-context budget, not just `max_seq_len`, is the primary control for preserving the current question.
2. A 256-token question budget covers the full question for about 96.7% of answer targets in this corpus, but systematically truncates the opening of the 256+-token question tail.
3. Increasing the budget from 256 to 384 on a 512-token window improves full-question visibility by only about 1.28 percentage points overall, while increasing windows from 8,722 to 11,517. This is a material training-efficiency trade-off; window count is not itself a FLOPs measurement.
4. A better long-question policy should preserve the user-role marker and avoid silently discarding the opening of the current question. Candidate approaches include a separately reserved current-question segment, explicit start-plus-end retention with a visible truncation marker, or a hierarchical representation. Each requires a fresh audit and semantic evaluation.
5. Do not claim that 1024 tokens alone solves the issue. At a 256-token question budget, the 512- and 1024-token configurations have identical question visibility.

## Scope limits

- This is a token-window availability audit, not a semantic relevance or answer-correctness metric.
- It does not measure training throughput, GPU/CPU memory, validation loss, free-generation quality, or repetition.
- It does not approve OASST1 for production training. Existing source/contributor terms review and training-eligibility restrictions remain in force.
- It does not justify using assistant-only targets as the sole from-scratch base-language pretraining objective.
