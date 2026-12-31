# OASST1 prior-turn pair-aware history audit

Date: 2026-12-31

## Reproducibility

- Repository: `hkm665/ADGI-1.0`
- Branch: `research/oasst1-pair-aware-history-20261231`
- Final code-audited commit: `bd8dc2adf142f27d74db4061ca624ae7add94529`
- GitHub Actions run: [52917243505](https://github.com/hkm665/ADGI-1.0/actions/runs/52917243505) — success
- Artifact: `18310073453`
- Context lengths: 128, 256, 512, 1024
- Source documents: 3,000; train: 2,700; validation: 300
- Assistant target tokens: 1,920,141 across 5,074 assistant turns
- Train document IDs SHA-256: `d23f0c6f13e93283b774dea432f62c7c1e5c71b5738bde2602d6ad3ab78ae056`
- Validation document IDs SHA-256: `b8283a05512055b9d0ceb24bf969960201f62901d8bf8b0e1ba8cdedc764868c`
- The workflow regenerated the pinned corpus and verified all four split fingerprints against the prior exact-split audit.

## Question-conditioning baseline

Fixed-stride windows expose the current question unevenly, especially at short context lengths. Replaying the current question before each answer chunk raises target-weighted question-token retention:

| Context | Fixed-stride mean question visibility | Question replay retention |
|---:|---:|---:|
| 128 | 14.46% | 96.17% |
| 256 | 31.47% | 98.64% |
| 512 | 56.95% | 99.52% |
| 1024 | 82.22% | 99.90% |

This is a conditioning-coverage estimate, not a measured dialogue-quality improvement. Replaying prompts also increases input-token cost substantially; at context 1024 it costs 4.575 input tokens per supervised answer-body target.

## Prior-turn history comparison

The prior-turn suffix baseline allocates a fixed history budget to the end of the serialized preceding dialogue. The pair-aware alternatives allocate the same cap to the immediately preceding user and assistant bodies, while reserving their role headers, inter-message delimiter, and the prior assistant EOS as indivisible structural overhead. EOS is a zero-width special token in the byte-span map; the audit now explicitly includes prior EOS positions in history counts and checks that the tokenized EOS count matches authoritative assistant-turn metadata. If the structural overhead cannot fit, the pair is omitted rather than emitting role-less body fragments.

Three allocations were audited: balanced, user-priority, and assistant-priority. All preserve the current question first and retain the latest same-answer history only after the prior-pair allocation. Each new answer-body target remains supervised once. The following compares balanced allocation with suffix-only history at matched caps. The chosen cap is 128 for contexts 128/256 and 256 for contexts 512/1024.

| Context | History cap | Strategy | Complete prior Q/A pair, eligible targets | Complete prior user question, eligible targets | Both sides present, eligible targets | User-body retention, all targets | Assistant-body retention, all targets | Input tokens / supervised target |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | 128 | Suffix-only | 5.08% | 5.08% | 8.70% | 2.89% | 10.81% | 3.365 |
| 128 | 128 | Pair-aware balanced | 5.08% | 30.57% | 87.16% | 24.31% | 7.41% | 3.363 |
| 256 | 128 | Suffix-only | 14.21% | 14.21% | 20.69% | 7.75% | 19.77% | 3.392 |
| 256 | 128 | Pair-aware balanced | 14.21% | 69.15% | 97.47% | 37.49% | 15.90% | 3.374 |
| 512 | 256 | Suffix-only | 30.78% | 30.78% | 36.85% | 14.55% | 28.67% | 2.396 |
| 512 | 256 | Pair-aware balanced | 30.78% | 89.30% | 99.28% | 41.62% | 25.56% | 2.379 |
| 1024 | 256 | Suffix-only | 31.03% | 31.03% | 37.06% | 14.66% | 28.84% | 1.710 |
| 1024 | 256 | Pair-aware balanced | 31.03% | 90.16% | 99.66% | 41.95% | 25.71% | 1.696 |

“Eligible targets” means answer targets whose turn has a preceding user/assistant pair. Such targets account for 43.79% of all answer-body targets in this fixed split. “Both sides present” means at least one body token from each side is retained; it does not mean the prior turn is semantically sufficient. “Complete prior Q/A pair” requires both prior message bodies to be fully retained. The prior assistant EOS is counted as structural overhead, not as part of its body-completeness denominator.

## Allocation trade-offs

At context 1024 with history cap 256:

| Allocation | Complete prior user question, eligible targets | Complete prior assistant answer, eligible targets | Complete prior Q/A pair, eligible targets |
|---|---:|---:|---:|
| User-priority | 93.72% | 31.50% | 31.03% |
| Balanced | 90.16% | 31.81% | 31.03% |
| Assistant-priority | 81.73% | 32.31% | 31.03% |

The user-priority allocation increases full-question retention. Assistant-priority modestly increases full-answer retention. None materially increases complete prior Q/A pair coverage; that fraction remains limited by long prior assistant answers and the fixed history budget.

## Findings and decision

1. **Pair-aware selection materially improves preservation of the preceding user question.** At context 1024/cap 256, full previous-question retention among eligible targets rises from 31.03% to 90.16% under balanced allocation, while retaining at least one token from each prior-turn body for 99.66% of eligible targets.
2. **It does not improve complete-pair coverage.** After correcting EOS accounting, complete prior Q/A pair coverage is 31.03% among eligible targets for both balanced pair-aware selection and suffix-only history at context 1024/cap 256. Do not claim that this window policy solves multi-turn memory or follow-up understanding.
3. **The estimated token overhead is slightly lower, not higher.** Pair-aware balanced selection costs 1.696 input tokens per supervised answer-body target versus 1.710 for suffix-only at context 1024/cap 256. It selects the immediately preceding pair rather than spending the same budget on an arbitrary tail of older dialogue.
4. **Balanced is the current compromise for a later controlled test.** User-priority is a viable alternative if full previous-question retention is the primary objective. No strategy is promoted into the training pipeline based on this audit alone.

## Limitations and next gate

- This is a deterministic token-window geometry audit. It does not train a model, measure loss, evaluate generated responses, or establish causal improvement in dialogue ability.
- Token retention is not semantic relevance. A single retained assistant token counts as “assistant side present.”
- The report is restricted to the pinned 3,000-tree research sample and its fixed split.
- The corpus manifest remains `INTERNAL_RESEARCH_PILOT_ONLY`; production training eligibility remains `NOT_APPROVED`. This work does not authorize formal pretraining.

Next technical gate: build a small, separately versioned dataset-window prototype for balanced and user-priority policies, verify exact serialization and target masks, and prepare a held-out multi-turn follow-up evaluation set. Do not start a new training run until the data-use gate and explicit training authorization are satisfied.
