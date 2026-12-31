# OASST1 prior-turn pair-aware history audit

Date: 2026-12-31

## Reproducibility

- Repository: `hkm665/ADGI-1.0`
- Branch: `research/oasst1-pair-aware-history-20261231`
- Audited commit: `2a0466b51b95448eb0733285189fadef8b608c31`
- GitHub Actions run: [52916354575](https://github.com/hkm665/ADGI-1.0/actions/runs/52916354575) — success
- Artifact: `18309458779`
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

This is a conditioning-coverage estimate, not a measured dialogue-quality improvement. Replaying prompts also increases input-token cost substantially; at context 1024 it costs 4.575 input tokens per supervised answer target.

## Prior-turn history comparison

The prior-turn suffix baseline allocates a fixed history budget to the end of the serialized preceding dialogue. The pair-aware alternatives allocate the same cap to the immediately preceding user and assistant bodies, while reserving their role headers and message delimiter as indivisible structural overhead. If the structural overhead cannot fit, the pair is omitted rather than emitting role-less body fragments.

Three allocations were audited: balanced, user-priority, and assistant-priority. All preserve the current question first and retain the latest same-answer history only after the prior-pair allocation. Each new answer target remains supervised once.

The table below compares the balanced allocation with suffix-only history at matched history caps. The chosen cap is 128 for contexts 128/256 and 256 for contexts 512/1024.

| Context | History cap | Strategy | Complete prior Q/A pair, eligible targets | Complete prior user question, eligible targets | Both sides present, eligible targets | User-body retention, all targets | Assistant-body retention, all targets | Input tokens / supervised target |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | 128 | Suffix-only | 5.08% | 5.08% | 8.70% | 2.89% | 10.72% | 3.365 |
| 128 | 128 | Pair-aware balanced | 5.12% | 31.39% | 87.57% | 24.60% | 7.53% | 3.362 |
| 256 | 128 | Suffix-only | 14.21% | 14.21% | 20.69% | 7.75% | 19.72% | 3.392 |
| 256 | 128 | Pair-aware balanced | 14.38% | 69.30% | 97.49% | 37.51% | 16.01% | 3.372 |
| 512 | 256 | Suffix-only | 30.78% | 30.78% | 36.86% | 14.55% | 28.65% | 2.396 |
| 512 | 256 | Pair-aware balanced | 31.00% | 89.30% | 99.29% | 41.62% | 25.62% | 2.378 |
| 1024 | 256 | Suffix-only | 31.03% | 31.03% | 37.09% | 14.66% | 28.81% | 1.709 |
| 1024 | 256 | Pair-aware balanced | 31.25% | 90.16% | 99.68% | 41.95% | 25.77% | 1.695 |

“Eligible targets” means answer targets whose turn has a preceding user/assistant pair. Such targets account for 43.79% of all answer targets in this fixed split. “Both sides present” means at least one token from each side is retained; it does not mean the prior turn is semantically sufficient. “Complete prior Q/A pair” requires both prior message bodies to be fully retained.

## Allocation trade-offs

At context 1024 with history cap 256:

| Allocation | Complete prior user question, eligible targets | Complete prior assistant answer, eligible targets | Complete prior Q/A pair, eligible targets |
|---|---:|---:|---:|
| User-priority | 93.72% | 31.72% | 31.25% |
| Balanced | 90.16% | 32.03% | 31.25% |
| Assistant-priority | 81.82% | 32.46% | 31.25% |

The user-priority allocation modestly increases full-question retention. Assistant-priority modestly increases full-answer retention. None materially increases the fraction of complete prior Q/A pairs; that fraction is constrained by long prior assistant answers and the fixed history budget.

## Findings and decision

1. **Pair-aware selection materially improves preservation of the preceding user question.** At context 1024/cap 256, full previous-question retention among eligible targets rises from 31.03% to 90.16% under balanced allocation, while almost always retaining at least one token from the preceding assistant side.
2. **It does not solve complete-pair preservation.** Complete prior Q/A pair coverage rises only from 31.03% to 31.25% among eligible targets at context 1024/cap 256. Do not claim that this window policy solves multi-turn memory or follow-up understanding.
3. **The token overhead is not higher in these estimates.** Pair-aware balanced selection is slightly cheaper than suffix-only at matched caps because it selects the immediately preceding pair rather than spending the same budget on an arbitrary tail of older dialogue.
4. **Balanced is the current compromise for a later controlled test.** User-priority is a viable alternative if full previous-question retention is the primary objective. No strategy is promoted into the training pipeline based on this audit alone.

## Limitations and next gate

- This is a deterministic token-window geometry audit. It does not train a model, measure loss, evaluate generated responses, or establish causal improvement in dialogue ability.
- Token retention is not semantic relevance. A single retained assistant token counts as “assistant side present.”
- The report is restricted to the pinned 3,000-tree research sample and its fixed split.
- The corpus manifest remains `INTERNAL_RESEARCH_PILOT_ONLY`; production training eligibility remains `NOT_APPROVED`. This work does not authorize formal pretraining.

Next technical gate: build a small, separately versioned dataset-window prototype for the balanced and user-priority policies, verify exact serialization and target masks, and prepare a held-out multi-turn follow-up evaluation set. Do not start a new training run until the data-use gate and explicit training authorization are satisfied.
