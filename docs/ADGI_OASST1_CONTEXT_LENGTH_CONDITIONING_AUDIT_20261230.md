# OASST1 Context-Length Conditioning Audit (2026-12-30)

## Purpose

Measure how often an assistant answer target can causally attend to its preceding user prompt under different fixed token-window lengths. This is a data/windowing audit, not a model-quality evaluation.

## Reproducibility

- Repository: `hkm665/ADGI-1.0`
- Branch: `research/dialogue-turn-eos-20261229`
- Successful workflow runs: `52719889270` (commit `4c8e0ac96b16779d7e2ce789c7c5354530e36ef8`) and `52719879945` (commit `194c0347b8105f8863846727caafd72c8c841fac`).
- Artifact from run `52719879945`: `18228555201`; four JSON reports for sequence lengths 128, 256, 512 and 1024.
- Source split: 3,000 documents; 2,700 training documents audited; 300 validation documents excluded. Train and validation document fingerprints were checked against the training report.
- Across each window length: 1,927,823 assistant answer target tokens; 5,074 assistant turns; 5,074 turn-level EOS targets. EOS count is stable across lengths.
- The audit reports token-level availability of the most recent preceding User marker and its content. It does not prove semantic relevance or answer correctness.

## Results

| Max sequence length | Windows | Matching user marker visible at target positions | Mean user-content visibility | Targets with any user content visible | Targets with full user content visible |
|---:|---:|---:|---:|---:|---:|
| 128 | 19,007 | 12.79% | 14.62% | 17.48% | 12.80% |
| 256 | 10,131 | 29.72% | 31.58% | 34.17% | 29.62% |
| 512 | 5,790 | 55.75% | 56.98% | 58.79% | 55.61% |
| 1024 | 3,686 | 81.53% | 82.15% | 83.06% | 81.38% |

## Interpretation

1. A 512-token window leaves the matching user marker unavailable for about 44.25% of assistant target positions. This is a substantial conditioning limitation for dialogue learning.
2. Increasing the window to 1024 raises marker visibility to 81.53%, but about 18.47% of answer targets still lack the matching user marker. Longer answers and long prompts remain problematic.
3. The 1024-token setting roughly halves the number of windows versus 512 (3,686 vs 5,790), but this does not mean it halves training cost. Attention compute and memory rise with sequence length; actual throughput must be benchmarked on the intended hardware.
4. EOS supervision is structurally consistent in this audit: 5,074 declared assistant turns and 5,074 EOS targets at every window length. This verifies placement/counting at the data-window level, not whether the model learns to stop correctly.
5. Marker/content visibility is only a causal availability metric. A visible prompt can still be irrelevant, truncated in meaning, or insufficient for a correct answer.

## Decision

Do not treat the current 512-token CPU pilot as a clean test of dialogue learning: more than two-fifths of assistant target positions lack the corresponding user marker in the causal window.

Before selecting the natural-language baseline window length, compare at least 512 and 1024 on the same fixed train/validation split and measure:
- effective tokens/sec and peak memory on the target hardware;
- per-language and answer-length-stratified validation loss;
- free-generation dialogue quality on a frozen held-out set;
- prediction concentration and repetition;
- user-question visibility after the exact training windowing policy.

Do not infer that 1024 is automatically optimal. If 1024 is too costly, investigate question-anchored windows or a bounded prompt-plus-answer-history policy, and re-audit target-level conditioning after the change.

## Scope limits

This report is not a corpus rights approval, a completed pretraining result, or an independent dialogue capability evaluation. OASST1 remains subject to source/contributor terms review and the existing training-eligibility restrictions.
