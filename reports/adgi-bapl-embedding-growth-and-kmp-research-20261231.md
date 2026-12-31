# BAPL embedding-growth experiment and rejected KMP shortcut

Date: 2026-12-31
Branch: `research/oasst1-pair-aware-history-20261231`
Status: cloud experiment complete; diagnostic only; no default tokenizer or production approval.

## 1. Cloud execution evidence

- Embedding workflow: [Run 52981063001](https://github.com/hkm665/ADGI-1.0/actions/runs/52981063001)
- Exact tested HEAD: `e1c07e64ce1160bce7d19a5032484a65d5b2d4c9`
- Job conclusion: success.
- Compile, phrase-length regression, 60 experiment configurations, and artifact upload all completed successfully.
- Artifact: `tokenizer-embedding-transformer-experiment`, ID `18335189482`; contains exactly 60 JSON result files.
- Pair-aware unit workflow: [Run 52981063003](https://github.com/hkm665/ADGI-1.0/actions/runs/52981063003), success on the same restored branch state.
- All experiments used CPU, synthetic data only, two-layer Transformer (d_model=64, 4 heads, d_ff=128), and no pretrained weights. The 2-layer network is an integration diagnostic, not the intended 12–16 layer language baseline.

## 2. Embedding-growth correctness

Across the 60 configurations, the experiment's assertions verified:
- initial BAPL and byte-BPE vocabulary sizes were matched per configuration;
- newly appended embedding rows were trainable and received finite, nonzero gradients;
- all pre-existing embedding rows remained bit-identical after resize;
- tied input embedding / LM-head identity was preserved;
- AdamW optimizer state expanded to the new embedding shape;
- all 60 JSON outputs passed schema, budget, and metric checks.

This validates the current tokenizer → embedding resize → Transformer → loss → backpropagation integration path. It does not establish language quality, semantic representation quality, or generalization.

## 3. Validation result: phrase length trades away prediction supervision

Mean trained validation bits-per-byte (BPB), averaged over five seeds:

| Budget | BAPL lexical-unit cap | BAPL mean BPB | Matched byte-BPE mean BPB |
|---|---:|---:|---:|
| Fixed steps/bytes | 1 | 4.3031 | 4.8342 |
| Fixed steps/bytes | 2 | 5.2942 | 4.8342 |
| Fixed steps/bytes | 3 | 6.1306 | 4.8342 |
| Fixed steps/bytes | 4 | 6.5029 | 4.8141 |
| Fixed steps/bytes | 6 | 7.3165 | 4.7439 |
| Fixed steps/bytes | 8 | 7.2439 | 4.8572 |
| Target positions matched | 1 | 4.2193 | 4.8342 |
| Target positions matched | 2 | 5.6725 | 4.8342 |
| Target positions matched | 3 | 7.8045 | 4.8342 |
| Target positions matched | 4 | 8.4883 | 4.8141 |
| Target positions matched | 6 | 10.8344 | 4.7439 |
| Target positions matched | 8 | 10.7210 | 4.8572 |

The fixed-budget result is the cleaner comparison for equal optimizer steps and equal raw UTF-8 source bytes per step. At cap 1, BAPL obtains fewer training targets per step than byte-BPE (84 vs 108 in the representative configuration) yet achieves lower mean validation BPB in this tiny synthetic task. As phrase length grows, target positions collapse and validation degrades.

The target-position-matched mode is not compute- or data-exposure-matched: it increases optimizer steps and raw source-byte exposure. For seed 1729, cap 1 required 42 BAPL steps vs 32 byte-BPE steps and exposed 6,048 vs 4,608 source bytes (1.3125x); cap 2 required 70 steps and 10,080 bytes (2.1875x). Even with that additional exposure, caps 2–8 performed worse. The target-matched results must not be presented as an equal-compute win.

Interpretation: phrase compression alone is not a learning benefit. A tokenizer that makes the sequence too short can remove next-token supervision opportunities. Keep phrase-unit caps conservative until a realistic corpus and compute-matched evaluation show otherwise. These synthetic results do not justify choosing BAPL over byte-BPE for natural language.

## 4. Rejected optimization: KMP token positions are not raw-byte occurrence positions

An attempted optimization passed KMP token-sequence occurrence offsets into exact serialized-stream scoring, replacing the existing raw-byte candidate search. It failed the regression:

- Test: `test_selected_phrase_retokenizes_embedded_longer_word_documents`
- Expected candidate: `b"abcx"`
- Counterexample contains a longer lexical span such as `abcxunique000`.
- Token-sequence KMP does not report the prefix occurrence inside that longer lexical span, while the original raw-byte matching path does. The prefix can still affect longest-match tokenization and candidate gain.

The shortcut was therefore semantically non-equivalent and was rolled back. Source and test files were restored; the clean Pair-aware workflow passed on HEAD `e1c07e64ce1160bce7d19a5032484a65d5b2d4c9`.

Invariant: KMP positions may accelerate exact token-sequence occurrence counting only. They must never replace raw-byte substring matching used by exact candidate retokenization/scoring. Preserve embedded-prefix behavior.

## 5. Confirmed end-to-end mining hotspots

Earlier cloud profiling of the full synthetic mining path (artifact associated with profile run 18335532706) found both candidate occurrence scanning and candidate upper-bound scoring to be material costs:

| Scenario | `_candidate_occurrences` cumulative | `_candidate_gain_upper_bound` cumulative |
|---|---:|---:|
| Periodic | 0.1255 s | 0.1568 s |
| Repetitive | 0.3448 s | 0.3269 s |

In the repetitive case, candidate occurrence scanning took about 0.345 s (1,078 calls) and upper-bound scoring about 0.327 s (2,745 calls). Optimizing only KMP scanning cannot be assumed to yield proportional end-to-end speedup.

A separate full-mining adversarial profile (artifact 18335409307) showed the shared-prefix case reaching 10,000,019 work units against a 10,000,000 cap, with 5,344,700 candidate bytes searched and 1,482,820 bytes retokenized. This is a real bounded-work rejection, not evidence of successful completion. The miner must fail closed under this workload.

## 6. Next algorithm experiment (not yet implemented)

Evaluate an adaptive per-document pair-position index for exact token-sequence occurrence counting:

1. Build an index from adjacent token pairs to sorted positions per document.
2. For each candidate with at least two units, use the rarer available pair as an anchor and verify the full candidate at each proposed position. Single-unit candidates retain the current KMP path.
3. Select indexed scan vs KMP using a deterministic estimated-work comparison.
4. Keep the existing raw-byte substring search in exact candidate retokenization completely unchanged.
5. Differentially compare complete per-document occurrence maps, candidate sets, scores, selected phrases, and serialized stream costs against the current implementation on randomized, embedded-prefix, repetitive, sparse-document, and shared-prefix-adversarial corpora.
6. Include index construction time, memory, and work units in the benchmark; do not report scan-only speedup as end-to-end speedup.
7. Retain the current implementation unless exact equivalence and a meaningful end-to-end win are both demonstrated.

This is a research proposal only. No optimization from this section is active in the tokenizer.

## 7. Scope and authorization

- Synthetic-only research; no OASST1 files or data were accessed, read, downloaded, prepared, or trained on in this work.
- No merge, release, deployment, or production tokenizer change was made.
- Keep BAPL separate from the expandable per-token representation research in PR #377.
