# BAPL tokenizer–embedding growth cloud validation

Date: 2027-01-01
Branch: `research/oasst1-pair-aware-history-20261231`
Validated commit: `cb44abb021d48ef31ee2ee1de9e600da8052dfea`
Workflow runs:
- Pair-aware dialogue / BAPL regression: https://github.com/hkm665/ADGI-1.0/actions/runs/53103271152
- Tokenizer–embedding Transformer experiment: https://github.com/hkm665/ADGI-1.0/actions/runs/53103271103
Artifact: `tokenizer-embedding-transformer-experiment` (60 JSON configuration files; 120 tokenizer result records).

## Executive result

Both GitHub Actions jobs completed successfully. The tokenizer–embedding artifact contains 60 configurations: 5 seeds × 6 BAPL phrase-unit caps × 2 budget modes. Each configuration compares BAPL and byte-BPE, yielding 120 result records.

The expansion mechanics passed their recorded invariants in all 120 records:
- old embedding rows preserved;
- newly added rows trainable;
- optimizer state expanded;
- tied embedding / LM-head relationship preserved;
- new embedding gradient norm nonzero.

This validates the tested expansion path, not general language quality.

## Validation metric

Metric is held-out bits per UTF-8 byte (BPB); lower is better. Values below are means across five seeds.

### Fixed budget

Both tokenizers received 32 optimizer steps and 4,608 raw UTF-8 training bytes per seed.

| BAPL maximum phrase units | BAPL validation BPB | byte-BPE validation BPB |
|---:|---:|---:|
| 1 | 4.3031 | 4.8342 |
| 2 | 5.2941 | 4.8342 |
| 3 | 6.1306 | 4.8342 |
| 4 | 6.5029 | 4.8141 |
| 6 | 7.3165 | 4.7439 |
| 8 | 7.2439 | 4.8572 |

Only the most conservative one-unit BAPL setting outperformed byte-BPE in this synthetic diagnostic. Increasing the phrase-unit cap reduced target positions seen under the same raw-byte budget (BAPL mean target positions per seed: 2,688 / 1,600 / 832 / 640 / 512 / 384 for caps 1 / 2 / 3 / 4 / 6 / 8). This is consistent with a supervision-density confound: fewer next-token targets are presented for the same source bytes.

### Target-position-matched budget

BAPL received additional optimizer steps to approximately match byte-BPE target positions. This is not compute-matched and exposes BAPL to more raw bytes.

| BAPL maximum phrase units | BAPL validation BPB | byte-BPE validation BPB | BAPL steps | BAPL raw UTF-8 bytes |
|---:|---:|---:|---:|---:|
| 1 | 4.2193 | 4.8342 | 42 | 6,048 |
| 2 | 5.6725 | 4.8342 | 70 | 10,080 |
| 3 | 7.8045 | 4.8342 | 133 | 19,152 |
| 4 | 8.4883 | 4.8141 | 186 | 26,784 |
| 6 | 10.8344 | 4.7439 | 248 | 35,712 |
| 8 | 10.7210 | 4.8572 | 342 | 49,248 |

At cap 1, BAPL has a lower BPB but uses 1.3125× the raw-byte exposure of the 32-step byte-BPE run. At larger caps, matching target positions requires sharply more steps and bytes, yet validation BPB degrades. This argues against treating token-count reduction as an adequate optimization objective.

## Interpretation and limitations

1. Embedding growth mechanics work in this test: preservation, trainability, optimizer-state expansion, and tied-weight invariants held for all records.
2. Tokenizer compression does not automatically improve learning. Larger phrase caps reduce target-position density at fixed raw-byte exposure and perform worse in this small model.
3. The target-position-matched condition is not a fair compute comparison: it grants BAPL more optimizer steps and more raw bytes.
4. The task uses a tiny synthetic corpus, five seeds, and a two-layer diagnostic Transformer (d_model 64, 4 heads, d_ff 128). It is not the 12–16-layer natural-language baseline and does not establish open-domain generalization.
5. The current evidence supports retaining the cap-1 setting as a diagnostic reference only; it does not authorize changing the default tokenizer.

## Next core investigations

- **Supervision-density control:** compare tokenizers at matched raw bytes, matched target positions, and matched optimizer/FLOP budgets; report all three separately. Avoid interpreting any one budget as universally fair.
- **Growth initialization and adaptation:** isolate initialization of new embedding rows, learning-rate treatment, optimizer-state initialization, and warm-up; measure whether new rows learn useful representations rather than merely receiving nonzero gradients.
- **Candidate utility:** score candidate phrases by held-out model loss/BPB improvement per added vocabulary row and per unit of mining cost, not compression alone. Keep selection corpus-disjoint from validation.
- **Tokenizer construction cost:** continue profiling candidate scoring and memory/time overhead; do not assume compression gain offsets construction cost.
- **Scale only after diagnosis:** rerun a focused set on a more representative synthetic multilingual corpus before considering the 12–16-layer from-scratch language baseline.

## Data and authorization boundary

Synthetic data only. No OASST1 access, download, preparation, or training occurred. No default tokenizer switch, merge, deployment, or release is authorized.


## Method audit correction (2027-01-01)

A source-level audit of `scripts/experiment_tokenizer_embedding_transformer.py` found that `trained_validation_metrics` are calculated **before** vocabulary growth. After growth, the script performs only one update on the growth examples and records training loss on those same examples; it does not run held-out evaluation after growth. Consequently, the BPB table above compares the initial tokenization/training phase and cannot be attributed to the new embedding rows. The mechanical invariants (old-row preservation, tied-weight identity, optimizer-state expansion, and finite nonzero new-row gradients) are valid, but they do not demonstrate post-growth adaptation quality. See `reports/adgi-tokenizer-embedding-experiment-method-audit-20270101.md` for the audit and corrected experimental design.
