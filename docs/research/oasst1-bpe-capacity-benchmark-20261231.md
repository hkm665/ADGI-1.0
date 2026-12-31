# ADGI BPE vocabulary-capacity benchmark — 2026-12-31

Status: two cloud measurement rounds completed. This is a tokenizer compression/throughput experiment, **not** a model-quality experiment and **not** production training approval.

## Reproducibility

- Repository: `hkm665/ADGI-1.0`
- Branch: `chatgpt/open-language-encoding-spec-20261231`
- Workflow run: [52940707515](https://github.com/hkm665/ADGI-1.0/actions/runs/52940707515)
- Tested code HEAD: `a0c0891f5b84a496c70f26788c1e1aa6e25cd828`
- Final branch HEAD after workflow-trigger metadata commit: `55f93967ffb35bb578372dbc8953d3f0f43d311d`
- Report artifact: `18320600285`
- Artifact SHA-256: `e8c5b056ac830564c7347fec24817d9dacfb326b40001a9bb68ddc0339b08399`
- Source artifact run: `52123905021`, source artifact ID `17985001010`
- Source ZIP SHA-256: `d7eeed577bafedc05ad5bdb7724be1f041847994fd509e93ddc0df9ee8ed7890`
- Extracted documents SHA-256: `1c7d17b84cd1b67b752682805c613f3e2ecc4f46584a3caefb7c63add433e4f1`
- Exact source revision: `a2c461b87baf5f2c581c20ca75d13d4e7b21c5cb`
- Focused tests: 6 passed.
- Artifact download, source digest verification, corpus audit, tokenizer benchmark and report upload: passed.

## Experimental protocol

- 3,000 selected OASST1 pilot documents were split by the repository's deterministic duplicate/context-connected document splitter, seed 17, 90% train / 10% validation.
- Train: 2,700 documents / 4,852,317 UTF-8 bytes.
- Validation: 300 documents / 530,340 UTF-8 bytes.
- BPE merges were fitted on the training partition only, using the full training partition rather than the former 200KB tokenizer sample.
- One 32,768-capacity tokenizer was trained once. The 1,024/4,096/8,192/16,384 capacities are exact prefixes of the same deterministic merge table. This isolates capacity/merge-depth effects without repeatedly fitting separate tokenizers.
- Each capacity was measured on the same train and held-out validation documents, with BOS/EOS excluded.
- This first run measures aggregate compression and one-pass encode throughput. It does not yet provide per-language results, repeated timing distributions, or downstream model quality.

## Results

| Vocabulary | Validation tokens | Tokens / byte | Bytes / token | Reduction vs byte fallback | Encode throughput |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 226,003 | 0.4261 | 2.347 | 57.39% | 0.803 MB/s |
| 4,096 | 157,993 | 0.2979 | 3.357 | 70.21% | 0.643 MB/s |
| 8,192 | 134,014 | 0.2527 | 3.957 | 74.73% | 0.592 MB/s |
| 16,384 | 115,773 | 0.2183 | 4.581 | 78.17% | 0.554 MB/s |
| 32,768 | 102,657 | 0.1936 | 5.166 | 80.64% | 0.523 MB/s |

Train partition results follow the same trend: tokens/byte decreased from 0.4327 at 1,024 to 0.1811 at 32,768.

Maximum-capacity tokenizer fit:
- Requested / actual vocabulary: 32,768 / 32,768.
- Merge count: 32,508.
- Full 4,852,317 training bytes.
- Fit wall time: 37.28 seconds.
- Process peak RSS: 665,392 KiB (about 650 MiB).
- Merge-table SHA-256: `957ec0c8f7de5dbb12a1c8bcb2f7e10d656cb26369a016def661a524459b4923`.

## Interpretation

1. **512 is not a limit and is not the formal baseline.** The current pretraining CLI requires an explicit `--tokenizer-vocab-size` for new training; there is no fixed default vocabulary size. The old 512 setting is not used in this capacity sweep.
2. On this selected corpus, moving from 1,024 to 32,768 reduced held-out token count from 226,003 to 102,657, a 54.6% reduction relative to the 1,024-tokenizer output. This is a substantial compression result on this corpus.
3. The benefit has diminishing returns: the largest absolute gains occur in earlier steps; each subsequent capacity increment removes fewer validation tokens.
4. Encode throughput declined from about 0.803 MB/s to 0.523 MB/s (about 34.9% lower) as merge depth increased. The current encoder therefore trades lower model sequence length for lower tokenizer preprocessing throughput.
5. The 32K result does **not** prove that 32K is optimal. Larger vocabularies remain admissible. Nor does token compression prove better language learning: embedding/output-head parameter costs, rare-token estimation, fixed-compute model quality, and generation must still be measured.
6. These aggregate results are not enough to decide bilingual quality. The source data is English-skewed, and per-language/script token expansion has not yet been reported.

## Important methodological limitations

- One maximum-capacity fit was used and smaller vocabularies were exact merge prefixes. The reported 37.28s fit time and peak RSS belong only to the 32K fit; they are not separate per-capacity fit timings.
- Encoding timings are single-pass, ordered measurements without repeated warmup/median confidence intervals. Treat them as preliminary throughput observations, not stable performance claims.
- No model was trained and no checkpoint was changed.
- This selected 3,000-document OASST1 artifact is marked `INTERNAL_RESEARCH_PILOT_ONLY`; production training remains `NOT_APPROVED`.

## Next experiment

Before using any capacity to train a model:
1. Add repeated/warmed encoding measurements and randomized capacity order.
2. Report script/language-stratified token expansion (Chinese Han, Latin, kana, Cyrillic, Greek, etc.) with explicit limitations for mixed-script text.
3. Expand the corpus sample beyond this small selected pilot when an approved corpus snapshot is available.
4. Compare downstream models under equal parameter, token-exposure and compute budgets, reporting bits-per-byte/character and held-out generation quality—not only token-level loss.
5. Continue capacity exploration above 32K if the full-corpus long-tail and fixed-compute results justify it. 32K is a measured point, not a ceiling.


## Second cloud round — repeated timing and script diagnostics

- Workflow run: [52941417276](https://github.com/hkm665/ADGI-1.0/actions/runs/52941417276), completed successfully.
- Exact tested code HEAD: `34bd2739316c030d8c05cf79ce6d9de027f79161`.
- Focused tests, pinned source artifact download and SHA-256 verification, corpus coverage generation, benchmark, and artifact upload: all passed.
- Report artifact: `18320640870`; ZIP SHA-256: `f543d47213c04e680bcca3873feda4fa1362e981e6d5d2684aa9d8f810ce4204`.
- Source documents SHA-256 remains `1c7d17b84cd1b67b752682805c613f3e2ecc4f46584a3caefb7c63add433e4f1`.
- Timing protocol: seeded randomized capacity order `[1024, 8192, 4096, 16384, 32768]`, one warmup pass, three full-partition timing repeats, median reported.
- Maximum-capacity fit: 41.10 seconds; peak RSS 666,132 KiB.
- One 32,768-capacity merge table was fitted once on all 2,700 training documents; smaller capacities are exact deterministic prefixes. Validation documents were not used for merge fitting.

| Vocabulary | Validation tokens | Tokens / byte | Bytes / token | Median encode throughput |
|---:|---:|---:|---:|---:|
| 1,024 | 226,003 | 0.4261 | 2.347 | 0.789 MB/s |
| 4,096 | 157,993 | 0.2979 | 3.357 | 0.632 MB/s |
| 8,192 | 134,014 | 0.2527 | 3.957 | 0.574 MB/s |
| 16,384 | 115,773 | 0.2183 | 4.581 | 0.528 MB/s |
| 32,768 | 102,657 | 0.1936 | 5.166 | 0.489 MB/s |

The validation token counts and compression ratios match round one exactly. The repeated/warmed median throughput is lower than round one's single-pass measurements: 0.789 vs 0.803 MB/s at 1K and 0.489 vs 0.523 MB/s at 32K. Therefore use round two's repeated measurements as the better current estimate; do not average the two rounds because their timing protocols differ. Across capacities, 1K to 32K reduces validation token count by 54.6%, while median encode throughput declines by about 38.0%.

### Per-contiguous-script diagnostic

The benchmark additionally tokenizes contiguous Unicode-script runs separately. Selected validation results:

| Script bucket | UTF-8 bytes | 1K tokens/byte | 32K tokens/byte |
|---|---:|---:|---:|
| Latin | 383,161 | 0.5061 | 0.2866 |
| Han | 32,571 | 0.6847 | 0.2433 |
| Punctuation | 21,734 | 0.8888 | 0.8380 |
| Whitespace | 87,310 | 0.9222 | 0.9175 |
| Numbers | 3,284 | 0.8925 | 0.6821 |
| Symbols | 1,894 | 0.8796 | 0.8284 |

This diagnostic is not language identification. Each contiguous script run is encoded separately, so merges spanning script boundaries are excluded. Han is not equivalent to Chinese-language text (for example, Japanese may contain Han), and Latin is not equivalent to English. The selected Han bucket is also much smaller than the Latin bucket in this pilot. These numbers are diagnostic evidence only, not a bilingual fairness or quality score.

### Updated interpretation and next step

1. The compression curve is reproducible across the two runs: held-out token counts are identical, and larger merge capacity consistently reduces fragmentation on this pilot.
2. The throughput trade-off is also consistent, but the repeated/warmed protocol gives a more conservative estimate than the first single-pass timing.
3. Larger vocabularies still cannot be declared better for model learning. This benchmark does not include embedding/output-head parameter costs, model training, fixed-compute comparison, bits-per-byte validation, or generation quality.
4. The script diagnostic suggests Han fragmentation benefits substantially from increased capacity in this sample, but language labels and mixed-language passage segmentation are still needed before drawing language-level conclusions.
5. Next, expand capacity beyond 32K (for example 64K and 128K) only after checking the BPE trainer/encoder scaling path and acquiring an approved, broader corpus snapshot. Then compare candidate tokenizers under equal parameter and compute budgets. Do not start production training from this internal pilot.

The second round supersedes the first round's single-pass throughput values for current throughput interpretation. It does not supersede the first round's identical compression counts, and it does not change the pilot's `INTERNAL_RESEARCH_PILOT_ONLY` / production `NOT_APPROVED` status.


## Third cloud round — 64K / 128K capacity extension

- Workflow run: [52942285257](https://github.com/hkm665/ADGI-1.0/actions/runs/52942285257), completed successfully.
- Exact tested code HEAD: `8b0336bc696db4b8c5dee7ea04d08e36689b1023`.
- Focused tests, pinned source artifact verification, corpus audit, 7-capacity benchmark, and artifact upload: all passed.
- Artifact ID: `18320915603`; artifact SHA-256: `0a58d765532bba1dd97416ca1145e97a6c072a6320dc11862b8a128622a4dd2e`.
- Same 3,000-document pilot and deterministic split: 2,700 train / 300 validation; tokenizer fit only on train.
- Capacity order was seeded and randomized: 65,536; 1,024; 4,096; 131,072; 8,192; 16,384; 32,768.
- One warmup and three full validation timing repeats; median throughput reported.
- One 131,072-capacity merge table was fitted once; lower capacities are exact prefixes of that table.
- Fit time: 41.3291 seconds; peak process RSS: 750,192 KiB (about 732.6 MiB); 130,812 merges; actual maximum vocabulary 131,072.

| Vocabulary | Validation tokens/byte | Bytes/token | Median encode throughput |
|---:|---:|---:|---:|
| 1,024 | 0.4261 | 2.347 | 1.144 MB/s |
| 4,096 | 0.2979 | 3.357 | 0.886 MB/s |
| 8,192 | 0.2527 | 3.957 | 0.802 MB/s |
| 16,384 | 0.2183 | 4.581 | 0.734 MB/s |
| 32,768 | 0.1936 | 5.166 | 0.677 MB/s |
| 65,536 | 0.1758 | 5.688 | 0.600 MB/s |
| 131,072 | 0.1644 | 6.084 | 0.634 MB/s |

The 128K capacity reduces validation token count by about 61.4% relative to 1K, and by about 15.1% relative to 32K. The compression gain beyond 32K is real in this pilot, but clearly smaller than the earlier 1K-to-32K gain. Throughput generally declines as merge depth grows; the 128K median is slightly above the 64K result, so this small timing difference should not be interpreted as a genuine speed improvement without additional timing repetitions and noise analysis.

### Script-run diagnostic

| Script bucket | 1K tokens/byte | 32K tokens/byte | 64K tokens/byte | 128K tokens/byte |
|---|---:|---:|---:|---:|
| Latin | 0.5061 | 0.2866 | 0.2723 | 0.2653 |
| Han | 0.6847 | 0.2433 | 0.2197 | 0.2048 |

The Han and Latin buckets continue to improve, but with smaller incremental gains beyond 32K. These are contiguous Unicode-script-run measurements, not language identification; they exclude cross-script merges and cannot establish Chinese/English quality parity.

### Interpretation and limits

1. The 128K tokenizer fit completed within this CI runner's available resources: 41.33 seconds and approximately 733 MiB peak RSS. This is a measured result for this 4.85MB training partition and this implementation, not a guarantee for a much larger corpus.
2. Moving from 32K to 64K reduces validation tokens/byte from 0.1936 to 0.1758 (about 9.2% fewer tokens); moving from 64K to 128K reduces it from 0.1758 to 0.1644 (about 6.5% fewer). The incremental compression benefit is diminishing.
3. Moving from 1K to 128K reduces validation tokens by about 61.4%, but this is tokenizer compression only. It does not prove better model learning or lower total training cost.
4. The model-side cost of a larger vocabulary remains unmeasured: embedding and output projection parameters, optimizer states, logits computation, rare-token sample efficiency, and fixed-compute quality must be included before selecting a capacity.
5. No model was trained; no production corpus was approved. The selected OASST1 pilot remains `INTERNAL_RESEARCH_PILOT_ONLY`, with production training `NOT_APPROVED`.

Next step: preserve these results as the baseline, then evaluate vocabulary-dependent model costs and a broader approved corpus before running any equal-parameter/equal-compute language-model comparison. Do not infer an optimal vocabulary size from tokenizer compression alone.
