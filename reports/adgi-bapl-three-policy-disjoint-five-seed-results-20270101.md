# BAPL three-policy disjoint synthetic study — 2027-01-01

## Purpose

Compare three candidate-selection policies while separating the data roles:

1. Compression-only: the tokenizer's greedy extension miner.
2. Length/frequency-matched control: repeated spans matched to the compression-selected set by exact UTF-8 byte-length multiset and nearest available occurrence counts.
3. Hybrid rank-sum: candidate ranking by the sum of individual compression-gain rank and frozen-model low-NLL rank.

This is a synthetic mechanism diagnostic, not a natural-language benchmark or a production tokenizer decision.

## Cloud execution

- Repository: `hkm665/ADGI-1.0`
- Branch: `research/oasst1-pair-aware-history-20261231`
- Workflow run: [53107730316](https://github.com/hkm665/ADGI-1.0/actions/runs/53107730316)
- Artifact: [five-seed result JSON files](https://github.com/hkm665/ADGI-1.0/actions/runs/53107730316/artifacts/18388941222)
- Workflow head at execution: `27393bbf0010c7cb402366cca0ffb0af222435cc`
- Five seeds: 1729, 2718, 31415, 42424, 65537
- Five-seed workflow completed successfully; compile and all five experiment runs completed.

## Data-role isolation

| Role | Documents | Actual use |
|---|---:|---|
| Base-model training | 768 | Model pretraining; first 64 also train the base tokenizer |
| Candidate mining and scoring | 245 | Deterministic first 64 used for phrase mining, frequency matching, compression scoring, and frozen-model NLL |
| Embedding adaptation | 261 | Adaptation only |
| Final held-out evaluation | 262 | Evaluated after adaptation only |

The generator constructs pairwise-disjoint document sets and the tests assert no cross-partition document duplicates. The model is initialized and trained from scratch; no third-party pretrained weights are used.

The diagnostic Transformer has 2 layers, d_model=64, max_seq_len=128. Each seed uses 32 pretraining updates and 32 adaptation updates per arm, batch size 16, and 8 new phrases per arm. The tokenizer mining samples are fixed-size and drawn only from their designated partitions.

## Held-out result

Metric: held-out negative log-likelihood divided by raw UTF-8 bytes, expressed as bits per byte (BPB). Lower is better.

| Seed | Compression-only | Matched control | Hybrid rank-sum |
|---:|---:|---:|---:|
| 1729 | 1.0069 | 1.2265 | 1.2311 |
| 2718 | 0.8880 | 1.1127 | 1.0170 |
| 31415 | 0.9869 | 1.2055 | 1.2435 |
| 42424 | 1.0137 | 1.2808 | 1.2860 |
| 65537 | 0.9076 | 1.0651 | 1.0568 |
| **Mean** | **0.9606** | **1.1781** | **1.1669** |
| Sample SD | 0.0586 | 0.0876 | 0.1212 |

Paired differences (positive means the second policy is worse than compression-only):

| Comparison | Mean paired BPB difference | Sample SD | Seeds favoring compression |
|---|---:|---:|---:|
| Matched control − compression | +0.2175 | 0.0391 | 5/5 |
| Hybrid − compression | +0.2063 | 0.0641 | 5/5 |
| Hybrid − matched control | −0.0112 | 0.0502 | 3/5 favor matched control |

Compression-only is lower-BPB than both alternatives on all five seeds. Hybrid is marginally better than the matched control on the mean, but the paired difference is small relative to its seed-to-seed variation and it wins against the control on only two of five seeds. This does not establish a hybrid benefit.

## Interpretation and limits

- The present frozen-model low-NLL signal does not improve the final held-out metric when used in this hybrid rank-sum policy.
- This is not evidence that predictive utility is intrinsically irrelevant. The current score is base-model continuation NLL per candidate byte, not the causal effect of adding and adapting a new embedding row.
- The hybrid rank uses individual candidate gains. It does not recompute joint compression interactions among the selected phrase set; overlapping or competing phrases can make individual gains non-additive.
- The three policy sets are not all length-matched: only the control is explicitly matched to compression-only. Token target counts, sequence lengths, and adaptation compute can differ. Raw-byte exposure, target positions, nonpadding positions, and wall time are recorded in each run output.
- The dataset is synthetic, the Transformer is only a two-layer diagnostic, and the number of seeds is small. These results do not transfer to natural language or the planned 12–16 layer baseline.

## Decision

Do not replace the compression-only default and do not promote the low-NLL hybrid ranker. Preserve this result as a negative screening result. The next useful algorithmic step is to test whether a candidate's *post-expansion embedding adaptation effect* predicts held-out improvement, while controlling phrase byte lengths, occurrence frequencies, target positions, and compute. The current frozen-model NLL should remain a diagnostic feature, not an acceptance criterion.
