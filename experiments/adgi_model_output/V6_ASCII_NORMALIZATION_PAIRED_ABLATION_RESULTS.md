# v6 ASCII normalization fast-path: paired ablation results

Date: 2026-12-21

## Decision summary

The ASCII-only boundary fast path in `adgi/streaming_normalization.py` has passed a same-input, paired baseline-versus-optimized ablation at 100,000 documents. In the formal run, median preparation wall time fell from 354.574 s to 284.741 s (optimized/baseline = 0.80305, a 19.70% reduction). All three paired ratios were tightly grouped (0.80305, 0.80061, 0.80232).

This is evidence for a substantial runtime improvement in the tested synthetic workload. It is not yet a claim about real-world corpora or end-to-end model training.

## Formal run

- Workflow run: [50792075871](https://github.com/hkm665/ADGI-1.0/actions/runs/50792075871)
- Head commit: `7fa184da528ee548303cec926db3729b7852a80d`
- Artifact: `17438625885` (`adgi-v6-normalization-paired-ablation-100k`)
- Artifact report schema: `adgi-v6-normalization-paired-ablation-v1`
- Input: deterministic synthetic corpus only; 100,000 documents; 5,000 giant-component documents; 119,728,416 bytes.
- Source SHA256: `f35c856dbe7dd4478c3e0cd58fb01bcb4f69a91490ab3b8f5de5ef47d11f8f42`
- Three alternating baseline/optimized pairs; all six runs independently replayed successfully.
- Baseline and optimized shard hashes match within every pair.

### Formal medians

| Stage | Baseline (s) | Optimized (s) | Optimized / baseline |
|---|---:|---:|---:|
| Total preparation wall | 354.5745 | 284.7409 | 0.80305 |
| Total preparation CPU | 354.5004 | 284.6801 | 0.80305 |
| Pass 1 ingest and grouping | 176.4884 | 141.0542 | 0.79923 |
| Pass 2 shard and provenance write | 170.7532 | 136.3267 | 0.79838 |
| Component assignment and digest | 7.0728 | 7.0720 | 0.99989 |

The three paired total-wall ratios were 0.80305, 0.80061, and 0.80232. Pass 1 and Pass 2 both improved by about 20%; component assignment/digest did not materially change. The speedup is therefore localized to the preparation path affected by the boundary check, rather than digest computation.

## Independent confirmation

A second successful run of the same benchmark used the same source corpus SHA256 and byte count:

- Workflow run: [50792064381](https://github.com/hkm665/ADGI-1.0/actions/runs/50792064381)
- Head commit: `d4369f4c02414aec920379f6fdfadeaef3d204e8`
- Artifact: `17438174306`
- Three pairs; all six runs independently replayed; within-pair shard hashes matched.
- Median preparation wall: 360.6233 s baseline versus 292.2809 s optimized; ratio 0.81049 (18.95% reduction).
- Pass 1 ratio: 0.81255; Pass 2 ratio: 0.79944.

The second run is a separate workflow execution, not a different corpus. Its result corroborates the direction and approximate magnitude of the measured speedup.

## Correctness and scope

The benchmark report confirms:
- Train/validation/test document counts are exactly 80,000/10,000/10,000 in every run.
- Each baseline/optimized pair has identical train, validation, and test shard hashes.
- All six runs pass independent source-to-shard replay verification.
- The corpus is synthetic. No production corpus, multilingual real-world corpus, or end-to-end training throughput claim is made here.

## Implementation boundary

The optimization is deliberately narrow: for a non-empty normalization segment, ASCII next characters are treated as safe normalization boundaries without invoking Unicode normalization. Non-ASCII behavior remains on the existing path. This does not change the grouping/splitting policy or the serialized corpus.

## Status and next validation

- Code and regression tests are submitted in PR #284 and carried into PR #285.
- PR #285 paired-ablation workflow completed successfully; its benchmark artifact was downloaded and inspected.
- Native code-model CI at the same head completed successfully (run [50792086931](https://github.com/hkm665/ADGI-1.0/actions/runs/50792086931)).
- PR #285 remains Draft/Open/unmerged. No release or production rollout is authorized by this result.

Next acceptance step: run the same paired comparison against a representative non-synthetic corpus, retaining exact shard-hash equality and independent replay as hard correctness gates. Only after that should this optimization be considered for broader adoption.
