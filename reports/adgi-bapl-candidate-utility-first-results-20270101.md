# BAPL candidate utility comparison — first cloud result

Date: 2027-01-01
Branch: `research/oasst1-pair-aware-history-20261231`
Workflow: https://github.com/hkm665/ADGI-1.0/actions/runs/53104595850
Commit: `ff2a7aba604112875d37c64ea6d7607cfa3abd03`
Artifact: `bapl-candidate-utility` (five seeds, artifact ID `18386534121`).

## Question

Does the phrase set selected by the current serialized-cost greedy objective produce better downstream model predictions than an alternative repeated-phrase set with the same number of entries, exactly matched UTF-8 byte lengths, and matched corpus occurrence counts?

## Method

- Five seeds: 1729, 2718, 31415, 42424, 65537.
- One two-layer, 64-dimensional Transformer is trained from scratch for 32 steps on the same synthetic pre-growth corpus per seed.
- Both arms start from identical pretrained model and AdamW states.
- Compression arm uses the eight phrases selected by `BoundaryAwarePhraseTokenizer.extend`.
- Control arm samples eight other repeated contiguous lexical-span candidates, matching each selected phrase's UTF-8 byte length exactly and choosing the nearest available occurrence count. The control excludes all selected phrases.
- In this corpus, all selected and control phrases are 12 UTF-8 bytes and every candidate occurs twice in the growth corpus.
- Both arms adapt for 32 steps on the same raw UTF-8 growth corpus and are evaluated after adaptation on the same held-out synthetic texts.
- The workflow asserts embedding-prefix preservation, AdamW moment-prefix preservation, zero new-row moments at resize, tied-head identity, nonzero new-row gradients, and actual new-row updates.

## Results

| Seed | Compression-selected BPB | Matched-control BPB | Selected target positions / step | Control target positions / step |
|---:|---:|---:|---:|---:|
| 1729 | 4.3253 | 4.2686 | 52 | 114 |
| 2718 | 4.4271 | 4.0704 | 52 | 110 |
| 31415 | 4.2723 | 3.9642 | 52 | 102 |
| 42424 | 4.3639 | 4.2708 | 52 | 124 |
| 65537 | 4.3864 | 4.1613 | 52 | 122 |
| **Mean** | **4.3550** | **4.1471** | **52.0** | **114.4** |

Paired BPB difference (selected minus control): mean **+0.2079**, sample SD **0.1309**; selected arm is worse on all five seeds in this run.

The compression-selected phrases reduce the number of next-token targets per growth batch by about 54.5% relative to the matched controls. Thus the two arms are matched on raw-byte exposure and optimizer steps, but not on target-position exposure or effective training signal.

## Interpretation

This is a meaningful warning signal, not yet a clean causal verdict:
- Candidate sets are tightly matched for vocabulary growth count, exact byte-length multiset, and observed occurrence count.
- The miner-selected set compresses the growth corpus much more aggressively (52 versus 114.4 target positions per step).
- Under equal raw-byte exposure and optimizer-step count, its held-out BPB is worse on all five seeds.
- However, target-position exposure differs by more than 2x. The experiment therefore cannot distinguish whether the gap comes from candidate semantic/predictive quality, reduced supervision density caused by compression, or their interaction.
- The control is not a semantic gold standard; it is a repeated-span alternative selected by deterministic frequency matching.

## Required next control

Run a second budget regime that matches total next-token target positions between the two candidate sets, while explicitly reporting the resulting raw-byte exposure and model compute. Keep the fixed-raw-byte results above as a separate regime. Do not change the default tokenizer or claim that the miner's candidate objective is disproven from this first comparison.

## Scope

Synthetic data only; no OASST1 access, download, preparation, or training. No default tokenizer switch, merge, deployment, or release is authorized.


## Post-run implementation audit — initialization confound

A full source audit found that the two arms used different RNG seeds when creating the resized model parameters (`seed + 0` versus `seed + 1`). Although the pre-growth weights and optimizer states were identical, the newly appended random embedding rows therefore differed between arms. This introduces an avoidable initialization confound.

Accordingly, the numerical comparison above is retained as an exploratory observation only and **must not be treated as evidence that the compression-selected candidate set is worse**. Both the fixed-raw-byte and target-position-matched scripts have now been corrected to use the same RNG seed for both arms, so the appended random-row initial values are identical elementwise before adaptation. The raw-byte-matched five-seed experiment is being rerun, and the target-position-matched run uses the corrected shared initialization. Conclusions must be based on the corrected artifacts.
