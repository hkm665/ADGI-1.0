# BAPL post-growth embedding initialization ablation — cloud results

Date: 2027-01-01
Branch: `research/oasst1-pair-aware-history-20261231`
Validated workflow: https://github.com/hkm665/ADGI-1.0/actions/runs/53104246108
Validated commit: `0680b91411ba9bab8c8f1d65962c1a1843cf129c`
Artifact: `bapl-post-growth-embedding-ablation` (5 seed JSON files; artifact ID `18388030519`).

## Design

For each of five seeds (1729, 2718, 31415, 42424, 65537):
- Train one two-layer Transformer from scratch on the same synthetic pre-growth corpus for 32 steps.
- Freeze the resulting model state and a single fixed set of eight extension phrases.
- Continue from identical pre-growth model and optimizer states for 32 steps on identical growth examples, using three arms:
  1. `no-growth`: retain original tokenizer/vocabulary.
  2. `random`: append the eight phrase rows with the current normal random initialization.
  3. `compositional`: append the same rows, then initialize each as the mean of its constituent old-token embeddings.
- All arms use the same learning rate, AdamW moments from pre-growth training, and the same raw UTF-8 growth examples per step.
- Evaluate after continuation on a held-out synthetic set, reporting summed next-token NLL per UTF-8 byte (BPB).

The script checks exact preservation of old embedding rows at resize, exact preservation of the old AdamW first/second moments, zero initialization of new optimizer moments, tied embedding/LM-head identity, and post-resize trainability.

## Results

Mean held-out BPB across five seeds (lower is better):

| Arm | Mean BPB | Target positions / continuation step | Mean new-row update L2 | Mean new-row gradient norm |
|---|---:|---:|---:|---:|
| No growth | 4.0246 | 210 | 0 | 0 |
| Random initialization | 4.3353 | 52 | 0.9970 | 0.2275 |
| Compositional mean initialization | 4.3650 | 52 | 0.9615 | 0.2673 |

Per-seed BPB:

| Seed | No growth | Random | Compositional |
|---:|---:|---:|---:|
| 1729 | 4.0911 | 4.2650 | 4.4481 |
| 2718 | 3.8270 | 4.3491 | 4.3668 |
| 31415 | 4.1658 | 4.2584 | 4.2670 |
| 42424 | 3.9690 | 4.3333 | 4.2952 |
| 65537 | 4.0703 | 4.4706 | 4.4479 |

The compositional-minus-random paired BPB differences are +0.1831, +0.0177, +0.0086, -0.0381, and -0.0228 (mean +0.0297; sample SD 0.0887). This five-seed synthetic result does not show a reliable benefit from mean-compositional initialization. It is slightly worse on average, with mixed seed-level direction.

## Interpretation

1. **The original measurement gap is closed.** The BPB values are now measured after vocabulary growth and 32 continuation updates on each arm.
2. **Compositional mean initialization is not supported yet.** It does not beat random initialization consistently. Do not adopt it as the default.
3. **The no-growth result is not a fair isolated estimate of growth harm.** Its tokenizer emits 210 target positions per step, versus 52 for both growth arms. It therefore receives about 4.04× as many next-token targets per step on the same raw-byte examples. The lower BPB cannot be attributed solely to absence of new rows; tokenization/supervision density differs substantially.
4. **New rows are actually used and updated.** Random and compositional arms show nonzero new-row gradients and update norms. This demonstrates participation in optimization, not semantic quality.
5. **Candidate quality is now a visible concern.** The same mined phrase list includes fragments such as `态表征整` and `文证据。`, alongside more coherent phrases. This suggests the miner can select repeated fragments that are not necessarily useful reusable lexical units. The next core question should be candidate utility, not another unvalidated embedding initializer.
6. Old embedding rows and pre-existing AdamW moments remained exact at resize; new moment rows started at zero; the tied embedding/head identity was preserved in all arms.

## Next experiment

Do not change the default tokenizer or initializer based on this run. Next isolate candidate utility while controlling target density:
- Keep the same model state and continuation budget.
- Compare a fixed candidate set with a filtered candidate set that excludes fragments failing a corpus-independent lexical/coherence criterion; make the criterion explicit and reversible, not a fixed semantic vocabulary partition.
- Add a token-position-matched control or report raw-byte budget, target-position budget, and optimizer/FLOP budget separately.
- Retain random initialization as the control. Test compositional initialization only if candidate quality and supervision-density controls show a stable signal.

## Scope

Synthetic data only. No OASST1 access, download, preparation, or training. No default tokenizer switch, merge, deployment, or release is authorized.


## Source audit of candidate objective

A follow-up inspection of `_mine_phrases` confirms that greedy selection maximizes net reduction in the current serialized stream cost plus tokenizer metadata cost. It does not estimate Transformer loss reduction, downstream predictive utility, or representation quality. Thus a repeated fragment can be selected whenever it saves serialized bytes, even if it is not a useful learned lexical unit. This is an objective mismatch, not evidence of a bug in the exact serialization-cost calculation.

The next algorithm comparison should therefore test whether compression-selected phrases outperform a vocabulary-size- and phrase-length-matched candidate set on independent held-out model BPB. Do not add hard-coded language-specific or semantic ID partitions as a shortcut; candidate utility should be measured as a learned-model outcome.
